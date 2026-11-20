#!/usr/bin/env python
"""气体第四轮（r4）离线因果回放：候选训练/预测变体的同预算对照（DEV_REPLAY）。

目的
----
在正式 stream 运行之前，用与 ``d4-stream/gas-stream-r1`` 完全相同的因果时点，
比较三类真正的方案：
  (1) 历史样本回放/重采样（balanced replay / class6-heavy replay）；
  (2) 分类损失（class-weighted CE / focal / label smoothing）；
  (3) 特征漂移补偿（逐批标准化）与先验校准（logit prior correction）。
另含训练预算变体（epochs/lr）作为对照。

关键约束
--------
- 只读 batch1..batch8：``OfflineGasFileSource`` 只装载 init_fit(batch1+2) 与 dev_events
  (batch3..8)；batch9/10 从不打开（运行结束打印打开计数=0 的证据）。
- 因果时点：round k 的候选只用 init_fit + 事件 1..k 的已评分样本；门控批（下一事件）
  不进入该候选训练。
- 评估指标只用已观察 dev 批的真实标签（DEV_REPLAY；不是独立证据）。
- 不修改 r1/r2 任何已验收文件；本脚本只写 ``outputs/experiments/d5-gas/<run>/``。

复现：
    . D:/zhixun-engine/logs/set_env.ps1
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_round4_offline.py --tag screen
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.harness.mlp_e0e2 import metric_view  # noqa: E402
from zhixun_engine.tasks.gas import metrics as gas_metrics  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402

PLAN_PATH = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
R1_RUN = (REPO / "outputs" / "experiments" / "d4-stream"
          / "gas-stream-r1-20261112T143000Z")
OUT_ROOT = REPO / "outputs" / "experiments" / "d5-gas"
GATE_RULE = {
    "min_support": 100,
    "min_support_c4": 20,
    "min_support_c1": 20,
    "min_delta_macro_f1": 0.02,
    "min_delta_class4_recall": 0.05,
    "min_class4_precision": 0.25,
    "max_class1_recall_drop": 0.10,
}
LABELS = (1, 2, 3, 4, 5, 6)
E0_SHAS = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"


# ---------------------------------------------------------------------------
# 通用
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_id(tag: str) -> str:
    return "gas-r4-offline-{}-{}".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        tag or "screen")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=False) + "\n", encoding="utf-8")
    temp.replace(path)


# ---------------------------------------------------------------------------
# 数据（只读 batch1..8）
# ---------------------------------------------------------------------------
class CausalPool:
    """因果拟合池：init_fit + 事件 1..round（round 为该候选的训练时点）。"""

    def __init__(self, source: Mapping[str, Any]) -> None:
        self.init_fit = list(source["init_fit"])
        self.events = sorted(source["dev_events"], key=lambda e: int(e["order"]))
        self.by_event: Dict[str, List[Dict[str, Any]]] = {}
        for event in self.events:
            samples = [dict(sample) for sample in event["samples"]]
            for sample in samples:
                sample["event_index"] = int(event["order"])
            self.by_event[str(event["event_id"])] = samples

    def event(self, index: int) -> Dict[str, Any]:
        for event in self.events:
            if int(event["order"]) == index:
                return event
        raise KeyError("没有 order={} 的事件".format(index))

    def pool(self, round_index: int) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        rows = [dict(sample) for sample in self.init_fit]
        used = []
        for event in self.events:
            if int(event["order"]) <= round_index:
                rows.extend(dict(sample) for sample in self.by_event[
                    str(event["event_id"])])
                used.append(str(event["event_id"]))
        return rows, {"round": round_index, "events": used, "n": len(rows)}


def _arrays(rows: Sequence[Mapping[str, Any]]
            ) -> Tuple[np.ndarray, np.ndarray]:
    x = np.asarray([[float(v) for v in row["features"]] for row in rows],
                   dtype=np.float64)
    y = np.asarray([int(row["label"]) - 1 for row in rows], dtype=np.int64)
    return x, y


def _class_counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    counts = {str(label): 0 for label in LABELS}
    for row in rows:
        counts[str(int(row["label"]))] += 1
    return counts


# ---------------------------------------------------------------------------
# 训练变体（进程内复刻官方 Model.fit 语义；kind=ce 与官方逐字一致）
# ---------------------------------------------------------------------------
def _class_weight_vector(weights: Optional[Mapping[str, Any]],
                         y: np.ndarray) -> Optional[np.ndarray]:
    if not weights:
        return None
    formula = weights.get("formula")
    if formula in ("inverse_sqrt", "inverse"):
        counts = np.bincount(y, minlength=6).astype(np.float64)
        total = counts.sum()
        if formula == "inverse_sqrt":
            raw = np.where(counts > 0,
                           np.sqrt(total / (6.0 * np.maximum(counts, 1))), 1.0)
        else:
            raw = np.where(counts > 0, total / (6.0 * np.maximum(counts, 1)),
                           1.0)
        for key, value in (weights.get("multipliers") or {}).items():
            raw[int(key) - 1] = raw[int(key) - 1] * float(value)
        present = counts > 0
        mean_raw = float(raw[present].mean())
        vec = raw / mean_raw
    else:
        vec = np.ones(6, dtype=np.float64)
        for key, value in (weights.get("explicit") or {}).items():
            vec[int(key) - 1] = float(value)
        vec = vec / float(vec.mean())
    return vec


def fit_variant(model: Any, x_raw: np.ndarray, y: np.ndarray,
                variant: Mapping[str, Any]) -> Any:
    """训练一个全层续训变体；返回训练后的 model（原地更新）。

    kind=ce 且无额外项时与官方 ``Model.fit`` 逐位等价（同一 shuffle/Adam/clip）。
    """
    epochs = int(variant.get("epochs", 5))
    kind = str(variant.get("kind", "ce"))
    gamma = float(variant.get("focal_gamma", 0.0))
    eps = float(variant.get("label_smoothing", 0.0))
    weight_vec = _class_weight_vector(variant.get("class_weights"), y)
    x = model.normalized(x_raw)
    n = len(x)
    batch_size = int(model.meta["batch_size"])
    lr = float(model.meta["learning_rate"])
    clip = 5.0
    beta1, beta2, eps_adam = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        rng = np.random.default_rng(
            np.random.SeedSequence([int(model.meta["seed"]),
                                    int(model.meta["epochs"])]))
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = order[start:start + batch_size]
            batch, expected = x[idx], y[idx]
            hidden, logits = model.forward(batch)
            logits = logits - logits.max(axis=1, keepdims=True)
            p = np.exp(logits)
            p /= p.sum(axis=1, keepdims=True)
            onehot = np.zeros_like(p)
            onehot[np.arange(len(idx)), expected] = 1.0
            if kind == "focal":
                py = p[np.arange(len(idx)), expected]
                focal = (1.0 - py) ** gamma
                delta = (p - onehot) * focal[:, None]
                delta /= len(idx)
            elif kind == "ls":
                target = onehot * (1.0 - eps) + eps / 6.0
                delta = (p - target) / len(idx)
            else:
                delta = (p - onehot) / len(idx)
            if weight_vec is not None:
                w = weight_vec[expected]
                delta = delta * w[:, None] / max(float(w.mean()), 1e-12)
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
            gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
            norm = math.sqrt(sum(float(np.sum(g * g))
                                 for g in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("非有限梯度")
            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                scaled = gradient * min(1.0, clip / max(norm, 1e-12))
                model.first[name] = beta1 * model.first[name] + (1 - beta1) * scaled
                model.second[name] = beta2 * model.second[name] + (1 - beta2) * scaled ** 2
                first = model.first[name] / (1 - beta1 ** model.meta["steps"])
                second = model.second[name] / (1 - beta2 ** model.meta["steps"])
                model.params[name] -= (lr * first / (np.sqrt(second) + eps_adam))
        model.meta["epochs"] += 1
    model.validate()
    return model


def replay_rows(rows: Sequence[Mapping[str, Any]], policy: str,
                seed: int = 42) -> List[Mapping[str, Any]]:
    """同样本数重采样（不改训练步数）：balanced / class6-heavy / class4-heavy。"""
    by_class: Dict[int, List[Mapping[str, Any]]] = {label: [] for label in LABELS}
    for row in rows:
        by_class[int(row["label"])].append(row)
    total = len(rows)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261112]))
    counts = {label: len(by_class[label]) for label in LABELS}
    if policy == "balanced":
        target = {label: total // 6 for label in LABELS}
        target[1] += total - sum(target.values())
    elif policy == "class6_heavy":
        # class6 目标 20%，其余按原比例缩放；无 class6 的类保持原样
        target = {label: counts[label] for label in LABELS}
        if counts[6] == 0:
            return list(rows)
        want6 = int(round(0.20 * total))
        # 从多数类按比例让位
        pool = {label: counts[label] for label in LABELS if label != 6}
        pool_total = sum(pool.values())
        keep = total - want6
        scaled = {label: max(1, int(round(keep * pool[label] / pool_total)))
                  for label in pool}
        target = dict(scaled)
        target[6] = total - sum(scaled.values())
    elif policy == "class46_heavy":
        target = {label: counts[label] for label in LABELS}
        if counts[6] == 0:
            return list(rows)
        want46 = int(round(0.34 * total))
        half = want46 // 2
        target[4] = max(counts[4], half)
        target[6] = max(counts[6], want46 - target[4])
        pool = {label: counts[label] for label in LABELS if label not in (4, 6)}
        pool_total = sum(pool.values())
        keep = total - target[4] - target[6]
        for label in pool:
            target[label] = max(1, int(round(keep * pool[label] / pool_total)))
        diff = total - sum(target.values())
        target[2] = max(1, target[2] + diff)
    else:
        return list(rows)
    out: List[Mapping[str, Any]] = []
    for label in LABELS:
        rows_c = by_class[label]
        if not rows_c:
            continue
        need = target[label]
        picks = []
        while need > 0:
            if need >= len(rows_c):
                picks.extend(rows_c)
                need -= len(rows_c)
            else:
                order = rng.permutation(len(rows_c))[:need]
                picks.extend(rows_c[i] for i in order)
                need = 0
        out.extend(picks)
    # 固定顺序（确定性）
    out = out[:total]
    return out


# ---------------------------------------------------------------------------
# 预测变体（逐批特征漂移补偿 / 先验校准）
# ---------------------------------------------------------------------------
def predict_variant(model: Any, x_raw: np.ndarray,
                    adapt: Optional[Mapping[str, Any]],
                    prior: Optional[np.ndarray] = None) -> np.ndarray:
    if not adapt:
        return np.asarray(model.predict(x_raw), dtype=np.float64)
    name = str(adapt.get("name"))
    tau = float(adapt.get("tau", 1.0))
    if name == "batch_zscore":
        mu = x_raw.mean(axis=0)
        sd = x_raw.std(axis=0)
        sd = np.where(sd < 1e-8, 1.0, sd)
        # 官方 normalized(x)=clip((x-mean)/scale,-10,10)；构造 x' 使其等价于
        # clip((x - 批均值)/批标准差, -10, 10)
        adapted = model.mean + ((x_raw - mu) / sd) * model.scale
        return np.asarray(model.predict(adapted), dtype=np.float64)
    if name == "prior_correction":
        if prior is None:
            raise ValueError("prior_correction 变体需要先验")
        p = np.asarray(model.predict(x_raw), dtype=np.float64)
        logp = np.log(np.maximum(p, 1e-300)) - tau * np.log(
            np.maximum(prior, 1e-12))[None, :]
        logp -= logp.max(axis=1, keepdims=True)
        q = np.exp(logp)
        return q / q.sum(axis=1, keepdims=True)
    raise ValueError("未知预测变体: {}".format(adapt))


def _metrics(pred: np.ndarray, y_index: np.ndarray, set_name: str,
             x_raw: Optional[np.ndarray] = None,
             adapt: Optional[str] = None, model: Any = None) -> Dict[str, Any]:
    """与 stream driver 同口径的扁平指标。"""
    truth = [int(v) + 1 for v in y_index]
    values = np.asarray(pred, dtype=np.float64)
    if values.ndim == 2:
        predicted = [int(v) + 1 for v in np.argmax(values, axis=1)]
    else:
        predicted = [int(v) + 1 for v in values]
    metrics_obj = gas_metrics.compute_classification_metrics(
        truth, predicted, set_name)
    view = metric_view(metrics_obj)
    c4 = view["classes"]["4"]
    c1 = view["classes"]["1"]
    n = int(view["n_samples"])
    support4 = int(c4["support"])
    predicted4 = int(c4["predicted_support"])
    cm = view["confusion_matrix"]
    c6_to_c4 = int(cm[5][3]) if len(cm) > 5 else 0
    toluene_support = int(view["classes"]["6"]["support"])
    result = {
        "set_name": set_name,
        "n": n,
        "macro_f1_fixed6": float(view["macro_f1_fixed6"]),
        "accuracy": float(view["accuracy"]),
        "balanced_accuracy": float(view["balanced_accuracy"]),
        "class1_recall": c1["recall"],
        "class1_precision": float(c1["precision"]),
        "class4_recall": c4["recall"],
        "class4_precision": float(c4["precision"]),
        "false_alarm_rate_c4": ((predicted4 - int(c4["true_positive"]))
                                / (n - support4)) if n > support4 else None,
        "class6_recall": (view["classes"]["6"]["recall"]
                          if view["classes"]["6"]["recall"] is not None else None),
        "class6_precision": float(view["classes"]["6"]["precision"]),
        "class6_to_class4": c6_to_c4,
        "class6_to_class4_rate": (c6_to_c4 / toluene_support
                                  if toluene_support else None),
        "toluene_support": toluene_support,
        "confusion_matrix": cm,
        "support_by_class": {str(label): int(view["classes"][str(label)]["support"])
                             for label in LABELS},
    }
    return result


def gate_check(candidate: Mapping[str, Any], incumbent: Mapping[str, Any],
               rule: Mapping[str, Any] = GATE_RULE) -> Dict[str, Any]:
    cand_macro = float(candidate["macro_f1_fixed6"])
    inc_macro = float(incumbent["macro_f1_fixed6"])
    delta_macro = cand_macro - inc_macro
    c4r = candidate.get("class4_recall")
    i4r = incumbent.get("class4_recall")
    delta_recall4 = (None if c4r is None or i4r is None
                     else float(c4r) - float(i4r))
    c1r = candidate.get("class1_recall")
    i1r = incumbent.get("class1_recall")
    delta_recall1 = (None if c1r is None or i1r is None
                     else float(c1r) - float(i1r))
    supports = candidate["support_by_class"]
    n = int(candidate["n"])
    support4 = int(supports["4"])
    support1 = int(supports["1"])
    conditions = [
        ("min_support", n, rule["min_support"], n >= rule["min_support"]),
        ("class4_support", support4, rule["min_support_c4"],
         support4 >= rule["min_support_c4"]),
        ("class1_support", support1, rule["min_support_c1"],
         support1 >= rule["min_support_c1"]),
        ("delta_macro_f1", delta_macro, rule["min_delta_macro_f1"],
         delta_macro >= rule["min_delta_macro_f1"]),
        ("delta_recall_class4", delta_recall4,
         rule["min_delta_class4_recall"],
         delta_recall4 is not None
         and delta_recall4 >= rule["min_delta_class4_recall"]),
        ("class4_precision", float(candidate["class4_precision"]),
         rule["min_class4_precision"],
         float(candidate["class4_precision"]) >= rule["min_class4_precision"]),
        ("class1_recall_drop", delta_recall1,
         -rule["max_class1_recall_drop"],
         delta_recall1 is None
         or delta_recall1 >= -rule["max_class1_recall_drop"]),
    ]
    failed = [cid for cid, _a, _t, ok in conditions if not ok]
    return {
        "decision": "PASS" if not failed else "REJECT",
        "reason_code": "GATE_PASS" if not failed else
        "GATE_FAILED:{}".format(failed[0]),
        "failed": failed,
        "conditions": [{"id": cid, "actual": actual, "threshold": threshold,
                        "satisfied": bool(ok)}
                       for cid, actual, threshold, ok in conditions],
        "delta_macro_f1": delta_macro,
        "delta_recall_class4": delta_recall4,
    }


# ---------------------------------------------------------------------------
# 变体定义
# ---------------------------------------------------------------------------
def training_variants() -> List[Dict[str, Any]]:
    invsqrt = {"formula": "inverse_sqrt"}
    return [
        {"name": "ctrl-full-layer-r2", "kind": "ce"},
        {"name": "wce-invsqrt", "kind": "ce", "class_weights": invsqrt},
        {"name": "wce-invsqrt-c4x1.5", "kind": "ce",
         "class_weights": {"formula": "inverse_sqrt",
                           "multipliers": {"4": 1.5}}},
        {"name": "wce-invsqrt-c4x2-c6x1.5", "kind": "ce",
         "class_weights": {"formula": "inverse_sqrt",
                           "multipliers": {"4": 2.0, "6": 1.5}}},
        {"name": "wce-inverse", "kind": "ce",
         "class_weights": {"formula": "inverse"}},
        {"name": "wce-invsqrt-ep8", "kind": "ce", "class_weights": invsqrt,
         "epochs": 8},
        {"name": "wce-invsqrt-ep10-lr0.0015", "kind": "ce",
         "class_weights": invsqrt, "epochs": 10, "learning_rate": 0.0015},
        {"name": "focal-g1-invsqrt", "kind": "focal", "focal_gamma": 1.0,
         "class_weights": invsqrt},
        {"name": "ls-invsqrt", "kind": "ls", "label_smoothing": 0.05,
         "class_weights": invsqrt},
        {"name": "replay-c46-invsqrt", "kind": "ce", "replay": "class46_heavy",
         "class_weights": invsqrt},
        {"name": "replay-c6-heavy-invsqrt", "kind": "ce",
         "replay": "class6_heavy", "class_weights": invsqrt},
        {"name": "wce-c6x5-c4x2", "kind": "ce",
         "class_weights": {"explicit": {"6": 5.0, "4": 2.0, "1": 1.2}}},
        {"name": "focal-g2", "kind": "focal", "focal_gamma": 2.0},
        {"name": "ls-0.10", "kind": "ls", "label_smoothing": 0.10},
        {"name": "replay-balanced", "kind": "ce", "replay": "balanced"},
        {"name": "ep8-lr0.003", "kind": "ce", "epochs": 8},
        {"name": "ep3-lr0.005", "kind": "ce", "epochs": 3,
         "learning_rate": 0.005},
    ]


def adapt_specs(taus: Sequence[float]) -> List[Optional[Dict[str, Any]]]:
    specs: List[Optional[Dict[str, Any]]] = [None]
    for tau in taus:
        specs.append({"name": "prior_correction", "tau": float(tau)})
    specs.append({"name": "batch_zscore"})
    return specs


def _adapt_key(spec: Optional[Mapping[str, Any]]) -> str:
    if spec is None:
        return "none"
    if spec.get("name") == "prior_correction":
        return "prior_tau{}".format(spec["tau"])
    return str(spec.get("name"))


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--tag", default="screen")
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--worker-python", default=str(
        REPO / ".venv-d01" / "Scripts" / "python.exe"))
    parser.add_argument("--variants", default="all")
    parser.add_argument("--tau-grid", default="0.5,0.75,1.0,1.25,1.5,2.0",
                        help="prior_correction 的 tau 网格（逗号分隔）；空串关闭")
    args = parser.parse_args(argv)
    started = time.time()
    taus = [float(item) for item in str(args.tau_grid).split(",")
            if str(item).strip()]
    adapt_specs_list = adapt_specs(taus)

    plan_path = PLAN_PATH.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root or
                     (Path(str((plan.get("data_source") or {}).get("path_root") or ""))
                      if False else ""))
    if not str(data_root) or len(str(data_root)) < 2:
        import os

        data_root = Path(os.environ.get("ZHIXUN_DATA_ROOT", ""))
    if not str(data_root):
        raise SystemExit("需要 --data-root 或 ZHIXUN_DATA_ROOT")

    run_id = _run_id(args.tag)
    out_dir = Path(args.out_root).resolve() / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- 官方身份（进程内预测/训练，仅用于离线筛选；最终 stream 用官方 worker）
    context = mlp_head_strategy.build_official_context(
        REPO, plan, Path(args.worker_python), use_worker=False)
    package = context["package"]
    initial_path = Path(context["initial_path"])
    if _sha256_file(initial_path) != E0_SHAS:
        raise SystemExit("初始制品 sha 与冻结值不一致")

    source = mlp_head_strategy.OfflineGasFileSource(plan, data_root)
    loaded = source.load()
    pool = CausalPool(loaded)
    if len(pool.events) != 6:
        raise SystemExit("期望 6 个 dev 事件，实际 {}".format(len(pool.events)))
    locked_units = [str(u) for u in ((plan.get("roles") or {}).get(
        "locked_final") or {}).get("unit_ids") or []]
    opened_units = sorted({str(row.get("unit_id")) for row in pool.init_fit}
                          | {str(e["unit_id"]) for e in pool.events})
    locked_opened = [unit for unit in locked_units if unit in opened_units]

    # ---- 数据身份 / 池摘要
    pools: Dict[int, Tuple[List[Mapping[str, Any]], Dict[str, Any]]] = {
        index: pool.pool(index) for index in range(1, 7)}
    pool_summary = {str(index): {"n": len(rows), "events": meta["events"],
                                 "class_counts": _class_counts(rows)}
                    for index, (rows, meta) in pools.items()}
    eval_events = {index: pool.event(index) for index in range(1, 7)}

    # ---- 校验：r1 封存候选在本实现下逐位复现 r1 result.json 指标
    reproduction_checks: Dict[str, Any] = {}
    r1_candidates = {
        "cand-A-1-1": R1_RUN / "candidates" / "cand-A-1-1" / "checkpoint.npz",
        "cand-A-2-2": R1_RUN / "candidates" / "cand-A-2-2" / "checkpoint.npz",
        "cand-A-4-3": R1_RUN / "candidates" / "cand-A-4-3" / "checkpoint.npz",
    }
    r1_expected = _r1_expected_metrics()
    r1_models: Dict[str, Any] = {}
    for candidate_id, path in r1_candidates.items():
        if not path.is_file():
            reproduction_checks[candidate_id] = {"status": "MISSING",
                                                 "path": str(path)}
            continue
        model = package.load_model(path)
        r1_models[candidate_id] = model
        sha = _sha256_file(path)
        expected_map: Dict[str, float] = {}
        expected_map.update(r1_expected.get(candidate_id) or {})
        expected_map.update(r1_expected.get("E2:" + sha) or {})
        checks = {}
        for event_index in (2, 3, 4, 5, 6):
            event = eval_events[event_index]
            x, y = _arrays(event["samples"])
            pred = predict_variant(model, x, None)
            metrics = _metrics(pred, y, "{}.{}".format(candidate_id, event["event_id"]))
            recorded = expected_map.get(event["event_id"])
            if recorded is None:
                continue
            checks[event["event_id"]] = {
                "actual": metrics["macro_f1_fixed6"],
                "recorded": recorded,
                "match": abs(metrics["macro_f1_fixed6"] - recorded) < 1e-9,
            }
        reproduction_checks[candidate_id] = {
            "status": "PASS" if checks and all(
                item["match"] for item in checks.values()) else "CHECK",
            "metrics": checks}
    # 初始 E0 制品复现 r1 的逐批 E0 主指标（数据/指标口径校验）
    e0_checks: Dict[str, Any] = {}
    e0_model = package.load_model(initial_path)
    r1_result = json.loads((R1_RUN / "result.json").read_text(encoding="utf-8"))
    for row in r1_result.get("per_event") or []:
        event_id = str(row["event_id"])
        event = next((item for item in pool.events
                      if str(item["event_id"]) == event_id), None)
        if event is None:
            continue
        x, y = _arrays(event["samples"])
        metrics = _metrics(predict_variant(e0_model, x, None), y,
                           "E0.{}".format(event_id))
        recorded = float(row["E0_primary"])
        e0_checks[event_id] = {
            "actual": metrics["macro_f1_fixed6"], "recorded": recorded,
            "match": abs(metrics["macro_f1_fixed6"] - recorded) < 1e-9}
    reproduction_checks["E0-initial"] = {
        "status": "PASS" if e0_checks and all(
            item["match"] for item in e0_checks.values()) else "CHECK",
        "metrics": e0_checks}

    # ---- 变体选择
    variants = training_variants()
    if args.variants != "all":
        wanted = {name.strip() for name in str(args.variants).split(",")}
        variants = [item for item in variants if item["name"] in wanted]

    results: Dict[str, Any] = {
        "run_id": run_id,
        "tag": args.tag,
        "started_at": _utc_now(),
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "plan_path": str(plan_path.relative_to(REPO)),
        "plan_sha256": "sha256:" + _sha256_file(plan_path),
        "initial_checkpoint_sha256": E0_SHAS,
        "locked_units": locked_units,
        "locked_units_opened": locked_opened,
        "pool_summary": pool_summary,
        "r1_reproduction": reproduction_checks,
        "stages": {},
        "screening": {},
    }

    # ---- Stage 1：round1 候选（init+b3=2935）作为 E2 冠军，评估 b4..b7
    init_model = package.load_model(initial_path)
    stage1: Dict[str, Any] = {}
    for variant in variants:
        name = str(variant["name"])
        model = package.load_model(initial_path)
        rows, meta = pools[1]
        if variant.get("replay"):
            rows = replay_rows(rows, str(variant["replay"]))
        x, y = _arrays(rows)
        if "learning_rate" in variant:
            model.meta["learning_rate"] = float(variant["learning_rate"])
        fit_started = time.perf_counter()
        fit_variant(model, x, y, variant)
        fit_seconds = time.perf_counter() - fit_started
        fit_prior = np.bincount(y, minlength=6).astype(np.float64) / len(y)
        entry: Dict[str, Any] = {
            "variant": variant,
            "n_fit": int(len(rows)),
            "steps_after": int(model.meta["steps"]),
            "fit_seconds": round(fit_seconds, 4),
            "adapt": {},
        }
        for adapt in adapt_specs_list:
            adapt_metrics: Dict[str, Any] = {}
            for event_index in range(2, 7):
                event = eval_events[event_index]
                x_e, y_e = _arrays(event["samples"])
                pred = predict_variant(model, x_e, adapt, prior=fit_prior)
                adapt_metrics[event["event_id"]] = _metrics(
                    pred, y_e, "{}.{}.{}".format(
                        name, _adapt_key(adapt), event["event_id"]))
            # b4 门控：候选 vs E0/初始 model（同批 E2 现役=初始）
            x_b4, y_b4 = _arrays(eval_events[2]["samples"])
            pred_inc = predict_variant(init_model, x_b4, None)
            incumbent = _metrics(pred_inc, y_b4, "incumbent.b4")
            adapt_metrics["gate_b4"] = gate_check(
                adapt_metrics[eval_events[2]["event_id"]], incumbent)
            entry["adapt"][_adapt_key(adapt)] = adapt_metrics
        stage1[name] = entry
    results["stages"]["stage1_candidate1"] = stage1

    # ---- Stage 2：round4 候选（init+b3..b6=5593），parent=candidate1(变异相同)
    #      门控批=b7，若 PASS 则 b8 由该候选评分
    stage2: Dict[str, Any] = {}
    for variant in variants:
        name = str(variant["name"])
        parent = package.load_model(initial_path)
        rows1, _m1 = pools[1]
        if variant.get("replay"):
            rows1 = replay_rows(rows1, str(variant["replay"]))
        x1, y1 = _arrays(rows1)
        if "learning_rate" in variant:
            parent.meta["learning_rate"] = float(variant["learning_rate"])
        fit_variant(parent, x1, y1, variant)
        # candidate3 从 candidate1 继续（parent=冠军）
        cand3 = package.load_model(initial_path)
        cand3.params = {key: np.array(value, copy=True)
                        for key, value in parent.params.items()}
        cand3.first = {key: np.array(value, copy=True)
                       for key, value in parent.first.items()}
        cand3.second = {key: np.array(value, copy=True)
                        for key, value in parent.second.items()}
        cand3.meta = dict(parent.meta)
        rows4, _m4 = pools[4]
        if variant.get("replay"):
            rows4 = replay_rows(rows4, str(variant["replay"]))
        x4, y4 = _arrays(rows4)
        fit_variant(cand3, x4, y4, variant)
        fit_prior = np.bincount(y4, minlength=6).astype(np.float64) / len(y4)
        entry = {"variant": variant, "n_fit_round1": int(len(x1)),
                 "n_fit_round4": int(len(x4)),
                 "steps_after": int(cand3.meta["steps"]), "adapt": {}}
        for adapt in adapt_specs_list:
            adapt_metrics: Dict[str, Any] = {}
            for event_index in (5, 6):
                event = eval_events[event_index]
                x_e, y_e = _arrays(event["samples"])
                pred = predict_variant(cand3, x_e, adapt, prior=fit_prior)
                adapt_metrics[event["event_id"]] = _metrics(
                    pred, y_e, "{}.{}.{}".format(
                        name, _adapt_key(adapt), event["event_id"]))
            incumbent_b7 = stage1[name]["adapt"][_adapt_key(adapt)][
                eval_events[5]["event_id"]]
            adapt_metrics["gate_b7"] = gate_check(
                adapt_metrics[eval_events[5]["event_id"]], incumbent_b7)
            entry["adapt"][_adapt_key(adapt)] = adapt_metrics
        stage2[name] = entry
    results["stages"]["stage2_candidate3"] = stage2

    # ---- 仿真 E2 轨迹（r4 规则路径：cand1 在 b4 PASS 晋升生效 b5；cand2 在 b5 门控
    #      通常 REJECT；cand3 在 b7 门控决定是否生效 b8）
    e0_events = {}
    for event_index in (1, 2):
        event = eval_events[event_index]
        x_e, y_e = _arrays(event["samples"])
        pred = predict_variant(init_model, x_e, None)
        e0_events[event["event_id"]] = _metrics(pred, y_e, "E0.{}".format(
            event["event_id"]))
    screening: Dict[str, Any] = {}
    for variant in variants:
        name = str(variant["name"])
        for adapt in adapt_specs_list:
            key = "{}|{}".format(name, _adapt_key(adapt))
            s1 = stage1[name]["adapt"][_adapt_key(adapt)]
            s2 = stage2[name]["adapt"][_adapt_key(adapt)]
            promote1 = s1["gate_b4"]["decision"] == "PASS"
            promote3 = s2["gate_b7"]["decision"] == "PASS"
            batches = [
                e0_events[eval_events[1]["event_id"]]["macro_f1_fixed6"],
                e0_events[eval_events[2]["event_id"]]["macro_f1_fixed6"],
                (s1[eval_events[3]["event_id"]]["macro_f1_fixed6"] if promote1
                 else e0_events[eval_events[2]["event_id"]]["macro_f1_fixed6"]),
                (s1[eval_events[4]["event_id"]]["macro_f1_fixed6"] if promote1
                 else e0_events[eval_events[2]["event_id"]]["macro_f1_fixed6"]),
                (s1[eval_events[5]["event_id"]]["macro_f1_fixed6"] if promote1
                 else e0_events[eval_events[2]["event_id"]]["macro_f1_fixed6"]),
                (s2[eval_events[6]["event_id"]]["macro_f1_fixed6"]
                 if promote1 and promote3
                 else (s1[eval_events[6]["event_id"]]["macro_f1_fixed6"]
                       if promote1
                       else e0_events[eval_events[2]["event_id"]][
                           "macro_f1_fixed6"])),
            ]
            screening[key] = {
                "promote_candidate1": promote1,
                "promote_candidate3": promote3,
                "E2_macro_f1_per_batch": [round(v, 9) for v in batches],
                "E2_mean_macro_f1": round(float(sum(batches) / len(batches)), 9),
                "worst_batch": round(float(min(batches)), 9),
                "batch6": round(float(batches[3]), 9),
                "batch7": round(float(batches[4]), 9),
                "batch8": round(float(batches[5]), 9),
                "candidate1_b6_metrics": {
                    k: s1[eval_events[4]["event_id"]][k]
                    for k in ("macro_f1_fixed6", "class4_precision",
                              "class4_recall", "class6_recall",
                              "class6_to_class4_rate", "class1_recall")},
                "candidate1_b7_metrics": {
                    k: s1[eval_events[5]["event_id"]][k]
                    for k in ("macro_f1_fixed6", "class4_precision",
                              "class4_recall", "class6_recall",
                              "class6_to_class4_rate", "class1_recall")},
            }
    results["screening"] = screening
    results["finished_at"] = _utc_now()
    results["wall_seconds"] = round(time.time() - started, 3)
    results["causal_integrity"] = {
        "pool_round_rule": "round k 候选仅用 init_fit + 事件 1..k 样本（事件 k 标签在评分后获准）",
        "gate_batch_excluded": True,
        "locked_units_opened": locked_opened,
        "batch9_10_open_count": len(locked_opened),
    }
    _write_json(out_dir / "offline_result.json", results)
    _write_json(out_dir / "run_meta.json", {
        "run_id": run_id, "tag": args.tag, "python": sys.version.split()[0],
        "numpy": np.__version__, "data_root": str(data_root),
        "plan_sha256": results["plan_sha256"],
        "initial_checkpoint_sha256": E0_SHAS,
        "locked_units_opened": locked_opened,
        "wall_seconds": results["wall_seconds"],
        "causal_integrity": results["causal_integrity"],
    })
    _render_report(results, out_dir)
    print("RUN_DIR=" + str(out_dir))
    print("LOCKED_OPENED={}".format(len(locked_opened)))
    print("WALL={}s".format(results["wall_seconds"]))
    if locked_opened:
        return 2
    return 0


def _r1_expected_metrics() -> Dict[str, Dict[str, float]]:
    """从 r1 result.json 读回封存候选/E2 模型在各批上的 macro-F1（校准用）。"""
    result_path = R1_RUN / "result.json"
    if not result_path.is_file():
        return {}
    result = json.loads(result_path.read_text(encoding="utf-8"))
    expected: Dict[str, Dict[str, float]] = {}
    for row in result.get("per_event") or []:
        candidate_id = row.get("candidate_id")
        if candidate_id:
            metrics = row.get("candidate_metrics") or {}
            if "macro_f1_fixed6" in metrics:
                expected.setdefault(candidate_id, {})[
                    str(row["event_id"])] = float(metrics["macro_f1_fixed6"])
        e2_sha = row.get("E2_model_sha256")
        e2_metrics = row.get("E2_metrics") or {}
        if e2_sha and "macro_f1_fixed6" in e2_metrics:
            expected.setdefault("E2:" + str(e2_sha), {})[
                str(row["event_id"])] = float(e2_metrics["macro_f1_fixed6"])
    return expected


def _render_report(results: Mapping[str, Any], out_dir: Path) -> None:
    lines = ["# 气体 r4 离线因果回放（{})".format(results["run_id"]), "",
             "- 证据等级：A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES",
             "- batch9/10 打开数：{}".format(
                 len(results["causal_integrity"]["locked_units_opened"])),
             "- 池摘要："]
    for index, summary in results["pool_summary"].items():
        lines.append("  - round{}: n={} events={}".format(
            index, summary["n"], summary["events"]))
    lines.append("")
    lines.append("## r1 封存候选复现")
    for candidate_id, check in results["r1_reproduction"].items():
        lines.append("- {}: {}".format(candidate_id, check.get("status")))
        for event_id, item in (check.get("metrics") or {}).items():
            lines.append("  - {}: actual={:.9f} recorded={:.9f} match={}".format(
                event_id, item["actual"], item["recorded"], item["match"]))
    lines.append("")
    lines.append("## 仿真 E2 轨迹（r4 规则路径）")
    lines.append("| variant | adapt | promote1 | promote3 | b5 | b6 | b7 | b8 | mean |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for key, row in sorted(results["screening"].items(),
                           key=lambda kv: -kv[1]["E2_mean_macro_f1"])[:20]:
        variant, adapt = key.split("|")
        batches = row["E2_macro_f1_per_batch"]
        lines.append("| {} | {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            variant, adapt, row["promote_candidate1"],
            row["promote_candidate3"], batches[2], batches[3], batches[4],
            batches[5], row["E2_mean_macro_f1"]))
    lines.append("")
    lines.append("## Stage1 candidate1 关键批指标")
    lines.append("| variant | adapt | b4 gate | b5 | b6 | b7 | b6 c6recall | b6 6->4率 | b6 c4prec |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for name, entry in results["stages"]["stage1_candidate1"].items():
        for adapt, metrics in entry["adapt"].items():
            b4 = metrics["gate_b4"]["decision"]
            b5 = metrics["gas-mlp-dev-03"]["macro_f1_fixed6"]
            b6m = metrics["gas-mlp-dev-04"]
            b7 = metrics["gas-mlp-dev-05"]["macro_f1_fixed6"]
            lines.append("| {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                name, adapt, b4, b5, b6m["macro_f1_fixed6"], b7,
                (b6m["class6_recall"] if b6m["class6_recall"] is not None else -1.0),
                (b6m["class6_to_class4_rate"] if b6m["class6_to_class4_rate"] is not None else -1.0),
                b6m["class4_precision"]))
    (out_dir / "offline_summary.md").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
