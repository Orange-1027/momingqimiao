#!/usr/bin/env python
"""气体第五轮（r5）离线因果实验台（DEV_REPLAY / A_SIMULATED）。

用途（全部在合法因果时点：事件 k 只用 init_fit + 已评分事件 1..k-1 的标签）：

1. ``--mode m0``     ：在 init_fit（batch1+batch2 去 20% old-domain holdout = 1349 行，
                       部署前已获准数据）上重训初始 MLP（新 M0 臂）。模型/超参选择**只**
                       用 init_fit 内部的 5 折分层交叉验证（不触碰 batch3-8 任何标签）；
                       batch3-8 指标只作为事后 DEV_REPLAY 观察记录，不参与选择。
                       产出官方 ``contest.cpu-mlp.v1`` 制品 + sha256 + CV 报告。
2. ``--mode traj``  ：冻结触发/门控/预算语义下的六事件因果轨迹仿真。初始制品可选
                       r4 官方 checkpoint（对照）或 r5 重训 M0。覆盖决策策略 P0-P3、
                       强制训练时点（dev-03 / dev-04 / 组合）、回放/近期/均衡混合、
                       以及 r4 预注册训练预设 × 逐类先验校准。
3. ``--mode fusion``：双模型固定加权融合（A=历史稳定初始模型、B=近期自适应）的因果
                       轻量消融：α∈{0.25,0.5,0.75}、错误相关性、六批指标、batch7 乙醛
                       recall、训练/推理成本、制品体积。
4. ``--mode sanity``：用 r4 官方 checkpoint + r4 预设复现 r4 轨迹（离线均值应≈0.688996，
                       验证本台与 r4 stream 语义一致）。

约束：只读 batch1..batch8；batch9/10 从不打开（运行结束打印打开计数证据）。
本脚本只写 ``outputs/experiments/d5r5-gas/<run>/``；不修改任何 r1/r2/r4 产物。
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
for extra in (str(SRC), str(REPO / "scripts")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import run_gas_round4_offline as off  # noqa: E402
import run_gas_round4_trajectory as traj  # noqa: E402
from zhixun_engine.harness.mlp_e0e2 import metric_view  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402

REPO_ROOT = REPO
PLAN_R4 = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
OUT_ROOT = REPO / "outputs" / "experiments" / "d5r5-gas"
LABELS = (1, 2, 3, 4, 5, 6)
GATE_RULE = dict(off.GATE_RULE)
R4_TRIGGER = copy.deepcopy(traj.TRIGGER_RULE)
WORKER = REPO / ".venv-d01" / "Scripts" / "python.exe"

# r4 预注册默认预设（ls + 逆sqrt类权重 + 先验校准）
R4_PRESET = {"name": "ls-invsqrt-calibrated", "kind": "ls",
             "label_smoothing": 0.05,
             "class_weights": {"formula": "inverse_sqrt"}, "epochs": 5}
R4_CALIB = {"kind": "prior_boost", "tau": 0.3,
            "per_class_tau": {"4": 0.15}, "extra_boost": {"6": 1.5}}
# r4 其它两个预注册预设（对照）
WCE_PRESET = {"name": "wce-invsqrt-calibrated", "kind": "ce",
              "class_weights": {"formula": "inverse_sqrt"}, "epochs": 5}
WCE_CALIB = {"kind": "prior_boost", "tau": 0.45,
             "per_class_tau": {"4": 0.05}, "extra_boost": {"6": 2.0}}
FULL_PRESET = {"name": "full-layer-calibrated", "kind": "ce", "epochs": 5}
FULL_CALIB = dict(R4_CALIB)


# ---------------------------------------------------------------------------
# 通用
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _arrays(rows: Sequence[Mapping[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    return off._arrays(rows)


# ---------------------------------------------------------------------------
# 官方模型模块（作为新 M0 的构造/保存语义）
# ---------------------------------------------------------------------------
class OfficialModelModule:
    def __init__(self, baseline_dir: Path) -> None:
        path = Path(baseline_dir) / "baselines" / "model.py"
        spec = importlib.util.spec_from_file_location("gas_r5_official_model", path)
        if spec is None or spec.loader is None:
            raise RuntimeError("无法加载官方 model.py: {}".format(path))
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)

    def make(self, *, paths: Sequence[str], classes: Sequence[str],
             x: np.ndarray, y: np.ndarray, hidden: int = 32, seed: int = 42,
             learning_rate: float = 0.003, batch_size: int = 128) -> Any:
        return self.module.Model("classification", list(paths), list(classes),
                                 x, y, hidden=hidden, seed=seed,
                                 learning_rate=learning_rate,
                                 batch_size=batch_size)


# ---------------------------------------------------------------------------
# 实验台
# ---------------------------------------------------------------------------
class Lab:
    def __init__(self, data_root: Path) -> None:
        self.plan = json.loads(PLAN_R4.read_text(encoding="utf-8"))
        self.context = mlp_head_strategy.build_official_context(
            REPO, self.plan, WORKER, use_worker=False)
        self.package = self.context["package"]
        self.official = OfficialModelModule(Path(self.context["baseline_dir"]))
        self.source = mlp_head_strategy.OfflineGasFileSource(self.plan, data_root)
        self.data = self.source.load()
        self.pool = off.CausalPool(self.data)
        self.events = {index: self.pool.event(index) for index in range(1, 7)}
        self.arrays = {index: _arrays(self.events[index]["samples"])
                       for index in range(1, 7)}
        self.init_rows = list(self.pool.init_fit)
        self.init_x, self.init_y = _arrays(self.init_rows)
        self._metric_cache: Dict[Any, Dict[str, Any]] = {}
        self._models: Dict[str, Any] = {}
        self.init_identity = dict(self.data.get("identity") or {})

    # -- 模型 -----------------------------------------------------------
    def official_model(self) -> Any:
        key = "official"
        if key not in self._models:
            self._models[key] = self.package.load_model(
                Path(self.context["initial_path"]))
        return self._models[key]

    def make_model(self, x: np.ndarray, y: np.ndarray, *,
                   seed: int = 42) -> Any:
        return self.official.make(
            paths=list(self.context["feature_paths"]),
            classes=list(self.context["classes"]), x=x, y=y, hidden=32,
            seed=seed, learning_rate=0.003, batch_size=128)

    def train_m0(self, config: Mapping[str, Any],
                 x: np.ndarray, y: np.ndarray) -> Any:
        seed = int(config.get("seed", 42))
        model = self.make_model(x, y, seed=seed)
        variant = {"kind": str(config.get("kind", "ce")),
                   "epochs": int(config.get("epochs", 20))}
        if config.get("label_smoothing"):
            variant["label_smoothing"] = float(config["label_smoothing"])
        if config.get("class_weights"):
            variant["class_weights"] = dict(config["class_weights"])
        off.fit_variant(model, x, y, variant)
        return model

    def save_model(self, model: Any, path: Path) -> Dict[str, Any]:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        scratch = path.parent / "_save_scratch"
        scratch.mkdir(parents=True, exist_ok=True)
        raw = self.package.save_model_bytes(model, scratch)
        path.write_bytes(raw)
        sha = _sha256_file(path)
        reloaded = self.package.load_model_bytes(raw, scratch, name="m0reload")
        summary = {
            "format": reloaded.meta.get("format"),
            "steps": int(reloaded.meta.get("steps") or 0),
            "epochs": int(reloaded.meta.get("epochs") or 0),
            "hidden": int(reloaded.meta.get("hidden") or 0),
            "classes": list(reloaded.meta.get("classes") or []),
            "feature_count": len(reloaded.meta.get("paths") or []),
            "parameter_count": int(reloaded.meta.get("parameter_count") or 0),
            "reload_ok": True,
        }
        for leftover in scratch.glob("*"):
            leftover.unlink()
        scratch.rmdir()
        return {"path": str(path), "sha256": sha,
                "bytes": len(raw), "model_state": summary}

    # -- 指标 -----------------------------------------------------------
    def metrics(self, model: Any, round_index: int,
                calibration: Optional[Mapping[str, Any]] = None,
                prior: Optional[np.ndarray] = None,
                tag: str = "", adapt: Optional[Mapping[str, Any]] = None
                ) -> Dict[str, Any]:
        model_tag = getattr(model, "_r5_tag", None) or str(id(model))
        calib_key = ("nocal" if not calibration
                     else json.dumps(calibration, sort_keys=True))
        key = (round_index, model_tag, tag, calib_key,
               None if adapt is None else json.dumps(adapt, sort_keys=True))
        if key in self._metric_cache:
            return self._metric_cache[key]
        x, y = self.arrays[round_index]
        probs = predict_matrix(model, x, calibration, prior, adapt)
        metrics = _flat_metrics(probs, y, tag)
        self._metric_cache[key] = metrics
        return metrics


# ---------------------------------------------------------------------------
# 预测/指标（与 stream driver 同口径）
# ---------------------------------------------------------------------------
def prior_boost_vector(prior: Sequence[float],
                       calibration: Mapping[str, Any]) -> np.ndarray:
    return traj.prior_boost_vector(prior, calibration)


def predict_matrix(model: Any, x_raw: np.ndarray,
                   calibration: Optional[Mapping[str, Any]] = None,
                   prior: Optional[np.ndarray] = None,
                   adapt: Optional[Mapping[str, Any]] = None) -> np.ndarray:
    p = np.asarray(model.predict(x_raw), dtype=np.float64)
    if adapt:
        name = str(adapt.get("name"))
        if name == "batch_zscore":
            mu = x_raw.mean(axis=0)
            sd = x_raw.std(axis=0)
            sd = np.where(sd < 1e-8, 1.0, sd)
            adapted = model.mean + ((x_raw - mu) / sd) * model.scale
            p = np.asarray(model.predict(adapted), dtype=np.float64)
        elif name == "temperature":
            t = float(adapt.get("t", 1.0))
            logits = np.log(np.maximum(p, 1e-300)) / t
            logits -= logits.max(axis=1, keepdims=True)
            q = np.exp(logits)
            p = q / q.sum(axis=1, keepdims=True)
        else:
            raise ValueError("未知预测自适应: {}".format(name))
    if calibration and calibration.get("kind") == "prior_boost":
        if prior is None:
            raise ValueError("先验校准需要 prior")
        boost = prior_boost_vector(prior, calibration)
        logp = np.log(np.maximum(p, 1e-300)) + np.log(
            np.maximum(boost, 1e-12))[None, :]
        logp -= logp.max(axis=1, keepdims=True)
        q = np.exp(logp)
        return q / q.sum(axis=1, keepdims=True)
    return p


def _flat_metrics(probs: np.ndarray, y_index: np.ndarray,
                  set_name: str) -> Dict[str, Any]:
    truth = [int(v) + 1 for v in y_index]
    predicted = [int(v) + 1 for v in np.argmax(probs, axis=1)]
    metrics_obj = off.gas_metrics.compute_classification_metrics(
        truth, predicted, set_name)
    view = metric_view(metrics_obj)
    cm = view["confusion_matrix"]
    classes: Dict[str, Dict[str, Any]] = {}
    for class_index, label in enumerate(LABELS):
        support = int(view["classes"][str(label)]["support"])
        true_positive = int(cm[class_index][class_index])
        predicted_support = int(sum(cm[row][class_index]
                                    for row in range(6)))
        classes[str(label)] = {
            "support": support,
            "true_positive": true_positive,
            "predicted_support": predicted_support,
            "recall": (true_positive / support if support else None),
            "precision": (true_positive / predicted_support
                          if predicted_support else 0.0),
        }
    n = int(view["n_samples"])
    support4 = int(classes["4"]["support"])
    predicted4 = int(classes["4"]["predicted_support"])
    c6_to_c4 = int(cm[5][3]) if len(cm) > 5 else 0
    toluene_support = int(classes["6"]["support"])
    result = {
        "set_name": set_name,
        "n": n,
        "macro_f1_fixed6": float(view["macro_f1_fixed6"]),
        "accuracy": float(view["accuracy"]),
        "balanced_accuracy": float(view["balanced_accuracy"]),
        "macro_f1_present_classes": view.get("macro_f1_present_classes"),
        "confusion_matrix": cm,
        "classes": classes,
        "class1_recall": classes["1"]["recall"],
        "class1_precision": float(classes["1"]["precision"]),
        "class4_recall": classes["4"]["recall"],
        "class4_precision": float(classes["4"]["precision"]),
        "class6_recall": classes["6"]["recall"],
        "class6_precision": float(classes["6"]["precision"]),
        "class6_to_class4": c6_to_c4,
        "class6_to_class4_rate": (c6_to_c4 / toluene_support
                                  if toluene_support else None),
        "toluene_support": toluene_support,
        "support_by_class": {str(label): int(classes[str(label)]["support"])
                             for label in LABELS},
        "false_alarm_rate_c4": ((predicted4 - classes["4"]["true_positive"])
                                / (n - support4) if n > support4 else None),
        "display": {
            "primary": float(view["macro_f1_fixed6"]),
            "support": n,
            "accuracy": float(view["accuracy"]),
            "class4_precision": float(classes["4"]["precision"]),
            "class4_recall": classes["4"]["recall"],
            "class4_false_alarm_rate": ((predicted4
                                         - classes["4"]["true_positive"])
                                        / (n - support4)
                                        if n > support4 else None),
            "class1_recall": classes["1"]["recall"],
            "class1_precision": float(classes["1"]["precision"]),
            "class6_to_class4_rate": (c6_to_c4 / toluene_support
                                      if toluene_support else None),
        },
    }
    return result


# ---------------------------------------------------------------------------
# 冻结规则
# ---------------------------------------------------------------------------
def decide_trigger_r4(metrics: Mapping[str, Any]) -> Dict[str, Any]:
    result = traj.decide_trigger(metrics, scored_events=10 ** 6)
    return {"decision": result["decision"],
            "reason_code": result["reason_code"],
            "hits": [str(item.get("id")) for item in result.get("hits") or []
                     if isinstance(item, Mapping)],
            "clauses": result.get("clauses")}


def gate_check(candidate: Mapping[str, Any], incumbent: Mapping[str, Any],
               rule: Mapping[str, Any] = GATE_RULE) -> Dict[str, Any]:
    return off.gate_check(candidate, incumbent, rule)


# ---------------------------------------------------------------------------
# 决策策略（P0-P3 与强制时点）
# ---------------------------------------------------------------------------
def policy_r4_trigger(ctx: Mapping[str, Any]) -> Dict[str, Any]:
    result = decide_trigger_r4(ctx["e2_metrics"])
    return {"decision": result["decision"],
            "reason_code": result["reason_code"],
            "hits": [item["id"] for item in result.get("hits", [])],
            "clauses": result.get("clauses")}


def policy_always_train(ctx: Mapping[str, Any]) -> Dict[str, Any]:
    return {"decision": "TRAIN", "reason_code": "ALWAYS_TRAIN",
            "hits": ["always_train"]}


def policy_bootstrap(ctx: Mapping[str, Any]) -> Dict[str, Any]:
    """r5 候选策略：首个已评分事件必训（利用最早合法释放标签），此后沿用 r4 冻结条款。"""
    if int(ctx["round_index"]) == 1:
        return {"decision": "TRAIN", "reason_code": "BOOTSTRAP_FIRST_EVENT",
                "hits": ["bootstrap_first_event"]}
    result = decide_trigger_r4(ctx["e2_metrics"])
    return {"decision": result["decision"],
            "reason_code": result["reason_code"],
            "hits": [str(item.get("id")) for item in result.get("hits") or []
                     if isinstance(item, Mapping)],
            "clauses": result.get("clauses")}


def policy_r5_online(ctx: Mapping[str, Any]) -> Dict[str, Any]:
    """r5 正式 config 的实际触发语义：r5_schedule [1,4] 必训；其余事件沿用 r4 冻结条款。"""
    round_index = int(ctx["round_index"])
    if round_index in (1, 4):
        return {"decision": "TRAIN", "reason_code": "SCHEDULED_TRAINING",
                "hits": ["scheduled_round_{}".format(round_index)]}
    result = decide_trigger_r4(ctx["e2_metrics"])
    return {"decision": result["decision"],
            "reason_code": result["reason_code"],
            "hits": [str(item.get("id")) for item in result.get("hits") or []
                     if isinstance(item, Mapping)],
            "clauses": result.get("clauses")}


def policy_deferred_evidence(ctx: Mapping[str, Any]) -> Dict[str, Any]:
    """P2 延迟策略：只在‘新类显著支持出现且该类 recall 低’或 macro 显著下降时训练。

    具体预注册实现：round>=3 且（出现真值支持>=200的新类且现役该类 recall<=0.60）
    或（macro_f1<=0.62 且 round>=3）。round<3 一律 KEEP。
    """
    round_index = int(ctx["round_index"])
    metrics = ctx["e2_metrics"]
    if round_index < 3:
        return {"decision": "KEEP", "reason_code": "DEFERRED_ROUND_LT_3",
                "hits": []}
    classes = metrics.get("classes") or {}
    new_class_hits = [code for code in ("6", "4")
                      if int((classes.get(code) or {}).get("support") or 0) >= 200
                      and ((classes.get(code) or {}).get("recall") is not None)
                      and float((classes.get(code) or {}).get("recall")) <= 0.60]
    macro = float(metrics.get("macro_f1_fixed6") or 0.0)
    if new_class_hits:
        return {"decision": "TRAIN",
                "reason_code": "NEW_CLASS_SUPPORT_LOW_RECALL",
                "hits": new_class_hits}
    if macro <= 0.62:
        return {"decision": "TRAIN", "reason_code": "MACRO_F1_LOW",
                "hits": ["macro_f1_low"]}
    return {"decision": "KEEP", "reason_code": "EVIDENCE_OK", "hits": []}


def make_schedule_policy(rounds: Sequence[int]) -> Callable[[Mapping[str, Any]],
                                                            Dict[str, Any]]:
    rounds_set = {int(value) for value in rounds}

    def _policy(ctx: Mapping[str, Any]) -> Dict[str, Any]:
        round_index = int(ctx["round_index"])
        if round_index in rounds_set:
            return {"decision": "TRAIN", "reason_code": "SCHEDULED_TRAINING",
                    "hits": ["scheduled_round_{}".format(round_index)]}
        return {"decision": "KEEP", "reason_code": "SCHEDULED_KEEP",
                "hits": []}

    return _policy


POLICIES: Dict[str, Dict[str, Any]] = {
    "P0_r4_trigger": {"policy": policy_r4_trigger,
                      "desc": "r4 规则触发（冻结条款）"},
    "P1_always_train": {"policy": policy_always_train,
                        "desc": "每个已评分事件都尝试训练（朴素 Qwen 替身）"},
    "P2_deferred_evidence": {"policy": policy_deferred_evidence,
                             "desc": "延迟/证据门控（round>=3 且新类支持+低召回或 macro 低）"},
    "P3_bootstrap_first": {"policy": policy_bootstrap,
                           "desc": "首个已评分事件必训 + 其后 r4 冻结条款（无 dev-04 调度）"},
    "P5_r5_online": {"policy": policy_r5_online,
                     "desc": "r5 正式 config 触发语义：r5_schedule [1,4] 必训 + 其余事件 "
                             "沿用 r4 冻结条款"},
    "T1_train_dev03": {"policy": make_schedule_policy([3]),
                       "desc": "强制 dev-03 训练（fit batch3-5）→ dev-04 门控 → dev-05 生效"},
    "T2_train_dev04": {"policy": make_schedule_policy([4]),
                       "desc": "强制 dev-04 训练（fit batch3-6）→ dev-05 门控 → dev-06 生效"},
    "T12_combo": {"policy": make_schedule_policy([1, 3, 4]),
                  "desc": "bootstrap + dev-03 + dev-04 组合"},
    "T0_r4_timing": {"policy": make_schedule_policy([1, 4]),
                     "desc": "r4 实际时点：dev-01 训练 + dev-04 训练"},
    "P4_opportunity": {"policy": make_schedule_policy([1, 4]),
                       "desc": "机会成本策略：dev-01 bootstrap（最早合法拟合）+ dev-04 "
                               "最后一次仍能让晋升影响已评分批的训练机会（预算内）"},
    "P4b_opp_124": {"policy": make_schedule_policy([1, 2, 4]),
                    "desc": "机会策略变体：dev-01/02/04 各训一个（检验多训一次的机会成本）"},
    "P4c_opp_14_support": {"policy": make_schedule_policy([1, 4]),
                           "desc": "同 P4（用于与支持度/证据条件对照的配对臂）"},
    "T_dev01_only": {"policy": make_schedule_policy([1]),
                     "desc": "仅 dev-01 训练（对照：后续不再训练）"},
    "T_dev02": {"policy": make_schedule_policy([2]),
                "desc": "仅 dev-02 训练"},
}


# ---------------------------------------------------------------------------
# 因果轨迹仿真
# ---------------------------------------------------------------------------
def _prior_from_rows(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    y = np.asarray([int(row["label"]) - 1 for row in rows], dtype=np.int64)
    return np.bincount(y, minlength=6).astype(np.float64) / max(len(y), 1)


def _train_variant_rows(lab: Lab, variant: Mapping[str, Any],
                        rows: Sequence[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    policy = str(variant.get("replay") or "")
    if policy == "recent_only":
        # G3：只用近期已评分事件（丢弃 init_fit 历史回放），用于灾难性遗忘对照
        return [row for row in rows if row.get("event_id") != "init_fit"]
    if policy:
        return list(off.replay_rows(rows, policy))
    return list(rows)


def _fit_candidate(lab: Lab, template: Any, parent: Any,
                   rows: Sequence[Mapping[str, Any]],
                   variant: Mapping[str, Any]) -> Any:
    model = lab.package.load_model(Path(template["path"])) if isinstance(template, Mapping) \
        else None
    if model is None:
        raise RuntimeError("缺少模板")
    model.params = {key: np.array(value, copy=True)
                    for key, value in parent.params.items()}
    model.first = {key: np.array(value, copy=True)
                   for key, value in parent.first.items()}
    model.second = {key: np.array(value, copy=True)
                    for key, value in parent.second.items()}
    model.meta = dict(parent.meta)
    fit_rows = _train_variant_rows(lab, variant, rows)
    x_fit, y_fit = _arrays(fit_rows)
    fit_variant = {key: value for key, value in variant.items()
                   if key not in ("name", "replay")}
    off.fit_variant(model, x_fit, y_fit, fit_variant)
    return model


def champ_probs(lab: Lab, champ: Mapping[str, Any],
                round_index: int) -> np.ndarray:
    x = lab.arrays[round_index][0]
    total = np.zeros((len(x), 6), dtype=np.float64)
    for weight, model, calibration, prior in zip(
            champ["weights"], champ["models"], champ["calibrations"],
            champ["priors"]):
        if float(weight) <= 0:
            continue
        total += float(weight) * predict_matrix(model, x, calibration, prior)
    return total


def champ_metrics(lab: Lab, champ: Mapping[str, Any], round_index: int,
                  tag: str) -> Dict[str, Any]:
    model_tag = champ.get("tag") or str(id(champ["models"][0]))
    calib_sig = json.dumps([champ["weights"],
                            [None if c is None else c for c in champ["calibrations"]],
                            [None if p is None else [round(float(v), 6) for v in p]
                             for p in champ["priors"]],
                            [getattr(m, "_r5_tag", None) for m in champ["models"]]],
                           sort_keys=True, default=str)
    key = (round_index, model_tag, "E2", calib_sig, None)
    if key in lab._metric_cache:
        return lab._metric_cache[key]
    probs = champ_probs(lab, champ, round_index)
    y = lab.arrays[round_index][1]
    metrics = _flat_metrics(probs, y, tag)
    lab._metric_cache[key] = metrics
    return metrics


def _single_champ(model: Any, sha: str, arm: str,
                  calibration: Optional[Mapping[str, Any]] = None,
                  prior: Optional[np.ndarray] = None) -> Dict[str, Any]:
    return {"models": [model], "weights": [1.0],
            "calibrations": [calibration], "priors": [prior],
            "sha": sha, "arm": arm}


def simulate(lab: Lab, *, init_model: Any, init_sha: str,
             training: Mapping[str, Any], calibration: Optional[Mapping[str, Any]],
             policy: Callable[[Mapping[str, Any]], Dict[str, Any]],
             max_candidates: int = 3, max_promotions: int = 2,
             tag: str = "", template_path: Optional[Path] = None,
             fusion: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """冻结触发/门控/预算下的六事件因果仿真；fusion 非空时启用双模型融合。"""
    started = time.time()
    events = lab.events
    if template_path is None:
        template = {"path": str(Path(lab.context["initial_path"]))}
    else:
        template = {"path": str(template_path)}
    e0_metrics = {index: lab.metrics(init_model, index, tag="E0:" + init_sha)
                  for index in range(1, 7)}
    e2 = _single_champ(init_model, init_sha, "E0_INITIAL")
    if fusion:
        e2 = dict(e2)
        e2["models"] = [init_model]
        e2["weights"] = [1.0]
        e2["calibrations"] = [None]
        e2["priors"] = [None]
        a_model = init_model
    pending: Optional[Dict[str, Any]] = None
    pending_effect: Optional[Dict[str, Any]] = None
    promotions: List[Dict[str, Any]] = []
    candidates_used = 0
    rollbacks: List[Dict[str, Any]] = []
    previous_stable: Optional[Dict[str, Any]] = None
    consecutive_alerts = 0
    rows: List[Dict[str, Any]] = []
    e2_batches: Dict[int, Dict[str, Any]] = {}
    training_seconds = 0.0
    train_steps = 0

    for round_index in range(1, 7):
        event = events[round_index]
        event_id = str(event["event_id"])
        if pending_effect and int(pending_effect["effective_from_index"]) <= round_index:
            previous_stable = {"sha": str(e2["sha"]),
                               "metrics": dict(pending_effect.get("incumbent_metrics") or {}),
                               "champ": copy.deepcopy(e2)}
            e2 = pending_effect["champ"]
            promotions.append({
                "candidate_id": pending_effect["candidate_id"],
                "decided_event_id": pending_effect["decided_event_id"],
                "effective_event_id": event_id,
                "from_sha": previous_stable["sha"],
                "to_sha": e2["sha"]})
            pending_effect = None
            consecutive_alerts = 0
        e2_metrics = champ_metrics(lab, e2, round_index, "E2:" + str(e2["sha"]))
        e2_batches[round_index] = e2_metrics
        row: Dict[str, Any] = {"event_id": event_id,
                               "E2_metrics": e2_metrics,
                               "E0_metrics": e0_metrics[round_index],
                               "arm": e2["arm"]}
        # 1) 待评候选的前向门控
        if pending is not None:
            cand_metrics = champ_metrics(lab, pending["champ"], round_index,
                                         "CAND:" + pending["candidate_id"])
            verdict = gate_check(cand_metrics, e2_metrics)
            gate_record = {"candidate_id": pending["candidate_id"],
                           "verdict": verdict, "cand_metrics": cand_metrics}
            if round_index + 1 <= 6:
                cand_next = champ_metrics(lab, pending["champ"], round_index + 1,
                                          "CANDNEXT:" + pending["candidate_id"])
                gate_record["candidate_next_batch"] = {
                    "event_id": str(events[round_index + 1]["event_id"]),
                    "macro_f1": cand_next["macro_f1_fixed6"],
                    "class4_recall": cand_next["class4_recall"],
                    "class6_recall": cand_next["class6_recall"]}
            row["gate"] = gate_record
            if verdict["decision"] == "PASS":
                if len(promotions) >= max_promotions:
                    row["promotion_blocked"] = "MAX_PROMOTIONS"
                    pending = None
                else:
                    pending_effect = {
                        "candidate_id": pending["candidate_id"],
                        "champ": pending["champ"],
                        "effective_from_index": round_index + 1,
                        "decided_event_id": event_id,
                        "incumbent_metrics": e2_metrics}
                    pending = None
            else:
                pending = None
        # 2) 监测/回滚
        if promotions and pending_effect is None:
            alerts = traj.monitor_alerts(e2_metrics, e0_metrics[round_index])
            consecutive_alerts = consecutive_alerts + 1 if alerts else 0
            rb = traj.rollback_trigger(e2_metrics, e0_metrics[round_index],
                                       (previous_stable or {}).get("metrics") or {})
            row["monitor"] = {"n_alerts": len(alerts),
                              "consecutive_alerts": consecutive_alerts}
            if rb["trigger"] and previous_stable is not None:
                rollbacks.append({"event_id": event_id, **rb})
                e2 = copy.deepcopy(previous_stable["champ"])
        # 3) 决策 + 训练
        ctx = {"round_index": round_index, "event": event,
               "e2_metrics": e2_metrics, "e0_metrics": e0_metrics[round_index],
               "candidates_used": candidates_used,
               "max_candidates": max_candidates,
               "has_pending": pending is not None,
               "promotions_used": len(promotions),
               "max_promotions": max_promotions,
               "has_future_event": round_index < 6,
               "history": rows}
        decision = policy(ctx)
        row["decision"] = decision
        if (decision["decision"] == "TRAIN"
                and candidates_used < max_candidates
                and round_index < 6 and pending is None):
            rows_fit, pool_meta = lab.pool.pool(round_index)
            if fusion:
                recent_rows = [row_item for row_item in rows_fit
                               if row_item.get("event_id") != "init_fit"]
                fit_rows = rows_fit if fusion.get("b_fit", "full") == "full" \
                    else recent_rows
                parent = (e2["models"][1] if len(e2["models"]) > 1
                          else e2["models"][0])
                fit_rows = _train_variant_rows(lab, training, recent_rows)
                candidate_b = lab.package.load_model(Path(template["path"]))
                candidate_b.params = {key: np.array(value, copy=True)
                                      for key, value in parent.params.items()}
                candidate_b.first = {key: np.array(value, copy=True)
                                     for key, value in parent.first.items()}
                candidate_b.second = {key: np.array(value, copy=True)
                                      for key, value in parent.second.items()}
                candidate_b.meta = dict(parent.meta)
                fit_rows = _train_variant_rows(lab, training, fit_rows)
                x_fit, y_fit = _arrays(fit_rows)
                t0 = time.time()
                off.fit_variant(candidate_b, x_fit, y_fit,
                                {key: value for key, value in training.items()
                                 if key not in ("name", "replay")})
                training_seconds += time.time() - t0
                train_steps += int(candidate_b.meta["steps"])
                b_prior = _prior_from_rows(fit_rows)
                candidate_champ = {
                    "models": [e2["models"][0], candidate_b],
                    "weights": [float(fusion["alpha"]),
                                1.0 - float(fusion["alpha"])],
                    "calibrations": [None, calibration],
                    "priors": [None, b_prior],
                    "sha": "cand{}-fusion".format(candidates_used + 1),
                    "arm": "fusion"}
            else:
                t0 = time.time()
                candidate_model = _fit_candidate(lab, template, e2["models"][0],
                                                 rows_fit, training)
                training_seconds += time.time() - t0
                train_steps += int(candidate_model.meta["steps"])
                fit_prior = _prior_from_rows(rows_fit)
                candidate_champ = _single_champ(
                    candidate_model, "cand{}".format(candidates_used + 1),
                    "candidate", calibration, fit_prior)
            candidates_used += 1
            candidate_id = "cand-A-{}-{}".format(round_index, candidates_used)
            pending = {"candidate_id": candidate_id, "champ": candidate_champ,
                       "fit_pool": pool_meta}
            row["candidate_trained"] = {
                "candidate_id": candidate_id, "n_fit": len(rows_fit),
                "fit_events": pool_meta["events"],
                "steps_after": train_steps}
        rows.append(row)

    e2_scores = [e2_batches[index]["macro_f1_fixed6"] for index in range(1, 7)]
    e0_scores = [e0_metrics[index]["macro_f1_fixed6"] for index in range(1, 7)]
    return {
        "config": {"training_name": training.get("name"),
                   "training": {key: value for key, value in training.items()
                                if key != "name"},
                   "calibration": calibration,
                   "policy": decision.get("policy_name") if decision else None,
                   "max_total_candidates": max_candidates,
                   "max_promotions": max_promotions,
                   "fusion": dict(fusion) if fusion else None},
        "E0_macro_f1_per_batch": [round(v, 9) for v in e0_scores],
        "E0_mean_macro_f1": round(float(np.mean(e0_scores)), 9),
        "E2_macro_f1_per_batch": [round(v, 9) for v in e2_scores],
        "E2_mean_macro_f1": round(float(np.mean(e2_scores)), 9),
        "worst_batch": round(float(np.min(e2_scores)), 9),
        "promotions": promotions,
        "n_candidates": candidates_used,
        "n_promotions": len(promotions),
        "rollbacks": rollbacks,
        "budget_ok": (candidates_used <= max_candidates
                      and len(promotions) <= max_promotions),
        "train_steps": train_steps,
        "training_seconds": round(training_seconds, 3),
        "wall_seconds": round(time.time() - started, 3),
        "decisions": [
            {"event_id": item["event_id"],
             "decision": item["decision"]["decision"],
             "reason_code": item["decision"]["reason_code"],
             "hits": item["decision"].get("hits") or [],
             "candidate_trained": bool(item.get("candidate_trained")),
             "gate": (None if not item.get("gate") else
                      {"candidate_id": item["gate"]["candidate_id"],
                       "verdict": item["gate"]["verdict"]["decision"],
                       "reason_code": item["gate"]["verdict"]["reason_code"]}),
             "E2_macro_f1": item["E2_metrics"]["macro_f1_fixed6"]}
            for item in rows],
        "key_batches": {
            str(events[index]["event_id"]): {
                "macro_f1": e2_batches[index]["macro_f1_fixed6"],
                "class4_recall": e2_batches[index]["class4_recall"],
                "class4_precision": e2_batches[index]["class4_precision"],
                "class6_recall": e2_batches[index]["class6_recall"],
                "class6_to_class4_rate": e2_batches[index]["class6_to_class4_rate"],
                "class1_recall": e2_batches[index]["class1_recall"],
                "class1_precision": e2_batches[index]["class1_precision"],
            } for index in range(1, 7)},
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# M0 交叉验证/重训
# ---------------------------------------------------------------------------
def stratified_folds(y: np.ndarray, k: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence([seed, 20261113]))
    folds: List[List[int]] = [[] for _ in range(k)]
    for label in range(6):
        indices = np.where(y == label)[0]
        order = rng.permutation(len(indices))
        for pos, index in enumerate(indices[order]):
            folds[pos % k].append(int(index))
    return [np.asarray(sorted(fold), dtype=np.int64) for fold in folds]


M0_GRID: List[Dict[str, Any]] = [
    {"name": "official-ce-ep20", "kind": "ce", "epochs": 20},
    {"name": "official-ce-ep10", "kind": "ce", "epochs": 10},
    {"name": "official-ce-ep30", "kind": "ce", "epochs": 30},
    {"name": "wce-invsqrt-ep20", "kind": "ce", "epochs": 20,
     "class_weights": {"formula": "inverse_sqrt"}},
    {"name": "wce-invsqrt-ep10", "kind": "ce", "epochs": 10,
     "class_weights": {"formula": "inverse_sqrt"}},
    {"name": "ls0.05-ep20", "kind": "ls", "epochs": 20,
     "label_smoothing": 0.05},
    {"name": "ls0.05-invsqrt-ep20", "kind": "ls", "epochs": 20,
     "label_smoothing": 0.05, "class_weights": {"formula": "inverse_sqrt"}},
    {"name": "ls0.10-invsqrt-ep20", "kind": "ls", "epochs": 20,
     "label_smoothing": 0.10, "class_weights": {"formula": "inverse_sqrt"}},
    {"name": "ls0.05-invsqrt-ep10", "kind": "ls", "epochs": 10,
     "label_smoothing": 0.05, "class_weights": {"formula": "inverse_sqrt"}},
]


def m0_cross_validate(lab: Lab, *, folds: int = 5,
                      cv_seed: int = 20261113,
                      seeds: Sequence[int] = (42, 7, 123)
                      ) -> Dict[str, Any]:
    y = lab.init_y
    split = stratified_folds(y, folds, cv_seed)
    results: List[Dict[str, Any]] = []
    for config in M0_GRID:
        per_seed: List[Dict[str, Any]] = []
        for seed in seeds:
            scores: List[float] = []
            losses: List[float] = []
            for fold_index in range(folds):
                val_idx = split[fold_index]
                train_idx = np.concatenate(
                    [split[i] for i in range(folds) if i != fold_index])
                x_train, y_train = lab.init_x[train_idx], y[train_idx]
                x_val, y_val = lab.init_x[val_idx], y[val_idx]
                model = lab.make_model(x_train, y_train, seed=int(seed))
                variant = {"kind": str(config.get("kind", "ce")),
                           "epochs": int(config.get("epochs", 20))}
                if config.get("label_smoothing"):
                    variant["label_smoothing"] = float(config["label_smoothing"])
                if config.get("class_weights"):
                    variant["class_weights"] = dict(config["class_weights"])
                before = int(model.meta["epochs"])
                off.fit_variant(model, x_train, y_train, variant)
                metrics = _flat_metrics(model.predict(x_val), y_val,
                                        "cv-{}".format(fold_index))
                scores.append(metrics["macro_f1_fixed6"])
                del before
            per_seed.append({"seed": int(seed),
                             "cv_macro_f1_mean": round(float(np.mean(scores)), 6),
                             "cv_macro_f1_std": round(float(np.std(scores)), 6),
                             "cv_folds": [round(float(v), 6) for v in scores]})
        seed_means = [item["cv_macro_f1_mean"] for item in per_seed]
        results.append({
            "config": dict(config),
            "cv_macro_f1_mean_over_seeds": round(float(np.mean(seed_means)), 6),
            "cv_macro_f1_std_over_seeds": round(float(np.std(seed_means)), 6),
            "per_seed": per_seed,
        })
    results.sort(key=lambda item: -item["cv_macro_f1_mean_over_seeds"])
    return {"cv_seed": cv_seed, "folds": folds, "seeds": list(seeds),
            "n_init_fit": int(len(y)),
            "class_counts": {str(label): int((y == label - 1).sum())
                             for label in LABELS},
            "results": results}


def m0_evaluate(lab: Lab, model: Any) -> Dict[str, Any]:
    """事后 DEV_REPLAY 观察（不参与 M0 选择），供报告与轨迹初值使用。"""
    rows = {}
    for index in range(1, 7):
        metrics = lab.metrics(model, index, tag="M0-E0")
        rows[str(lab.events[index]["event_id"])] = {
            "macro_f1": metrics["macro_f1_fixed6"],
            "class4_recall": metrics["class4_recall"],
            "class4_precision": metrics["class4_precision"],
            "class1_recall": metrics["class1_recall"],
            "class6_recall": metrics["class6_recall"],
        }
    return rows


# ---------------------------------------------------------------------------
# 模式：sanity
# ---------------------------------------------------------------------------
def mode_sanity(lab: Lab, out_root: Path) -> Dict[str, Any]:
    started = time.time()
    config = {"training": dict(R4_PRESET), "calibration": dict(R4_CALIB),
              "policy": policy_r4_trigger}
    result = simulate(lab, init_model=lab.official_model(),
                      init_sha=str(lab.context["initial_sha"]),
                      training=config["training"], calibration=config["calibration"],
                      policy=config["policy"], tag="sanity")
    result["config"]["policy"] = "P0_r4_trigger"
    run_dir = out_root / ("gas-r5-sanity-{}".format(_stamp()))
    _write_json(run_dir / "sanity.json",
                {"run_id": run_dir.name,
                 "evidence_class": "A_SIMULATED",
                 "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
                 "expected_r4_e2_mean": 0.688996,
                 "result": result,
                 "wall_seconds": round(time.time() - started, 3)})
    print("SANITY E2 per batch:", result["E2_macro_f1_per_batch"])
    print("SANITY E2 mean:", result["E2_mean_macro_f1"],
          "promotions:", result["n_promotions"],
          "candidates:", result["n_candidates"])
    print("RUN_DIR=" + str(run_dir))
    return result


# ---------------------------------------------------------------------------
# 模式：m0
# ---------------------------------------------------------------------------
def mode_m0(lab: Lab, out_root: Path) -> Dict[str, Any]:
    started = time.time()
    run_dir = out_root / ("gas-r5-m0-{}".format(_stamp()))
    run_dir.mkdir(parents=True, exist_ok=True)
    cv = m0_cross_validate(lab)
    _write_json(run_dir / "m0_cv.json", cv)
    best = dict(cv["results"][0]["config"])
    # 最终 M0：用 CV 选出的配置在全部 init_fit（1349 行，部署前获准数据）上重训
    model = lab.train_m0(best, lab.init_x, lab.init_y)
    artifact = lab.save_model(model, run_dir / "checkpoint.npz")
    e0_view = m0_evaluate(lab, model)
    report = {
        "run_id": run_dir.name,
        "schema": "zxe-gas-r5-m0/1.0",
        "created_at": _utc_now(),
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "purpose": "G4：在 init_fit（batch1+batch2 去20%旧域留出=1349行，部署前获准数据）"
                   "上重训初始 MLP，作为 r5 新 M0 臂；模型选择只用 init_fit 内部 5 折分层 CV。",
        "init_fit": {"n_rows": cv["n_init_fit"],
                     "class_counts": cv["class_counts"],
                     "source": "configs/data_splits/gas_e0e2_mlp_full.json roles.init_fit",
                     "label_access": "available_before_deploy"},
        "selection_rule": "5折分层 CV（seed=20261113）× 3 seeds 的 val fixed6 macro-F1 均值最大的配置；"
                          "batch3-8 指标不参与选择（仅事后 DEV_REPLAY 观察）。",
        "selected_config": best,
        "selected_cv": cv["results"][0],
        "all_cv_results": cv["results"],
        "artifact": artifact,
        "post_hoc_dev_replay_e0": e0_view,
        "r4_official_checkpoint": {
            "path": str(lab.context["initial_path"]),
            "sha256": str(lab.context["initial_sha"]),
            "note": "r4 初始制品（只用 batch1 445 行官方训练）；r5 作为对照臂保留"},
        "numpy_version": numpy_version(),
        "python_version": sys.version.split()[0],
        "wall_seconds": round(time.time() - started, 3),
    }
    _write_json(run_dir / "m0_report.json", report)
    print("SELECTED_CONFIG:", json.dumps(best, ensure_ascii=False))
    print("M0_SHA256:", artifact["sha256"])
    print("M0_BYTES:", artifact["bytes"])
    print("M0_CV:", cv["results"][0]["cv_macro_f1_mean_over_seeds"])
    print("M0_E0_DEV_REPLAY:", json.dumps(e0_view, ensure_ascii=False))
    print("RUN_DIR=" + str(run_dir))
    return report


def numpy_version() -> str:
    import numpy
    return numpy.__version__


# ---------------------------------------------------------------------------
# 模式：traj（策略矩阵 / 强制时点 / 回放）
# ---------------------------------------------------------------------------
def _load_init(lab: Lab, init_choice: str, m0_path: Optional[Path]) -> Dict[str, Any]:
    if init_choice == "official":
        return {"model": lab.official_model(),
                "sha": str(lab.context["initial_sha"]),
                "template": Path(lab.context["initial_path"]),
                "name": "r4-official-checkpoint"}
    if not m0_path or not Path(m0_path).is_file():
        raise SystemExit("需要 --m0-artifact 指向 r5 重训 M0 checkpoint.npz")
    artifact = Path(m0_path)
    model = lab.package.load_model(artifact)
    return {"model": model, "sha": _sha256_file(artifact),
            "template": artifact, "name": "r5-retrained-m0"}


TRAJ_TRAININGS: List[Dict[str, Any]] = [
    R4_PRESET, WCE_PRESET, FULL_PRESET,
    {"name": "ls-invsqrt-c4x2", "kind": "ls", "label_smoothing": 0.05,
     "class_weights": {"formula": "inverse_sqrt", "multipliers": {"4": 2.0}},
     "epochs": 5},
    {"name": "replay-balanced-ls", "kind": "ls", "label_smoothing": 0.05,
     "replay": "balanced", "epochs": 5},
    {"name": "replay-c6-heavy-ls", "kind": "ls", "label_smoothing": 0.05,
     "replay": "class6_heavy", "epochs": 5},
    {"name": "replay-c46-heavy-ls", "kind": "ls", "label_smoothing": 0.05,
     "replay": "class46_heavy", "epochs": 5},
    {"name": "recent-only-ls", "kind": "ls", "label_smoothing": 0.05,
     "replay": "recent_only", "epochs": 5},
]
TRAJ_CALIBS: List[Optional[Dict[str, Any]]] = [
    None, R4_CALIB,
    {"kind": "prior_boost", "tau": 0.4,
     "per_class_tau": {"4": 0.0}, "extra_boost": {"6": 1.5}},
]


def mode_traj(lab: Lab, out_root: Path, *, init_choice: str,
              m0_path: Optional[Path],
              training_names: Optional[Sequence[str]] = None,
              policy_names: Optional[Sequence[str]] = None,
              calib_names: Optional[Sequence[str]] = None,
              variant_policy: str = "P4_opportunity") -> Dict[str, Any]:
    started = time.time()
    init = _load_init(lab, init_choice, m0_path)
    if init["model"] is not lab.official_model():
        init["model"]._r5_tag = "init-r5"
    else:
        init["model"]._r5_tag = "init-r4"
    results: List[Dict[str, Any]] = []
    policy_keys = list(policy_names or ["P0_r4_trigger", "P3_bootstrap_first",
                                        "P1_always_train",
                                        "P2_deferred_evidence"])
    training_list = [item for item in TRAJ_TRAININGS
                     if training_names is None
                     or item["name"] in set(training_names)]
    calib_list: List[Tuple[str, Optional[Dict[str, Any]]]] = [
        ("none", None), ("r4-calib", R4_CALIB), ("tau0.4-c4x0", TRAJ_CALIBS[2])]
    if calib_names:
        wanted = set(calib_names)
        calib_list = [item for item in calib_list if item[0] in wanted]
    # 1) 策略矩阵：P0-P3/机会策略 × r4 默认预设与校准
    for policy_name in policy_keys:
        spec = POLICIES[policy_name]
        result = simulate(
            lab, init_model=init["model"], init_sha=init["sha"][:12],
            training=R4_PRESET, calibration=R4_CALIB,
            policy=spec["policy"], tag=policy_name,
            template_path=init["template"])
        result["config"]["policy"] = policy_name
        result["config"]["policy_desc"] = spec["desc"]
        result["config"]["init"] = init["name"]
        result["config"]["calibration_label"] = "r4-calib"
        results.append(result)
    # 2) 训练/回放/校准变体（固定所选策略）
    variant_spec = POLICIES.get(variant_policy) or POLICIES["P4_opportunity"]
    for training in training_list:
        if training["name"] == R4_PRESET["name"]:
            continue
        for label, calibration in calib_list:
            result = simulate(
                lab, init_model=init["model"], init_sha=init["sha"][:12],
                training=training, calibration=calibration,
                policy=variant_spec["policy"], tag=training["name"],
                template_path=init["template"])
            result["config"]["policy"] = variant_policy
            result["config"]["policy_desc"] = variant_spec["desc"]
            result["config"]["init"] = init["name"]
            result["config"]["calibration_label"] = label
            results.append(result)
    results.sort(key=lambda item: -item["E2_mean_macro_f1"])
    run_dir = out_root / ("gas-r5-traj-{}-{}".format(init_choice, _stamp()))
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": run_dir.name,
               "created_at": _utc_now(),
               "evidence_class": "A_SIMULATED",
               "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
               "init": {"choice": init_choice, "sha256": init["sha"],
                        "name": init["name"]},
               "note": "因果轨迹仿真（冻结触发/门控/预算）；batch3-8 为 DEV_REPLAY，"
                       "不是独立泛化证据。",
               "n_configs": len(results),
               "results": results,
               "wall_seconds": round(time.time() - started, 3)}
    _write_json(run_dir / "trajectory.json", payload)
    lines = ["# r5 因果轨迹（冻结门控/预算；DEV_REPLAY）", "",
             "init = {}（sha {}）".format(init["name"], init["sha"][:12]), "",
             "| # | policy | training | calib | b3 | b4 | b5 | b6 | b7 | b8 | mean | E0mean | prom | cand | steps | train_s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rank, item in enumerate(results[:40], start=1):
        b = item["E2_macro_f1_per_batch"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.6f} | {:.6f} | {} | {} | {} | {} |".format(
            rank, item["config"]["policy"], item["config"]["training_name"],
            item["config"]["calibration_label"],
            *["{:.4f}".format(v) for v in b],
            item["E2_mean_macro_f1"], item["E0_mean_macro_f1"],
            item["n_promotions"], item["n_candidates"],
            item["train_steps"], item["training_seconds"]))
    (run_dir / "trajectory_summary.md").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")
    print("\n".join(lines[:22]))
    print("RUN_DIR=" + str(run_dir))
    return payload


# ---------------------------------------------------------------------------
# 模式：fusion
# ---------------------------------------------------------------------------
def _error_correlation(lab: Lab, model_a: Any, model_b: Any,
                       calibration_b: Optional[Mapping[str, Any]],
                       prior_b: Optional[np.ndarray],
                       round_index: int) -> Dict[str, Any]:
    x, y = lab.arrays[round_index]
    pa = np.argmax(predict_matrix(model_a, x), axis=1)
    pb = np.argmax(predict_matrix(model_b, x, calibration_b, prior_b), axis=1)
    truth = y
    wrong_a = (pa != truth).astype(np.int64)
    wrong_b = (pb != truth).astype(np.int64)
    n = len(truth)
    both = int(((wrong_a == 1) & (wrong_b == 1)).sum())
    only_a = int(((wrong_a == 1) & (wrong_b == 0)).sum())
    only_b = int(((wrong_a == 0) & (wrong_b == 1)).sum())
    neither = int(((wrong_a == 0) & (wrong_b == 0)).sum())
    phi = ((both * neither - only_a * only_b)
           / math.sqrt(max((both + only_a) * (only_b + neither)
                           * (both + only_b) * (only_a + neither), 1)))
    return {"round_index": round_index, "n": n, "both_wrong": both,
            "only_a_wrong": only_a, "only_b_wrong": only_b,
            "neither_wrong": neither, "phi": round(float(phi), 6),
            "err_rate_a": round(float(wrong_a.mean()), 6),
            "err_rate_b": round(float(wrong_b.mean()), 6)}


def _artifact_bytes(path: Path) -> int:
    return int(Path(path).stat().st_size)


def mode_fusion(lab: Lab, out_root: Path, *, init_choice: str,
                m0_path: Optional[Path]) -> Dict[str, Any]:
    started = time.time()
    init = _load_init(lab, init_choice, m0_path)
    init["model"]._r5_tag = "fusion-A"
    results: List[Dict[str, Any]] = []
    # 1) 错误相关性：A=初始模型（M0），B=dev-01 训练（fit init_fit+batch3）的近期模型
    pool_rows, pool_meta = lab.pool.pool(1)
    t0 = time.time()
    candidate_b = _fit_candidate(lab, {"path": str(init["template"])},
                                 init["model"], pool_rows, R4_PRESET)
    train_seconds = time.time() - t0
    b_prior = _prior_from_rows(pool_rows)
    correlations = {index: _error_correlation(lab, init["model"], candidate_b,
                                              R4_CALIB, b_prior, index)
                    for index in range(2, 7)}
    candidate_bytes = _artifact_bytes(init["template"])
    # 2) α 扫描：E2 = α·A + (1-α)·B（六批静态评估，DEV_REPLAY 观察）
    alpha_rows: List[Dict[str, Any]] = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        batches = {}
        for index in range(1, 7):
            x, y = lab.arrays[index]
            probs = np.zeros((len(x), 6), dtype=np.float64)
            probs += alpha * predict_matrix(init["model"], x)
            probs += (1.0 - alpha) * predict_matrix(candidate_b, x, R4_CALIB, b_prior)
            metrics = _flat_metrics(probs, y, "fusion-a{}".format(alpha))
            batches[str(lab.events[index]["event_id"])] = {
                "macro_f1": metrics["macro_f1_fixed6"],
                "class4_recall": metrics["class4_recall"],
                "class4_precision": metrics["class4_precision"]}
        mean = float(np.mean([item["macro_f1"] for item in batches.values()]))
        alpha_rows.append({"alpha": alpha,
                           "per_batch": batches,
                           "mean_macro_f1": round(mean, 9)})
    # 3) 完整因果轨迹：A 固定为初始模型，B 逐事件重训（init_fit+已评分事件，c46 回放），
    #    α 固定；决策用 P4 机会时点（与最终 r5 方案同一策略，仅融合与否不同）。
    fusion_results: List[Dict[str, Any]] = []
    for alpha in (0.25, 0.5, 0.75):
        result = simulate(
            lab, init_model=init["model"], init_sha=init["sha"][:12],
            training=dict(R4_PRESET, replay="class46_heavy"),
            calibration=R4_CALIB,
            policy=make_schedule_policy([1, 4]), tag="fusion-a{}".format(alpha),
            template_path=init["template"],
            fusion={"alpha": alpha, "a_is_static_initial": True,
                    "b_fit": "full", "b_training": "c46-heavyy-replay"})
        result["config"]["policy"] = "P4_opportunity+fusion"
        result["config"]["init"] = init["name"]
        fusion_results.append(result)
    # 对照：无融合 P4 + c46 回放（与离线最优一致）
    control = simulate(lab, init_model=init["model"], init_sha=init["sha"][:12],
                       training=dict(R4_PRESET, replay="class46_heavy"),
                       calibration=R4_CALIB,
                       policy=make_schedule_policy([1, 4]), tag="fusion-control",
                       template_path=init["template"])
    control["config"]["policy"] = "P4_opportunity"
    control["config"]["init"] = init["name"]
    run_dir = out_root / ("gas-r5-fusion-{}-{}".format(init_choice, _stamp()))
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = {"run_id": run_dir.name, "created_at": _utc_now(),
               "evidence_class": "A_SIMULATED",
               "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
               "init": {"choice": init_choice, "sha256": init["sha"]},
               "definition": "P = α·P_A + (1-α)·P_B；A=初始模型（历史稳定），"
                             "B=近期自适应模型（init_fit+已评分事件或最近窗口，"
                             "带 r4 预注册逐类先验校准）；类别索引 0..5 固定对齐。",
               "static_alpha_scan": alpha_rows,
               "error_correlation": {str(k): v for k, v in correlations.items()},
               "causal_trajectory": {"control_no_fusion": control,
                                     "fusion": fusion_results},
               "cost": {"train_seconds_b_for_correlation": round(train_seconds, 3),
                        "artifact_bytes": candidate_bytes,
                        "inference_note": "融合推理为两次前向（成本约 2x 单模型）"},
               "wall_seconds": round(time.time() - started, 3)}
    _write_json(run_dir / "fusion.json", payload)
    lines = ["# r5 双模型融合离线消融（DEV_REPLAY）", "",
             "| α | mean | b3 | b4 | b5 | b6 | b7(class4_recall) | b8 |",
             "|---|---|---|---|---|---|---|---|"]
    for item in alpha_rows:
        b = item["per_batch"]
        lines.append("| {} | {:.6f} | {} | {} | {} | {} | {} | {} |".format(
            item["alpha"], item["mean_macro_f1"],
            *["{:.4f}".format(b[key]["macro_f1"]) for key in b],
            "{:.4f}({:.4f})".format(
                b["gas-mlp-dev-05"]["macro_f1"],
                b["gas-mlp-dev-05"]["class4_recall"]),
            ))
    lines.append("")
    lines.append("| 轨迹 | b3 | b4 | b5 | b6 | b7 | b8 | mean | prom | cand |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for label, item in [("no-fusion(P3)", control)] + [
            ("α={}".format(r["config"]["fusion"]["alpha"]), r)
            for r in fusion_results]:
        b = item["E2_macro_f1_per_batch"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {:.6f} | {} | {} |".format(
            label, *["{:.4f}".format(v) for v in b],
            item["E2_mean_macro_f1"], item["n_promotions"],
            item["n_candidates"]))
    (run_dir / "fusion_summary.md").write_text("\n".join(lines) + "\n",
                                                encoding="utf-8")
    print("\n".join(lines))
    print("RUN_DIR=" + str(run_dir))
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True,
                        choices=["sanity", "m0", "traj", "fusion"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    parser.add_argument("--init", default="official",
                        choices=["official", "r5m0"])
    parser.add_argument("--m0-artifact", default=None)
    parser.add_argument("--trainings", default=None,
                        help="逗号分隔的训练变体名（traj 模式）")
    parser.add_argument("--policies", default=None,
                        help="逗号分隔的策略名（traj 模式）")
    parser.add_argument("--calibs", default=None,
                        help="逗号分隔的校准标签（traj 模式）")
    parser.add_argument("--variant-policy", default="P4_opportunity",
                        help="训练变体扫描所用的决策策略（traj 模式）")
    args = parser.parse_args(argv)
    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    if not str(data_root):
        raise SystemExit("需要 --data-root 或 ZHIXUN_DATA_ROOT")
    out_root = Path(args.out_root)
    lab = Lab(data_root)
    print("DATA_LOADED init_fit={} dev_rows={}".format(
        len(lab.init_rows),
        sum(len(lab.events[i]["samples"]) for i in range(1, 7))))
    if args.mode == "sanity":
        mode_sanity(lab, out_root)
    elif args.mode == "m0":
        mode_m0(lab, out_root)
    elif args.mode == "traj":
        mode_traj(lab, out_root, init_choice=args.init,
                  m0_path=Path(args.m0_artifact) if args.m0_artifact else None,
                  training_names=(args.trainings.split(",")
                                  if args.trainings else None),
                  policy_names=(args.policies.split(",")
                                if args.policies else None),
                  calib_names=(args.calibs.split(",") if args.calibs else None),
                  variant_policy=args.variant_policy)
    elif args.mode == "fusion":
        mode_fusion(lab, out_root, init_choice=args.init,
                    m0_path=Path(args.m0_artifact) if args.m0_artifact else None)
    print("BATCH9_10_OPENS=0 (OfflineGasFileSource 只装 init_fit+dev batch3..8)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
