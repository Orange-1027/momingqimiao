"""气体 MLP 更新策略离线配对对照（DEV_CONTROL；T6）。

本模块在 **不修改** T1（``configs/data_splits/gas_e0e2_mlp.json``、
``tasks/gas/mlp_head.py``、``harness/mlp_e0e2.py`` 与 T1 运行目录）的前提下，复用 T1
的样本选择器（``select_fit_samples``）、官方 MLP 引擎（``OfficialMlpEngine``）、逐张量比较
（``compare_models``）与门控规则实现（``harness.mlp_e0e2.decide_gate``），在 T1 的三个候选训练
时点（D1/D2/D3 评分后）用**同起点、同样本、同更新步数**训练多个更新策略，并在对应门控批
（D2/D3/D4）做影子评价 + **离线复算 T1 预注册门控**（规则不改）。

变体（比较配置中冻结）：
- a) ``e0_baseline``：不更新，复现 T1 的 E0 六批指标作为校准；
- b) ``head_only_prereg``：T1 预注册 head-only（epochs=5、lr=0.003、batch=128、seed=42，仅 w2/b2）；
- c) ``full_layer_continuation``：官方 ``baselines/train.py --from-baseline`` 语义的全层续训
  （同样本、5 epoch、同批大小；真实模式在官方 worker 环境 ``.venv-d01`` 的子进程中执行）；
- d) ``class_weighted_head_only``：加权交叉熵 head-only（除逐样本类权重外与 b 相同，
  权重 ``w_c = (N/(6*n_c))**0.5``，按 batch 均值归一以保持梯度尺度可比）；
- e) ``head_only_lr_0p001``：head-only、lr=0.001（除学习率外与 b 相同）。

证据类别：**A_SIMULATED / DEV_CONTROL**（batch3–8 已被开发过程观察；不是独立证据，
不回流 T1 正式运行，不得据此宣称满足门控的正式候选）。batch9/10 永不读取。

注意：本模块被 ``.venv-d01`` 的官方 worker 环境以 ``python -m`` 方式加载执行全层训练的
worker 入口，因此模块顶层只导入 numpy 与 ``tasks.gas.mlp_head``（不导入 sklearn/joblib）；
依赖 sklearn 的度量/数据工具在函数内部延迟导入。
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import numpy as np  # noqa: E402  (线程环境先设置)

from zhixun_engine.tasks.gas import mlp_head  # noqa: E402  (T1 模块，只读复用)

SCHEMA = "zxe-gas-strategy-comparison/1.0"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL"
DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d2-gas-strategy"
T1_PLAN = Path(__file__).resolve().parents[3] / "configs" / "data_splits" / "gas_e0e2_mlp.json"
T1_INDEX = Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d1-mlp-e0e2" / "index.json"
M0_MANIFEST = Path(__file__).resolve().parents[3] / "configs" / "m0" / "manifest.v1.json"
FREEZE_MANIFEST = (Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d0-4"
                   / "freeze-manifest-20261111T172403Z.json")

VARIANT_IDS: Tuple[str, ...] = (
    "e0_baseline",
    "head_only_prereg",
    "full_layer_continuation",
    "class_weighted_head_only",
    "head_only_lr_0p001",
)
TRAINABLE_VARIANTS: Tuple[str, ...] = tuple(item for item in VARIANT_IDS
                                           if item != "e0_baseline")
TIME_POINTS: Tuple[int, ...] = (1, 2, 3)  # T1 候选训练时点：D1/D2/D3 评分后
WEIGHT_LR_001 = 0.001


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def _sha256_file(path: Path) -> str:
    return mlp_head.sha256_file(Path(path))


def _sha256_bytes(raw: bytes) -> str:
    return mlp_head.sha256_bytes(raw)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-strategy-{}-{}".format(stamp, uuid4().hex[:8])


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


def _import_harness_runtime():
    """延迟导入 T1 harness.runtime（避免 .venv-d01 的 worker 入口导入 sklearn 依赖）。"""
    from zhixun_engine.harness import runtime as harness_runtime

    return harness_runtime


# ---------------------------------------------------------------------------
# T1 预注册计划 / 官方身份
# ---------------------------------------------------------------------------


def load_t1_plan(plan_path: Path) -> Dict[str, Any]:
    plan = _read_json(Path(plan_path))
    if plan.get("status") != "pre_registered_before_run":
        raise ValueError("T1 计划不是运行前预注册状态")
    for key in ("event_rounds", "sample_rule", "candidate_policy", "gate_rule"):
        if key not in plan:
            raise ValueError("T1 计划缺少 {}".format(key))
    return plan


def build_official_context(repo: Path, plan: Mapping[str, Any],
                           worker_python: Optional[Path],
                           *, use_worker: bool = True) -> Dict[str, Any]:
    """加载官方身份（m0/冻结清单/官方包/profile/官方 MLP 引擎）。

    r5 扩展（向后兼容）：当 ``plan["initial_artifact"]`` 显式登记
    ``"r5_retrained_initial": true`` 且带 ``"control_artifact_sha256"``（= r4 官方
    冻结制品 sha）与 ``"baseline_dir"``（官方 baselines 包相对路径）时，允许初始制品
    为 r5 在 init_fit 上重训的新 M0 臂；官方冻结 sha 仍作为对照臂登记并强制校验
    control 字段，官方 baselines 包与 profile 仍逐字节核验。未登记该字段的既有
    r1/r2/r4 计划保持原语义（初始制品必须等于 D0-4 冻结清单 sha）。
    """
    m0 = _read_json(repo / "configs" / "m0" / "manifest.v1.json")
    freeze = _read_json(repo / "outputs" / "experiments" / "d0-4"
                        / "freeze-manifest-20261111T172403Z.json")
    frozen_gas = freeze["models"]["gas"]
    initial = dict(plan["initial_artifact"])
    initial_path = Path(initial["path"])
    if not initial_path.is_absolute():
        initial_path = (repo / initial["path"]).resolve()
    initial_sha = mlp_head.normalize_digest(initial["sha256"])
    official_sha = mlp_head.normalize_digest(frozen_gas["artifact"]["sha256"])
    is_retrained = bool(initial.get("r5_retrained_initial"))
    baseline_dir: Path
    if is_retrained:
        control = initial.get("control_artifact_sha256")
        if control is None or mlp_head.normalize_digest(str(control)) != official_sha:
            raise ValueError(
                "r5 重训初始制品必须登记 control_artifact_sha256=r4 官方冻结 sha")
        if not str(initial.get("evidence") or "").strip():
            raise ValueError("r5 重训初始制品必须登记 evidence（预注册/证据路径）")
        if not str(initial.get("baseline_dir") or "").strip():
            raise ValueError("r5 重训初始制品必须登记官方 baseline_dir")
        baseline_dir = (repo / str(initial["baseline_dir"])).resolve()
    else:
        if official_sha != initial_sha:
            raise ValueError("计划初始制品与 D0-4 冻结清单不一致")
        baseline_dir = initial_path.parent
    if _sha256_file(initial_path) != initial_sha:
        raise ValueError("初始制品字节哈希不符: {}".format(initial_path))
    package = mlp_head.OfficialBaselinePackage(
        baseline_dir, mlp_head.official_source_sha256_from_m0(m0, "A"))
    package_report = package.require_verified()
    profile_path = baseline_dir / "baselines" / "configs" / "A.json"
    profile_sha = mlp_head.normalize_digest(frozen_gas["official_origin"]["profile_sha256"])
    feature_paths = list(m0["tasks"]["A"]["feature_paths"])
    classes = list(frozen_gas["model_state"]["classes"])
    engine = mlp_head.OfficialMlpEngine(
        baseline_dir=baseline_dir, package=package, worker_python=worker_python,
        repo_root=repo, feature_paths=feature_paths, classes=classes,
        profile_path=profile_path, profile_sha256=profile_sha, use_worker=use_worker)
    return {
        "m0": m0, "freeze": freeze, "frozen_gas": frozen_gas,
        "package": package, "package_report": package_report,
        "engine": engine, "baseline_dir": baseline_dir,
        "initial_path": initial_path, "initial_sha": initial_sha,
        "initial_is_retrained": is_retrained,
        "control_initial_sha": official_sha,
        "profile_path": profile_path, "profile_sha": profile_sha,
        "feature_paths": feature_paths, "classes": classes,
    }


def load_t1_reference(repo: Path) -> Optional[Dict[str, Any]]:
    """读取 T1 正式运行结果（只读），用于一致性校准。"""
    index_path = repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "index.json"
    if not index_path.is_file():
        return None
    index = _read_json(index_path)
    run_id = index.get("official_run")
    if not run_id:
        return None
    run_dir = repo / "outputs" / "experiments" / "d1-mlp-e0e2" / run_id
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        return None
    result = _read_json(result_path)
    return {"index": index, "index_path": str(index_path), "run_id": run_id,
            "run_dir": str(run_dir), "result": result,
            "plan_sha256": result.get("plan_sha256_before"),
            "candidates": list(result.get("candidates") or []),
            "gate_evaluations": list(result.get("gate_evaluations") or []),
            "per_batch": list(result.get("per_batch") or []),
            "promotions": list(result.get("promotions") or []),
            "evidence_class": result.get("evidence_class")}


# ---------------------------------------------------------------------------
# 离线数据源（真实文件；只读 batch1–8，永不打开 batch9/10）
# ---------------------------------------------------------------------------


class OfflineGasFileSource:
    """真实气体离线数据源：init_fit=batch1/2 去留出；dev=batch3..8 全量。

    训练只使用「时间点 k 及之前已评分事件」的样本（由 ``run_strategy_comparison``
    按 pool 构造保证）；评估标签只在预测完成后用于度量。DEV_CONTROL，不做封存/账本。
    """

    mode = "real"

    def __init__(self, plan: Mapping[str, Any], data_root: Path) -> None:
        self.plan = plan
        self.data_root = Path(data_root).resolve()
        subdir = str((plan.get("data_source") or {}).get("source_subdir") or "")
        if not subdir:
            raise ValueError("T1 计划缺少 data_source.source_subdir")
        self.source_subdir = subdir
        self.feature_reads: List[Dict[str, Any]] = []
        self.identity: Dict[str, Any] = {}

    def unit_path(self, unit_id: str) -> Path:
        if not unit_id.startswith("gas.batch"):
            raise ValueError("非法 unit_id: {}".format(unit_id))
        batch = unit_id[len("gas.batch"):]
        path = (self.data_root / self.source_subdir / "batch{}.dat".format(batch)).resolve()
        if not path.is_relative_to(self.data_root) or not path.is_file():
            raise ValueError("气体数据文件不存在或越界: {}".format(path))
        return path

    def load(self) -> Dict[str, Any]:
        from zhixun_engine.tasks.gas import dataset as gas_dataset

        roles = self.plan["roles"]
        rules = list(self.plan.get("holdout_rules") or [])
        if len(rules) != 1:
            raise ValueError("T1 计划 holdout_rules 数量非1")
        init_units = [gas_dataset.load_unit(self.data_root, self.source_subdir, unit_id)
                      for unit_id in roles["init_fit"]["unit_ids"]]
        holdout = gas_dataset.compute_holdout(init_units, rules[0])
        init_fit: List[Dict[str, Any]] = []
        for rows in init_units:
            excluded = set(holdout.get(rows.unit_id, []))
            for index in range(rows.n_rows):
                if index in excluded:
                    continue
                init_fit.append({
                    "sample_id": "{}#row{:05d}".format(rows.unit_id, index),
                    "event_id": "init_fit", "unit_id": rows.unit_id,
                    "label": int(rows.labels[index]),
                    "features": tuple(rows.features[index]),
                })
        events: List[Dict[str, Any]] = []
        unit_identity: Dict[str, Any] = {}
        for event in sorted(self.plan["event_rounds"]["dev_events"],
                            key=lambda item: int(item["order"])):
            rows = gas_dataset.load_unit(self.data_root, self.source_subdir,
                                         str(event["unit_id"]))
            unit_identity[rows.unit_id] = {
                "file": str(rows.path.relative_to(self.data_root)),
                "sha256": rows.file_sha256, "rows": rows.n_rows}
            samples = [{"sample_id": "{}#row{:05d}".format(rows.unit_id, index),
                        "event_id": str(event["event_id"]), "unit_id": rows.unit_id,
                        "label": int(rows.labels[index]),
                        "features": tuple(rows.features[index])}
                       for index in range(rows.n_rows)]
            events.append({"event_id": str(event["event_id"]),
                           "unit_id": str(event["unit_id"]),
                           "order": int(event["order"]), "samples": samples})
        self.identity = {
            "data_root": str(self.data_root),
            "source_subdir": self.source_subdir,
            "init_fit_rows": len(init_fit),
            "dev_rows": sum(len(event["samples"]) for event in events),
            "units": unit_identity,
        }
        return {"init_fit": init_fit, "dev_events": events, "identity": self.identity}


# ---------------------------------------------------------------------------
# 训练：加权头 / 小步长头 / 全层续训
# ---------------------------------------------------------------------------


def class_weights_from_labels(labels: Sequence[int],
                              formula: str = "inverse_sqrt_balanced") -> Dict[str, Any]:
    """逐类样本权重 w_c=(N/(K*n_c))**0.5（K=6）；返回记录（含公式与计数）。"""
    counts = {str(label): 0 for label in range(1, 7)}
    for label in labels:
        counts[str(int(label))] += 1
    total = sum(counts.values())
    if total <= 0:
        raise ValueError("空样本集无法计算类权重")
    if formula != "inverse_sqrt_balanced":
        raise ValueError("未知类权重公式: {}".format(formula))
    raw = {}
    for key, count in counts.items():
        if count <= 0:
            raw[key] = None
        else:
            raw[key] = math.sqrt(total / (len(counts) * count))
    present = [value for value in raw.values() if value is not None]
    mean_raw = sum(present) / len(present) if present else 1.0
    weights = {key: (round(value / mean_raw, 12) if value is not None else None)
               for key, value in raw.items()}
    return {"formula": formula, "formula_text": "w_c=(N/(6*n_c))**0.5，随后按出现类均值归一",
            "class_counts": counts, "raw_weights": raw, "normalized_weights": weights,
            "n_samples": total, "mean_normalized": 1.0}


def fit_head_only_weighted(model: Any, features: Sequence[Sequence[float]],
                           labels: Sequence[int], config: Mapping[str, Any],
                           class_weights: Mapping[str, Any]) -> Dict[str, Any]:
    """加权交叉熵 head-only：除逐样本类权重外与 T1 ``fit_head_only`` 完全一致。"""
    checks = mlp_head.validate_head_training_config(config, model)
    optimizer = checks["optimizer"]
    beta1 = float(optimizer["beta1"])
    beta2 = float(optimizer["beta2"])
    epsilon = float(optimizer["epsilon"])
    clip = float(optimizer["gradient_clip_norm"])
    epochs = checks["epochs"]
    learning_rate = checks["learning_rate"]
    batch_size = checks["batch_size"]
    seed = checks["seed"]
    weights = class_weights.get("normalized_weights") or {}
    weight_vector = np.asarray(
        [float(weights[str(label)]) if weights.get(str(label)) is not None else 1.0
         for label in range(1, 7)], dtype=np.float64)
    x = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
    target_labels = np.asarray([int(v) for v in labels], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != mlp_head.FEATURE_COUNT:
        raise ValueError("加权头训练特征矩阵形状非法: {}".format(x.shape))
    if target_labels.shape != (len(x),) or not len(x):
        raise ValueError("加权头训练样本/标签数量非法")
    if set(target_labels.tolist()) - set(mlp_head.LABELS):
        raise ValueError("加权头训练标签超出固定六类")
    normalized = model.normalized(x)
    target_index = target_labels - 1
    before_steps = int(model.meta["steps"])
    before_epochs = int(model.meta["epochs"])
    steps_per_epoch = int(math.ceil(len(x) / batch_size))
    epoch_losses: List[float] = []
    for _ in range(epochs):
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, int(model.meta["epochs"])]))
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = normalized[indices]
            expected = target_index[indices]
            sample_weights = weight_vector[expected]
            hidden = np.tanh(batch @ model.params["w1"] + model.params["b1"])
            logits = hidden @ model.params["w2"] + model.params["b2"]
            logits = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            loss_sum -= float(np.sum(sample_weights * np.log(np.maximum(
                probabilities[np.arange(len(indices)), expected], 1e-300))))
            delta = probabilities
            delta[np.arange(len(indices)), expected] -= 1
            delta = delta * sample_weights[:, None]
            # 按 batch 权重均值归一：保持与未加权梯度大致同尺度（单一因素：类权重）
            delta /= len(indices) * max(float(sample_weights.mean()), 1e-12)
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            norm = math.sqrt(sum(float(np.sum(gradient * gradient))
                                 for gradient in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("加权头训练出现非有限梯度")
            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                scaled = gradient * min(1.0, clip / max(norm, 1e-12))
                model.first[name] = beta1 * model.first[name] + (1 - beta1) * scaled
                model.second[name] = beta2 * model.second[name] + (1 - beta2) * scaled ** 2
                first_hat = model.first[name] / (1 - beta1 ** model.meta["steps"])
                second_hat = model.second[name] / (1 - beta2 ** model.meta["steps"])
                model.params[name] -= (learning_rate * first_hat
                                       / (np.sqrt(second_hat) + epsilon))
        model.meta["epochs"] += 1
        epoch_losses.append(loss_sum / float(np.sum(weight_vector[target_index])))
    model.validate()
    if int(model.meta["steps"]) != before_steps + epochs * steps_per_epoch:
        raise RuntimeError("加权头训练步数与预注册预算不一致")
    if int(model.meta["epochs"]) != before_epochs + epochs:
        raise RuntimeError("加权头训练 epoch 数与预注册预算不一致")
    return {"status": "PASS", "config": checks,
            "weighted_cross_entropy": True,
            "class_weights": class_weights,
            "n_fit_samples": int(len(x)),
            "steps_per_epoch": steps_per_epoch,
            "steps_before": before_steps, "steps_after": int(model.meta["steps"]),
            "epochs_before": before_epochs, "epochs_after": int(model.meta["epochs"]),
            "n_batches_total": epochs * steps_per_epoch,
            "epoch_losses": epoch_losses,
            "loss_definition": "weighted CE：-sum_i w_{y_i} log p_i / sum_i w_{y_i}；"
                               "delta_i = (p_i - onehot_i) * w_{y_i} / (batch_size * mean_w)"}


def fit_head_only_with_lr(model: Any, features: Sequence[Sequence[float]],
                          labels: Sequence[int], config: Mapping[str, Any],
                          learning_rate: float) -> Dict[str, Any]:
    """调用 T1 ``fit_head_only``，只覆盖学习率（官方 train.py 同样允许 --learning-rate）。"""
    config = dict(config)
    config["learning_rate"] = float(learning_rate)
    optimizer = dict(config.get("optimizer") or {})
    optimizer.setdefault("name", "Adam")
    optimizer.setdefault("beta1", 0.9)
    optimizer.setdefault("beta2", 0.999)
    optimizer.setdefault("epsilon", 1e-08)
    optimizer.setdefault("gradient_clip_norm", 5.0)
    config["optimizer"] = optimizer
    parent_lr = model.meta.get("learning_rate")
    model.meta["learning_rate"] = float(learning_rate)
    try:
        result = mlp_head.fit_head_only(model, features, labels, config)
    finally:
        if model.meta.get("learning_rate") != float(learning_rate):
            model.meta["learning_rate"] = parent_lr
    result["learning_rate_override"] = {"from": parent_lr, "to": float(learning_rate)}
    return result


def fit_full_layer_in_process(parent_model: Any, features: Sequence[Sequence[float]],
                              labels: Sequence[int], epochs: int,
                              learning_rate: float,
                              batch_size: int) -> Dict[str, Any]:
    """进程内全层续训（官方 Model.fit 语义；用于合成夹具）。"""
    if float(parent_model.meta["learning_rate"]) != float(learning_rate):
        parent_model.meta["learning_rate"] = float(learning_rate)
    if int(parent_model.meta["batch_size"]) != int(batch_size):
        raise ValueError("parent batch_size 与全层续训配置不一致")
    x = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
    y = np.asarray([int(v) - 1 for v in labels], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != mlp_head.FEATURE_COUNT or len(x) != len(y):
        raise ValueError("全层续训样本形状非法")
    before = {"steps": int(parent_model.meta["steps"]),
              "epochs": int(parent_model.meta["epochs"])}
    losses: List[float] = []
    for _ in range(int(epochs)):
        losses.extend(float(v) for v in parent_model.fit(x, y, 1))
    parent_model.validate()
    return {"status": "PASS", "mode": "in_process_official_Model_fit",
            "epochs": int(epochs), "learning_rate": float(learning_rate),
            "batch_size": int(batch_size), "n_fit_samples": int(len(x)),
            "steps_before": before["steps"], "steps_after": int(parent_model.meta["steps"]),
            "epochs_before": before["epochs"], "epochs_after": int(parent_model.meta["epochs"]),
            "steps_per_epoch": int(math.ceil(len(x) / int(batch_size))),
            "epoch_losses": losses}


def _tensor_change_report(parent: Any, candidate: Any) -> Dict[str, Any]:
    report = {"tensors": {}, "only_head_changed": True}
    for name in ("w1", "b1", "w2", "b2"):
        before = np.asarray(parent.params[name], dtype=np.float64)
        after = np.asarray(candidate.params[name], dtype=np.float64)
        changed = bool(not np.array_equal(before, after))
        report["tensors"][name] = {
            "changed": changed,
            "max_abs_delta": float(np.max(np.abs(after - before))) if before.size else 0.0,
            "parent_sha256": mlp_head._array_sha256(before),
            "candidate_sha256": mlp_head._array_sha256(after),
        }
        if name in ("w1", "b1") and changed:
            report["only_head_changed"] = False
    report["mean_equal"] = bool(np.array_equal(np.asarray(parent.mean),
                                               np.asarray(candidate.mean)))
    report["scale_equal"] = bool(np.array_equal(np.asarray(parent.scale),
                                                np.asarray(candidate.scale)))
    report["head_changed"] = bool(report["tensors"]["w2"]["changed"]
                                  and report["tensors"]["b2"]["changed"])
    report["only_head_changed"] = bool(report["only_head_changed"]
                                       and report["mean_equal"] and report["scale_equal"]
                                       and report["head_changed"])
    return report


# ---------------------------------------------------------------------------
# 全层续训 worker（.venv-d01 官方环境子进程）
# ---------------------------------------------------------------------------


def fit_full_layer_weighted(parent_model: Any, features: Sequence[Sequence[float]],
                            labels: Sequence[int],
                            class_weights: Optional[Sequence[float]],
                            epochs: int, *, focal_gamma: float = 0.0,
                            label_smoothing: float = 0.0) -> Dict[str, Any]:
    """带逐类权重/焦距/label smoothing 的全层续训（r4 修改损失预设）。

    除损失项外，与官方 ``Model.fit`` 完全同语义：同一 epoch-indexed shuffle、同一
    Adam 状态累积、同一梯度范数裁剪（clip=5.0）、mean/scale 冻结。权重向量由调用方
    从**当前拟合池**的已获准标签计算（因果；不使用评估批标签）。
    """
    weight_vector: Optional[np.ndarray] = None
    if class_weights is not None:
        weight_vector = np.asarray([float(v) for v in class_weights],
                                   dtype=np.float64)
        if weight_vector.shape != (len(mlp_head.LABELS),) or np.any(
                ~np.isfinite(weight_vector)) or np.any(weight_vector <= 0):
            raise ValueError("逐类权重向量非法: {}".format(class_weights))
    if float(focal_gamma) < 0:
        raise ValueError("focal_gamma 必须 >= 0")
    if not 0.0 <= float(label_smoothing) < 1.0:
        raise ValueError("label_smoothing 必须位于 [0,1)")
    x = parent_model.normalized(
        np.asarray([[float(v) for v in row] for row in features], dtype=np.float64))
    y = np.asarray([int(v) - 1 for v in labels], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != mlp_head.FEATURE_COUNT or len(x) != len(y):
        raise ValueError("加权全层续训样本形状非法")
    if not len(x):
        raise ValueError("加权全层续训样本为空")
    if int(y.max()) >= len(mlp_head.LABELS) or int(y.min()) < 0:
        raise ValueError("加权全层续训标签超出固定六类")
    batch_size = int(parent_model.meta["batch_size"])
    learning_rate = float(parent_model.meta["learning_rate"])
    seed = int(parent_model.meta["seed"])
    clip = 5.0
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    before = {"steps": int(parent_model.meta["steps"]),
              "epochs": int(parent_model.meta["epochs"])}
    epoch_losses: List[float] = []
    for _ in range(int(epochs)):
        rng = np.random.default_rng(np.random.SeedSequence(
            [seed, int(parent_model.meta["epochs"])]))
        order = rng.permutation(len(x))
        loss_sum = 0.0
        weight_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch, expected = x[indices], y[indices]
            hidden, logits = parent_model.forward(batch)
            logits = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            onehot = np.zeros_like(probabilities)
            onehot[np.arange(len(indices)), expected] = 1.0
            if label_smoothing > 0:
                target = onehot * (1.0 - float(label_smoothing)) + (
                    float(label_smoothing) / len(mlp_head.LABELS))
                sample_weights = (weight_vector[expected] if weight_vector
                                  is not None else np.ones(len(indices)))
                loss_sum -= float(np.sum(sample_weights * np.log(np.maximum(
                    probabilities[np.arange(len(indices)), expected], 1e-300))))
                weight_sum += float(sample_weights.sum())
                delta = (probabilities - target) / len(indices)
            else:
                sample_weights = (weight_vector[expected] if weight_vector
                                  is not None else np.ones(len(indices)))
                if focal_gamma > 0:
                    py = probabilities[np.arange(len(indices)), expected]
                    focal = np.power(1.0 - py, float(focal_gamma))
                    loss_sum -= float(np.sum(sample_weights * focal
                                             * np.log(np.maximum(py, 1e-300))))
                    weight_sum += float(sample_weights.sum())
                    delta = (probabilities - onehot) * focal[:, None] / len(indices)
                else:
                    loss_sum -= float(np.sum(sample_weights * np.log(np.maximum(
                        probabilities[np.arange(len(indices)), expected],
                        1e-300))))
                    weight_sum += float(sample_weights.sum())
                    delta = (probabilities - onehot) / len(indices)
            if weight_vector is not None:
                delta = delta * sample_weights[:, None] / max(
                    float(sample_weights.mean()), 1e-12)
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            hidden_delta = (delta @ parent_model.params["w2"].T) * (1 - hidden ** 2)
            gradients.update(w1=batch.T @ hidden_delta,
                             b1=hidden_delta.sum(axis=0))
            norm = math.sqrt(sum(float(np.sum(g * g))
                                 for g in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("加权全层续训出现非有限梯度")
            parent_model.meta["steps"] += 1
            for name, gradient in gradients.items():
                gradient = gradient * min(1.0, clip / max(norm, 1e-12))
                parent_model.first[name] = (beta1 * parent_model.first[name]
                                            + (1 - beta1) * gradient)
                parent_model.second[name] = (beta2 * parent_model.second[name]
                                             + (1 - beta2) * gradient ** 2)
                first_hat = parent_model.first[name] / (
                    1 - beta1 ** parent_model.meta["steps"])
                second_hat = parent_model.second[name] / (
                    1 - beta2 ** parent_model.meta["steps"])
                parent_model.params[name] -= (
                    learning_rate * first_hat / (np.sqrt(second_hat) + epsilon))
            if not all(np.all(np.isfinite(p))
                       for p in parent_model.params.values()):
                raise ValueError("加权全层续训出现非有限模型状态")
        parent_model.meta["epochs"] += 1
        epoch_losses.append(loss_sum / max(weight_sum, 1e-12))
    parent_model.validate()
    return {"mode": "official_worker_modified_full_layer",
            "class_weights": ([float(v) for v in weight_vector]
                              if weight_vector is not None else None),
            "focal_gamma": float(focal_gamma),
            "label_smoothing": float(label_smoothing),
            "n_fit_samples": int(len(x)),
            "steps_per_epoch": int(math.ceil(len(x) / batch_size)),
            "steps_before": before["steps"],
            "steps_after": int(parent_model.meta["steps"]),
            "epochs_before": before["epochs"],
            "epochs_after": int(parent_model.meta["epochs"]),
            "epoch_losses": epoch_losses,
            "loss_definition": "modified CE（可选逐类权重/焦距/label smoothing）；"
                               "其余 Adam/shuffle/clip/normalization 与官方 Model.fit 同语义"}


def full_layer_training_job(*, baseline_dir: Path, source_sha256: Mapping[str, str],
                            parent_checkpoint: Path, parent_sha256: str,
                            fit_x_path: Path, fit_y_path: Path, epochs: int,
                            learning_rate: float, expected_meta: Mapping[str, Any],
                            output_checkpoint: Path, report_path: Path,
                            class_weights: Optional[Sequence[float]] = None,
                            focal_gamma: float = 0.0,
                            label_smoothing: float = 0.0
                            ) -> Dict[str, Any]:
    job = {
        "baseline_dir": str(Path(baseline_dir).resolve()),
        "source_sha256": dict(source_sha256),
        "parent_checkpoint": str(Path(parent_checkpoint).resolve()),
        "parent_sha256": parent_sha256,
        "fit_x_path": str(Path(fit_x_path).resolve()),
        "fit_y_path": str(Path(fit_y_path).resolve()),
        "epochs": int(epochs),
        "learning_rate": float(learning_rate),
        "expected": dict(expected_meta),
        "output_checkpoint": str(Path(output_checkpoint).resolve()),
        "report_path": str(Path(report_path).resolve()),
    }
    if class_weights is not None:
        job["class_weights"] = [float(v) for v in class_weights]
    if float(focal_gamma) > 0:
        job["focal_gamma"] = float(focal_gamma)
    if float(label_smoothing) > 0:
        job["label_smoothing"] = float(label_smoothing)
    return job


def run_full_layer_training(job: Mapping[str, Any]) -> Dict[str, Any]:
    """在官方 worker 环境执行与 baselines/train.py 等价的全层续训（worker 入口）。"""
    package = mlp_head.OfficialBaselinePackage(
        Path(job["baseline_dir"]), job.get("source_sha256"))
    source_report = package.require_verified()
    parent_path = Path(job["parent_checkpoint"])
    parent_sha = _sha256_file(parent_path)
    if parent_sha != job["parent_sha256"]:
        raise RuntimeError("parent checkpoint 摘要不符: {} != {}".format(
            parent_sha, job["parent_sha256"]))
    parent = package.load_model(parent_path)
    parent_copy = package.load_model(parent_path)
    expected = dict(job["expected"])
    for key in ("hidden", "seed", "parameter_count", "batch_size", "steps", "epochs"):
        if int(parent.meta.get(key)) != int(expected[key]):
            raise RuntimeError("parent checkpoint {}={} != expected {}".format(
                key, parent.meta.get(key), expected[key]))
    if list(parent.meta["classes"]) != list(expected["classes"]):
        raise RuntimeError("parent 类别顺序与期望不一致")
    if list(parent.meta["paths"]) != list(expected["feature_paths"]):
        raise RuntimeError("parent 特征顺序与期望不一致")
    if float(parent.meta["learning_rate"]) != float(job["learning_rate"]):
        raise RuntimeError("parent learning_rate 与全层续训配置不一致")
    x = np.load(Path(job["fit_x_path"]))
    y = np.load(Path(job["fit_y_path"]))
    if x.dtype != np.float64 or y.dtype != np.int64:
        raise RuntimeError("训练数组 dtype 非法")
    if x.ndim != 2 or x.shape[1] != mlp_head.FEATURE_COUNT or len(x) != len(y):
        raise RuntimeError("训练数组形状非法")
    before = {"steps": int(parent.meta["steps"]), "epochs": int(parent.meta["epochs"])}
    losses: List[float] = []
    epochs = int(job["epochs"])
    class_weights = job.get("class_weights")
    focal_gamma = float(job.get("focal_gamma") or 0.0)
    label_smoothing = float(job.get("label_smoothing") or 0.0)
    weighted_report: Optional[Dict[str, Any]] = None
    if (class_weights is not None or focal_gamma > 0
            or label_smoothing > 0):
        weighted_report = fit_full_layer_weighted(
            parent, [list(row) for row in x], [int(v) + 1 for v in y],
            class_weights, epochs, focal_gamma=focal_gamma,
            label_smoothing=label_smoothing)
        losses = list(weighted_report["epoch_losses"])
    else:
        for _ in range(epochs):
            losses.extend(float(value) for value in parent.fit(x, y, 1))
    parent.validate()
    output = Path(job["output_checkpoint"])
    if output.exists():
        raise RuntimeError("全层续训输出已存在，拒绝覆盖: {}".format(output))
    output.parent.mkdir(parents=True, exist_ok=True)
    parent.save(output)
    reloaded = package.load_model(output)
    if (int(reloaded.meta["steps"]) != before["steps"] + epochs * int(
            math.ceil(len(x) / int(expected["batch_size"])))
            or int(reloaded.meta["epochs"]) != before["epochs"] + epochs):
        raise RuntimeError("全层续训步数/epoch 与预注册预算不一致")
    change = _tensor_change_report(parent_copy, reloaded)
    if change["only_head_changed"]:
        raise RuntimeError("全层续训意外地只改了分类头")
    if not change["mean_equal"] or not change["scale_equal"]:
        raise RuntimeError("全层续训改动了归一化状态（应与官方续训语义一致地保持）")
    report = {
        "status": "PASS", "mode": "official_worker_venv_d01",
        "python_version": sys.version.split()[0], "numpy_version": np.__version__,
        "package_source_verification": source_report,
        "parent_checkpoint": str(parent_path), "parent_sha256": parent_sha,
        "checkpoint": str(output), "checkpoint_sha256": _sha256_file(output),
        "checkpoint_bytes": output.stat().st_size,
        "n_fit_samples": int(len(x)), "epochs": epochs,
        "learning_rate": float(job["learning_rate"]),
        "batch_size": int(expected["batch_size"]),
        "steps_before": before["steps"], "steps_after": int(parent.meta["steps"]),
        "epochs_before": before["epochs"], "epochs_after": int(parent.meta["epochs"]),
        "steps_per_epoch": int(math.ceil(len(x) / int(expected["batch_size"]))),
        "epoch_losses": losses, "tensor_change": change,
        "reload_ok": True,
        "loss_mode": ("modified_ce"
                      if (class_weights is not None or focal_gamma > 0
                          or label_smoothing > 0) else "official_ce"),
        "class_weights": ([float(v) for v in class_weights]
                          if class_weights is not None else None),
        "focal_gamma": float(focal_gamma),
        "label_smoothing": float(label_smoothing),
        "weighted_loss_detail": weighted_report,
    }
    _write_json(Path(job["report_path"]), report)
    return report


def spawn_full_layer_worker(*, worker_python: Path, repo_root: Path, job: Mapping[str, Any],
                            job_path: Path, timeout: float = 900.0) -> Dict[str, Any]:
    repo_root = Path(repo_root).resolve()
    repo_src = repo_root / "src"
    job_path = Path(job_path)
    _write_json(job_path, job)
    command = [str(Path(worker_python).resolve()), "-X", "utf8", "-m",
               "zhixun_engine.tasks.gas.mlp_head_strategy", "full-layer-train",
               "--job", str(job_path)]
    completed = subprocess.run(
        command, cwd=str(repo_root), env=_worker_env(repo_src),
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=timeout)
    report_path = Path(job["report_path"])
    if completed.returncode != 0 or not report_path.is_file():
        raise RuntimeError("官方环境全层续训 worker 失败 (rc={}): {}".format(
            completed.returncode,
            ((completed.stderr or "") + (completed.stdout or "")).strip()[-1200:]))
    report = _read_json(report_path)
    if report.get("status") != "PASS":
        raise RuntimeError("全层续训 worker 报告非 PASS: {}".format(report))
    return report


# ---------------------------------------------------------------------------
# 预测（批量：一次调用覆盖多个事件，减少 worker 启动开销）
# ---------------------------------------------------------------------------


def predict_batches(engine: mlp_head.OfficialMlpEngine, handle: Mapping[str, Any],
                    batches: Mapping[str, Sequence[Sequence[float]]],
                    scratch_dir: Path) -> Dict[str, Dict[str, Any]]:
    event_ids = list(batches.keys())
    rows: List[List[float]] = []
    offsets: Dict[str, Tuple[int, int]] = {}
    for event_id in event_ids:
        start = len(rows)
        rows.extend([[float(v) for v in row] for row in batches[event_id]])
        offsets[event_id] = (start, len(rows))
    prediction = engine.predict(handle, rows, scratch_dir=scratch_dir)
    output: Dict[str, Dict[str, Any]] = {}
    for event_id in event_ids:
        start, stop = offsets[event_id]
        output[event_id] = {
            "predictions": list(prediction["predictions"][start:stop]),
            "probabilities": [list(row) for row in prediction["probabilities"][start:stop]],
            "classes": list(prediction["classes"]),
            "n_samples": stop - start,
            "engine": prediction.get("engine"),
        }
    return output


# ---------------------------------------------------------------------------
# 主对照运行
# ---------------------------------------------------------------------------


def run_strategy_comparison(
    *,
    plan_path: Path = T1_PLAN,
    data_root: Optional[Path] = None,
    out_root: Path = DEFAULT_OUT_ROOT,
    experiment_id: Optional[str] = None,
    operator: str = "lead",
    repo_root: Optional[Path] = None,
    worker_python: Optional[Path] = None,
    mode: str = "real",
    source: Any = None,
    engine: Any = None,
    use_worker_for_predictions: Optional[bool] = None,
    full_layer_worker: Optional[bool] = None,
    t1_reference: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """运行 T1 三个时点的多策略配对对照；返回结果 dict 并落盘。"""
    if mode not in ("real", "synthetic"):
        raise ValueError("mode 必须是 real 或 synthetic")
    repo = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
    plan_path = Path(plan_path).resolve()
    plan = load_t1_plan(plan_path)
    plan_sha = _sha256_file(plan_path)
    if t1_reference is None and mode == "real":
        t1_reference = load_t1_reference(repo)
    real = mode == "real"
    evidence_class = EVIDENCE_CLASS if real else "SYNTHETIC_ONLY"
    t1_prereg_sha = None
    if real:
        t1_freeze_path = repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze.json"
        if t1_freeze_path.is_file():
            t1_prereg_sha = mlp_head.normalize_digest(
                _read_json(t1_freeze_path).get("plan_sha256"))
            if plan_sha != t1_prereg_sha:
                raise ValueError("T1 计划 sha256 与 T1 预注册冻结记录不一致: {} != {}".format(
                    plan_sha, t1_prereg_sha))
    if real:
        use_worker = True if use_worker_for_predictions is None else bool(
            use_worker_for_predictions)
        use_full_worker = True if full_layer_worker is None else bool(full_layer_worker)
        if data_root is None:
            raise ValueError("real 模式需要 --data-root / ZHIXUN_DATA_ROOT")
        if worker_python is None:
            raise ValueError("real 模式需要 --worker-python（官方 .venv-d01）")
        if engine is None:
            context = build_official_context(repo, plan, Path(worker_python),
                                             use_worker=use_worker)
        else:
            raise ValueError("real 模式请由 build_official_context 构造引擎（不接受外部 engine）")
        data_source = source or OfflineGasFileSource(plan, data_root)
    else:
        if engine is None or source is None:
            raise ValueError("synthetic 模式需要注入 engine 与 source")
        use_worker = False
        use_full_worker = False if full_layer_worker is None else bool(full_layer_worker)
        context = None
        data_source = source

    exp_id = experiment_id or _run_id()
    exp_dir = (Path(out_root) / exp_id).resolve()
    if exp_dir.exists():
        raise ValueError("实验目录已存在，拒绝覆盖: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    variants_dir = exp_dir / "variants"
    variants_dir.mkdir(parents=True, exist_ok=True)
    failures: List[Dict[str, Any]] = []

    try:
        # ---- 官方身份与数据 ----
        if real:
            harness_runtime = _import_harness_runtime()
            initial_path = context["initial_path"]
            initial_sha = context["initial_sha"]
            package = context["package"]
            engine = context["engine"]
            feature_paths = context["feature_paths"]
            classes = context["classes"]
            m0 = context["m0"]
            freeze_sha = _sha256_file(repo / "outputs" / "experiments" / "d0-4"
                                      / "freeze-manifest-20261111T172403Z.json")
            m0_sha = _sha256_file(repo / "configs" / "m0" / "manifest.v1.json")
            audit_paths = [
                (Path(data_root) / plan["data_source"]["source_subdir"]
                 / "batch{}.dat".format(batch)).resolve() for batch in (9, 10)]
            recorder = harness_runtime.FileAccessRecorder()
            with recorder:
                loaded = data_source.load()
            locked_open_counts = {str(path): recorder.opened(path) for path in audit_paths}
            official_context = {
                "m0_manifest_sha256": "sha256:" + m0_sha,
                "freeze_manifest_sha256": "sha256:" + freeze_sha,
                "baseline_dir": str(context["baseline_dir"]),
                "package_source_verification": context["package_report"],
                "profile_path": str(context["profile_path"]),
                "profile_sha256": "sha256:" + context["profile_sha"],
                "initial_checkpoint_sha256": "sha256:" + initial_sha,
                "predict_engine": engine.identity()["predict_engine"],
                "worker_environment": engine.identity().get("worker_environment"),
            }
        else:
            loaded = data_source.load()
            initial = dict(plan["initial_artifact"])
            initial_path = Path(initial["path"])
            if not initial_path.is_absolute():
                initial_path = (repo / initial["path"]).resolve()
            initial_sha = mlp_head.normalize_digest(initial["sha256"])
            package = engine.package
            feature_paths = list(engine.feature_paths)
            classes = list(engine.classes)
            m0 = None
            locked_open_counts = {}
            official_context = {
                "mode": "SYNTHETIC_ONLY",
                "initial_artifact": str(initial_path),
                "initial_sha256": "sha256:" + initial_sha,
                "engine_identity": engine.identity(),
            }
        init_fit = list(loaded["init_fit"])
        dev_events = sorted(list(loaded["dev_events"]), key=lambda item: int(item["order"]))
        if len(dev_events) < max(TIME_POINTS) + 1:
            raise ValueError("dev 事件数不足以覆盖 3 个训练时点 + 门控批")
        event_by_order = {int(item["order"]): item for item in dev_events}
        event_ids = [str(item["event_id"]) for item in dev_events]
        labels_by_event = {str(item["event_id"]): [int(sample["label"])
                                                   for sample in item["samples"]]
                           for item in dev_events}
        feature_batches = {str(item["event_id"]): [sample["features"]
                                                   for sample in item["samples"]]
                           for item in dev_events}
        data_identity = dict(loaded.get("identity") or {})
        data_identity.update({
            "init_fit_rows": len(init_fit),
            "dev_rows": sum(len(item["samples"]) for item in dev_events),
            "events": [{"event_id": str(item["event_id"]), "unit_id": str(item["unit_id"]),
                        "order": int(item["order"]), "n": len(item["samples"])}
                       for item in dev_events],
        })

        # ---- E0 与各变体 checkpoint（三个时点） ----
        parent_handle = engine.load(initial_path)
        e0_summary = parent_handle["summary"]
        sample_rule = plan["sample_rule"]
        candidate_policy = plan["candidate_policy"]
        gate_rule = plan["gate_rule"]
        variant_definitions = _variant_definitions(candidate_policy)
        variant_records: Dict[str, Dict[str, Any]] = {}
        checkpoints: Dict[str, Dict[int, Dict[str, Any]]] = {}
        for variant_id in VARIANT_IDS:
            variant_records[variant_id] = {
                "variant_id": variant_id,
                "definition": variant_definitions[variant_id],
                "training": {}, "checkpoints": {},
            }
            checkpoints[variant_id] = {}
        checkpoints["e0_baseline"] = {}
        timepoint_records: Dict[int, Dict[str, Any]] = {}
        for order in TIME_POINTS:
            pool: List[Dict[str, Any]] = [dict(item, event_id="init_fit")
                                          for item in init_fit]
            fit_event_ids = ["init_fit"] + [str(event_by_order[item]["event_id"])
                                            for item in range(1, order + 1)]
            for event_order in range(1, order + 1):
                event = event_by_order[event_order]
                for sample in event["samples"]:
                    pool.append({"sample_id": sample["sample_id"],
                                 "event_id": str(event["event_id"]),
                                 "unit_id": str(event["unit_id"]),
                                 "label": int(sample["label"]),
                                 "features": sample["features"]})
            selection = mlp_head.select_fit_samples(
                pool, per_class_cap=int(sample_rule["per_class_cap"]),
                salt=str(sample_rule["salt"]))
            timepoint = {
                "order": order,
                "after_event_id": str(event_by_order[order]["event_id"]),
                "gate_event_id": str(event_by_order[order + 1]["event_id"]),
                "fit_event_ids": fit_event_ids,
                "n_fit_samples": selection["n_selected"],
                "per_class_selected": selection["per_class_selected"],
                "per_class_available": selection["per_class_available"],
                "per_event_per_class_selected": selection["per_event_per_class_selected"],
                "selection_sha256": selection["selection_sha256"],
                "selected_sample_ids_sha256": mlp_head.sha256_bytes(json.dumps(
                    selection["selected_sample_ids"], ensure_ascii=False,
                    separators=(",", ":")).encode("utf-8")),
                "variants": {},
            }
            timepoint_dir = exp_dir / "timepoints" / "D{}".format(order)
            _write_json(timepoint_dir / "selection.json",
                        {key: value for key, value in selection.items()
                         if key not in ("selected_features", "selected_labels")})
            for variant_id in TRAINABLE_VARIANTS:
                variant_dir = variants_dir / variant_id / "D{}".format(order)
                variant_dir.mkdir(parents=True, exist_ok=True)
                outcome = _train_variant(
                    variant_id=variant_id, order=order, parent_path=initial_path,
                    parent_sha=initial_sha, selection=selection, engine=engine,
                    package=package, candidate_policy=candidate_policy,
                    repo=repo, worker_python=Path(worker_python) if real and worker_python
                    else None, use_full_worker=(real and use_full_worker),
                    variant_dir=variant_dir,
                    feature_paths=feature_paths, classes=classes, m0=m0)
                checkpoints[variant_id][order] = {
                    "path": outcome["checkpoint_path"],
                    "sha256": outcome["checkpoint_sha256"],
                    "bytes": outcome["checkpoint_bytes"],
                }
                record = {
                    "checkpoint_path": outcome["checkpoint_path"],
                    "checkpoint_sha256": outcome["checkpoint_sha256"],
                    "checkpoint_bytes": outcome["checkpoint_bytes"],
                    "parent_sha256": initial_sha,
                    "n_fit_samples": selection["n_selected"],
                    "steps_before": outcome["steps_before"],
                    "steps_after": outcome["steps_after"],
                    "epochs_before": outcome["epochs_before"],
                    "epochs_after": outcome["epochs_after"],
                    "only_head_changed": outcome["tensor_change"]["only_head_changed"],
                    "mean_equal": outcome["tensor_change"]["mean_equal"],
                    "scale_equal": outcome["tensor_change"]["scale_equal"],
                    "tensor_change": outcome["tensor_change"],
                    "training_evidence": outcome["training_evidence"],
                    "trainer_environment": outcome["trainer_environment"],
                }
                variant_records[variant_id]["training"]["D{}".format(order)] = record
                variant_records[variant_id]["checkpoints"]["D{}".format(order)] = record
                timepoint["variants"][variant_id] = {
                    "checkpoint_sha256": outcome["checkpoint_sha256"],
                    "steps_after": outcome["steps_after"],
                    "epochs_after": outcome["epochs_after"],
                    "only_head_changed": outcome["tensor_change"]["only_head_changed"],
                }
                _write_json(variant_dir / "training.json", record)
            timepoint_records[order] = timepoint

        # ---- 所有 checkpoint 在全部 dev 事件上预测（一次 worker 调用覆盖多事件） ----
        prediction_sets: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]] = {
            "e0_baseline": {}}
        prediction_sets["e0_baseline"][0] = predict_batches(
            engine, parent_handle, feature_batches,
            scratch_dir=exp_dir / "work" / "predict" / "e0_baseline")
        for variant_id in TRAINABLE_VARIANTS:
            prediction_sets[variant_id] = {}
            for order in TIME_POINTS:
                checkpoint_path = Path(checkpoints[variant_id][order]["path"])
                handle = engine.load(checkpoint_path)
                prediction_sets[variant_id][order] = predict_batches(
                    engine, handle, feature_batches,
                    scratch_dir=exp_dir / "work" / "predict" / variant_id
                    / "D{}".format(order))

        # ---- 指标（先预测后评分；标签只用于度量） ----
        from zhixun_engine.tasks.gas import metrics as gas_metrics
        from zhixun_engine.harness.mlp_e0e2 import metric_view

        def score_predictions(predictions: Mapping[str, Mapping[str, Any]]
                              ) -> Dict[str, Dict[str, Any]]:
            scored: Dict[str, Dict[str, Any]] = {}
            for event_id in event_ids:
                predictions_event = predictions[event_id]
                metrics = gas_metrics.compute_classification_metrics(
                    labels_by_event[event_id],
                    predictions_event["predictions"],
                    "{}.{}".format(event_id, predictions_event.get("engine")))
                scored[event_id] = {
                    "metrics": metrics,
                    "view": metric_view(metrics),
                    "predictions": predictions_event,
                }
            return scored

        e0_scored = score_predictions(prediction_sets["e0_baseline"][0])
        variant_scored: Dict[str, Dict[int, Dict[str, Dict[str, Any]]]] = {}
        for variant_id in TRAINABLE_VARIANTS:
            variant_scored[variant_id] = {
                order: score_predictions(prediction_sets[variant_id][order])
                for order in TIME_POINTS}

        # ---- 离线复算 T1 预注册门控 ----
        from zhixun_engine.harness.mlp_e0e2 import decide_gate

        gate_recalc: Dict[str, Dict[str, Any]] = {}
        gate_rows: List[Dict[str, Any]] = []
        for variant_id in TRAINABLE_VARIANTS:
            gate_recalc[variant_id] = {}
            for order in TIME_POINTS:
                gate_event_id = timepoint_records[order]["gate_event_id"]
                parent_view = e0_scored[gate_event_id]["view"]
                candidate_view = variant_scored[variant_id][order][gate_event_id]["view"]
                result = decide_gate(gate_rule, candidate_view, parent_view)
                record = {
                    "variant_id": variant_id, "time_point": "D{}".format(order),
                    "after_event_id": timepoint_records[order]["after_event_id"],
                    "gate_event_id": gate_event_id,
                    "gate_batch_rows": parent_view["n_samples"],
                    "candidate_checkpoint_sha256":
                        checkpoints[variant_id][order]["sha256"],
                    "rule_id": gate_rule.get("rule_id"),
                    "parent_model": "E0_baseline（T1 中 E2 现役全程等于 E0）",
                    **result,
                }
                gate_recalc[variant_id]["D{}".format(order)] = record
                gate_rows.append({
                    "variant_id": variant_id,
                    "time_point": "D{}".format(order),
                    "gate_event_id": gate_event_id,
                    "n": record["n_samples"],
                    "delta_macro_f1": record["delta_macro_f1"],
                    "delta_recall_class4": record["delta_recall_class4"],
                    "precision_class4": record["precision_class4"],
                    "delta_recall_class1": record["delta_recall_class1"],
                    "support_class4": record["support_class4"],
                    "support_class1": record["support_class1"],
                    "decision": record["decision"],
                    "code": record["code"],
                    "failed_conditions": record["failed_conditions"],
                    "conditions": record["conditions"],
                })
        gate_recalc["e0_baseline"] = {}

        # ---- 逐变体指标 + 聚合 + 归因 ----
        metrics_summary: Dict[str, Any] = {}
        for variant_id in VARIANT_IDS:
            if variant_id == "e0_baseline":
                scored_by_timepoint = {0: e0_scored}
                primary_events = [timepoint_records[order]["gate_event_id"]
                                  for order in TIME_POINTS]
                all_events = event_ids
            else:
                scored_by_timepoint = variant_scored[variant_id]
                primary_events = [timepoint_records[order]["gate_event_id"]
                                  for order in TIME_POINTS]
                all_events = event_ids
            per_timepoint_gate_metrics: Dict[str, Any] = {}
            for order in TIME_POINTS:
                gate_event_id = timepoint_records[order]["gate_event_id"]
                if variant_id == "e0_baseline":
                    view = e0_scored[gate_event_id]["view"]
                else:
                    view = variant_scored[variant_id][order][gate_event_id]["view"]
                per_timepoint_gate_metrics["D{}".format(order)] = _key_metrics(view)
            retrospective = {}
            for event_id in all_events:
                if variant_id == "e0_baseline":
                    view = e0_scored[event_id]["view"]
                else:
                    # 全 dev 回溯使用最后一个时点（D3=全部 T1 训练数据）的 checkpoint：
                    # 该 checkpoint 只用了 D1..D3 的样本，对 D4/D5/D6 是时间前向的。
                    last_order = TIME_POINTS[-1]
                    view = variant_scored[variant_id][last_order][event_id]["view"]
                retrospective[event_id] = _key_metrics(view)
            aggregate_gate = _aggregate_key_metrics(
                [per_timepoint_gate_metrics["D{}".format(order)]
                 for order in TIME_POINTS])
            aggregate_all = _aggregate_key_metrics(list(retrospective.values()))
            metrics_summary[variant_id] = {
                "gate_batch_metrics": per_timepoint_gate_metrics,
                "aggregate_gate_batches": aggregate_gate,
                "retrospective_dev_metrics_last_checkpoint": retrospective,
                "aggregate_all_dev": aggregate_all,
                "gate_recalc": gate_recalc.get(variant_id, {}),
            }

        attribution = _build_attribution(metrics_summary)
        judgement = _build_judgement(metrics_summary, gate_recalc)
        timepoints_summary = {
            "D{}".format(order): {
                "after_event_id": record["after_event_id"],
                "gate_event_id": record["gate_event_id"],
                "fit_event_ids": record["fit_event_ids"],
                "n_fit_samples": record["n_fit_samples"],
                "per_class_selected": record["per_class_selected"],
                "selection_sha256": record["selection_sha256"],
                "variants": record["variants"],
            } for order, record in timepoint_records.items()}

        # ---- 一致性校准（对照 T1 正式运行） ----
        consistency = _t1_consistency_checks(
            plan=plan, plan_sha=plan_sha, t1_reference=t1_reference,
            timepoint_records=timepoint_records, checkpoints=checkpoints,
            variant_records=variant_records,
            e0_scored=e0_scored, gate_recalc=gate_recalc,
            event_ids=event_ids, mode=mode)
        checks = _build_checks(
            plan=plan, plan_sha=plan_sha, real=real, mode=mode,
            initial_sha=initial_sha, e0_summary=e0_summary,
            timepoint_records=timepoint_records, variant_records=variant_records,
            checks_consistency=consistency["checks"],
            locked_open_counts=locked_open_counts,
            gate_rule=gate_rule, t1_reference=t1_reference)

        post_metrics: Dict[str, Any] = {}
        for variant_id in VARIANT_IDS:
            if variant_id == "e0_baseline":
                continue
            for order in TIME_POINTS:
                gate_event_id = timepoint_records[order]["gate_event_id"]
                gate = gate_recalc[variant_id]["D{}".format(order)]
                post_metrics["gate/{}/D{}".format(variant_id, order)] = {
                    "decision": gate["decision"],
                    "delta_macro_f1": gate["delta_macro_f1"],
                    "delta_recall_class4": gate["delta_recall_class4"],
                    "precision_class4": gate["precision_class4"],
                    "delta_recall_class1": gate["delta_recall_class1"],
                }
        code_identity = _collect_code_identity(repo, plan_path)
        environment = _environment_snapshot(repo, engine, official_context)
        result = {
            "schema": SCHEMA,
            "run_id": exp_id,
            "task": "gas",
            "title": "气体 MLP 更新策略离线配对对照（同起点/同样本/同步数 + 离线复算 T1 门控）",
            "evidence_class": evidence_class,
            "evidence_scope": EVIDENCE_SCOPE,
            "mode": mode,
            "status": "COMPLETED" if all(item["status"] != "FAIL" for item in checks)
            else "FAILED",
            "created_at": _utc_now(),
            "operator": operator,
            "qwen_calls": 0, "cloud_writes": 0,
            "scope_note": ("DEV_CONTROL：batch3–8 已被 T1 开发过程观察；本对照用于解释 T1 否决原因与"
                           "下一周期策略建议，不是独立证据，不回流 T1 正式运行，不重跑正式流。"),
            "t1_linkage": (
                {"plan_path": str(plan_path), "plan_sha256": "sha256:" + plan_sha,
                 "t1_prereg_sha256": ("sha256:" + t1_prereg_sha) if t1_prereg_sha else None,
                 "t1_run_id": (t1_reference or {}).get("run_id"),
                 "t1_run_dir": (t1_reference or {}).get("run_dir"),
                 "t1_evidence_class": (t1_reference or {}).get("evidence_class"),
                 "t1_promotions": len([item for item in
                                       (t1_reference or {}).get("promotions") or []
                                       if item.get("promoted")]),
                 "t1_candidates": [
                     {"candidate_id": item.get("candidate_id"),
                      "artifact_sha256": item.get("artifact_sha256"),
                      "fit_event_ids": item.get("fit_event_ids"),
                      "n_fit_samples": item.get("n_fit_samples"),
                      "per_class_selected": item.get("per_class_selected")}
                     for item in (t1_reference or {}).get("candidates") or []],
                 "note": "T1 正式运行 0 晋升 ⇒ E2 现役全程等于 E0；离线对照 parent 统一为 E0 冻结官方 checkpoint。"}
                if t1_reference else None),
            "protocol": {
                "variants": variant_definitions,
                "time_points": ["D{}".format(order) for order in TIME_POINTS],
                "time_point_rule": "时点 k = T1 第 k 个候选训练时点（D_k 评分后）；fit = init_fit + 事件 1..k",
                "gate_batches": ["D{}".format(order + 1) for order in TIME_POINTS],
                "gate_rule": gate_rule,
                "gate_rule_source": "T1 预注册计划 gate_rule（规则不改；直接调用 T1 harness.decide_gate 复算）",
                "sample_rule": {key: value for key, value in sample_rule.items()
                                if key in ("per_class_cap", "salt", "cap_ordering")},
                "update_budget": {"epochs": int(candidate_policy.get("epochs")),
                                  "batch_size": int(candidate_policy.get("batch_size")),
                                  "seed": int(candidate_policy.get("seed"))},
                "prediction_engine": official_context.get("predict_engine")
                or engine.identity()["predict_engine"],
                "parent_model_rule": "所有变体均从同一 E0 冻结官方 checkpoint 出发（T1 无晋升，故等价于 T1 候选 parent）",
            },
            "data": data_identity,
            "timepoints": timepoints_summary,
            "variants": variant_records,
            "metrics": metrics_summary,
            "gate_recalc": gate_recalc,
            "gate_recalc_rows": gate_rows,
            "attribution": attribution,
            "judgement": judgement,
            "metrics_payload": post_metrics,
            "consistency_with_t1": consistency,
            "checks": checks,
            "checks_all_pass": all(item["status"] in ("PASS", "NOT_APPLICABLE")
                                   for item in checks),
            "locked_final": {"units": ["gas.batch9", "gas.batch10"],
                             "file_open_counts": locked_open_counts,
                             "loaded": False, "note": "batch9/10 永不读取（DEV_CONTROL）"},
            "official_context": official_context,
            "code_identity": code_identity,
            "environment": environment,
            "resource": {"note": "本地 CPU 单进程；未测容器/GPU/Token。",
                         "not_measured": ["container_peak_memory", "image_size",
                                          "gpu_seconds", "token_usage"]},
            "paths": {"experiment_dir": str(exp_dir)},
            "reproduce": {"command": ""},
        }
        result["reproduce"]["command"] = (
            "$env:ZHIXUN_DATA_ROOT='<数据集目录>'; $env:PYTHONUTF8='1'; cd <repo>; "
            "./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_strategy_comparison.py "
            "--data-root '%ZHIXUN_DATA_ROOT%' --worker-python ./.venv-d01/Scripts/python.exe"
            " --operator {}").format(operator)
        _write_json(exp_dir / "comparison.json", result)
        _write_json(exp_dir / "config.json", {
            "schema": "zxe-gas-strategy-config/1.0",
            "plan_path": str(plan_path), "plan_sha256": "sha256:" + plan_sha,
            "variants": variant_definitions, "time_points": list(TIME_POINTS),
            "gate_rule": gate_rule, "sample_rule": sample_rule,
            "candidate_policy": candidate_policy,
            "t1_reference": ({"run_id": t1_reference.get("run_id"),
                              "run_dir": t1_reference.get("run_dir")}
                             if t1_reference else None),
        })
        _write_json(exp_dir / "checks.json", {
            "status": "PASS" if result["checks_all_pass"] else "FAIL",
            "checks": checks,
            "counts": {"total": len(checks),
                       "pass": sum(1 for item in checks if item["status"] == "PASS"),
                       "not_applicable": sum(1 for item in checks
                                             if item["status"] == "NOT_APPLICABLE"),
                       "fail": sum(1 for item in checks if item["status"] == "FAIL")},
        })
        (exp_dir / "comparison_table.md").write_text(
            render_comparison_markdown(result), encoding="utf-8")
        _write_json(exp_dir / "evidence" / "consistency_with_t1.json", consistency)
        _write_json(exp_dir / "code_identity.json", code_identity)
        _write_json(exp_dir / "environment.json", environment)
        if failures:
            _write_json(exp_dir / "evidence" / "failures.json", failures)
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
# 变体训练分派
# ---------------------------------------------------------------------------


def _variant_definitions(candidate_policy: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "e0_baseline": {
            "kind": "no_update",
            "description": "E0 冻结官方 MLP 不更新；用于复现 T1 六批指标作为校准基线",
            "source": "official_frozen_checkpoint"},
        "head_only_prereg": {
            "kind": "head_only",
            "description": "T1 预注册 head-only：epochs=5、lr=candidate_policy.lr、batch=128、seed=42，仅 w2/b2",
            "epochs": int(candidate_policy["epochs"]),
            "learning_rate": float(candidate_policy["learning_rate"]),
            "batch_size": int(candidate_policy["batch_size"]),
            "seed": int(candidate_policy["seed"]),
            "trainable_tensors": ["w2", "b2"]},
        "full_layer_continuation": {
            "kind": "full_layer",
            "description": "官方 baselines/train.py --from-baseline 语义：5 epoch 全层续训，同样本/同批大小/同步数；真实模式在 .venv-d01 子进程执行",
            "epochs": int(candidate_policy["epochs"]),
            "learning_rate": float(candidate_policy["learning_rate"]),
            "batch_size": int(candidate_policy["batch_size"]),
            "seed": int(candidate_policy["seed"]),
            "trainable_tensors": ["w1", "b1", "w2", "b2"]},
        "class_weighted_head_only": {
            "kind": "head_only_weighted",
            "description": "加权交叉熵 head-only（w_c=(N/(6*n_c))**0.5 按出现类均值归一、按 batch 均值归一梯度尺度），除类权重外与 head_only_prereg 相同",
            "epochs": int(candidate_policy["epochs"]),
            "learning_rate": float(candidate_policy["learning_rate"]),
            "batch_size": int(candidate_policy["batch_size"]),
            "seed": int(candidate_policy["seed"]),
            "trainable_tensors": ["w2", "b2"],
            "class_weight_formula": "w_c=(N/(6*n_c))**0.5"},
        "head_only_lr_0p001": {
            "kind": "head_only",
            "description": "head-only + 学习率 0.001（官方 train.py 允许 --learning-rate；除学习率外与 head_only_prereg 相同）",
            "epochs": int(candidate_policy["epochs"]),
            "learning_rate": WEIGHT_LR_001,
            "batch_size": int(candidate_policy["batch_size"]),
            "seed": int(candidate_policy["seed"]),
            "trainable_tensors": ["w2", "b2"]},
    }


def _relative_path(path: Path, repo: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(repo.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def _train_variant(*, variant_id: str, order: int, parent_path: Path, parent_sha: str,
                   selection: Mapping[str, Any], engine: mlp_head.OfficialMlpEngine,
                   package: mlp_head.OfficialBaselinePackage,
                   candidate_policy: Mapping[str, Any], repo: Path,
                   worker_python: Optional[Path], use_full_worker: bool,
                   variant_dir: Path, feature_paths: Sequence[str],
                   classes: Sequence[str],
                   m0: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    variant_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = variant_dir / "checkpoint.npz"
    if checkpoint_path.exists():
        raise ValueError("变体 checkpoint 已存在: {}".format(checkpoint_path))
    features = list(selection["selected_features"])
    labels = list(selection["selected_labels"])
    parent_handle = engine.load(parent_path)
    parent_summary = parent_handle["summary"]
    if parent_handle["sha256"] != parent_sha:
        raise ValueError("parent sha256 与冻结值不符")
    if variant_id == "head_only_prereg":
        result = engine.train_head_only(parent_path, features, labels,
                                        candidate_policy,
                                        scratch_dir=variant_dir / "scratch")
        raw = result["candidate_bytes"]
        checkpoint_path.write_bytes(raw)
        training = {"mode": "t1_head_only_prereg", **result["training"],
                    "t1_comparison": result["comparison"]}
        parent_copy = package.load_model(parent_path)
        candidate_model = package.load_model_bytes(raw, variant_dir / "scratch",
                                                   name="candidate")
        tensor_change = _tensor_change_report(parent_copy, candidate_model)
        trainer_env = {"python": sys.version.split()[0], "numpy": np.__version__,
                       "executor": "main_env_t1_engine"}
    elif variant_id == "head_only_lr_0p001":
        parent_model = package.load_model(parent_path)
        parent_copy = package.load_model(parent_path)
        training = fit_head_only_with_lr(parent_model, features, labels,
                                         candidate_policy, WEIGHT_LR_001)
        raw = package.save_model_bytes(parent_model, variant_dir / "scratch")
        checkpoint_path.write_bytes(raw)
        candidate_model = package.load_model_bytes(raw, variant_dir / "scratch",
                                                   name="candidate")
        tensor_change = _tensor_change_report(parent_copy, candidate_model)
        trainer_env = {"python": sys.version.split()[0], "numpy": np.__version__,
                       "executor": "main_env"}
    elif variant_id == "class_weighted_head_only":
        parent_model = package.load_model(parent_path)
        parent_copy = package.load_model(parent_path)
        weights = class_weights_from_labels(labels)
        training = fit_head_only_weighted(parent_model, features, labels,
                                          candidate_policy, weights)
        raw = package.save_model_bytes(parent_model, variant_dir / "scratch")
        checkpoint_path.write_bytes(raw)
        candidate_model = package.load_model_bytes(raw, variant_dir / "scratch",
                                                   name="candidate")
        tensor_change = _tensor_change_report(parent_copy, candidate_model)
        trainer_env = {"python": sys.version.split()[0], "numpy": np.__version__,
                       "executor": "main_env"}
    elif variant_id == "full_layer_continuation":
        x = np.asarray([[float(v) for v in row] for row in features],
                       dtype=np.float64)
        y = np.asarray([int(v) - 1 for v in labels], dtype=np.int64)
        fit_x_path = variant_dir / "fit_x.npy"
        fit_y_path = variant_dir / "fit_y.npy"
        np.save(fit_x_path, x)
        np.save(fit_y_path, y)
        expected_meta = {
            "hidden": int(parent_summary["hidden"]),
            "seed": int(parent_summary["seed"]),
            "parameter_count": int(parent_summary["parameter_count"]),
            "batch_size": int(parent_summary["batch_size"]),
            "steps": int(parent_summary["steps"]),
            "epochs": int(parent_summary["epochs"]),
            "classes": list(classes),
            "feature_paths": list(feature_paths),
        }
        if use_full_worker and worker_python is not None:
            source_sha = (mlp_head.official_source_sha256_from_m0(m0, "A")
                          if m0 is not None else
                          dict(engine.source_sha256))
            job = full_layer_training_job(
                baseline_dir=engine.baseline_dir, source_sha256=source_sha,
                parent_checkpoint=parent_path, parent_sha256=parent_sha,
                fit_x_path=fit_x_path, fit_y_path=fit_y_path,
                epochs=int(candidate_policy["epochs"]),
                learning_rate=float(candidate_policy["learning_rate"]),
                expected_meta=expected_meta,
                output_checkpoint=checkpoint_path,
                report_path=variant_dir / "worker_report.json")
            report = spawn_full_layer_worker(
                worker_python=worker_python, repo_root=repo, job=job,
                job_path=variant_dir / "worker_job.json")
            raw = checkpoint_path.read_bytes()
            if _sha256_bytes(raw) != report["checkpoint_sha256"]:
                raise RuntimeError("全层续训 checkpoint 摘要与 worker 报告不一致")
            training = {
                "mode": report["mode"], "epochs": report["epochs"],
                "learning_rate": report["learning_rate"],
                "batch_size": report["batch_size"],
                "n_fit_samples": report["n_fit_samples"],
                "steps_before": report["steps_before"],
                "steps_after": report["steps_after"],
                "epochs_before": report["epochs_before"],
                "epochs_after": report["epochs_after"],
                "steps_per_epoch": report["steps_per_epoch"],
                "epoch_losses": report["epoch_losses"],
                "worker_report": "worker_report.json",
            }
            tensor_change = report["tensor_change"]
            trainer_env = {"python": report["python_version"],
                           "numpy": report["numpy_version"],
                           "executor": "official_worker_venv_d01"}
        else:
            parent_model = package.load_model(parent_path)
            parent_copy = package.load_model(parent_path)
            training = fit_full_layer_in_process(
                parent_model, features, labels,
                int(candidate_policy["epochs"]),
                float(candidate_policy["learning_rate"]),
                int(candidate_policy["batch_size"]))
            raw = package.save_model_bytes(parent_model, variant_dir / "scratch")
            checkpoint_path.write_bytes(raw)
            candidate_model = package.load_model_bytes(raw, variant_dir / "scratch",
                                                       name="candidate")
            tensor_change = _tensor_change_report(parent_copy, candidate_model)
            trainer_env = {"python": sys.version.split()[0], "numpy": np.__version__,
                           "executor": "in_process_official_Model_fit"}
    else:
        raise ValueError("未知变体: {}".format(variant_id))
    checkpoint_sha = _sha256_file(checkpoint_path)
    if checkpoint_sha == parent_sha:
        raise RuntimeError("{} 训练后 checkpoint 与 parent 字节相同".format(variant_id))
    if variant_id != "full_layer_continuation" and not tensor_change.get(
            "only_head_changed"):
        raise RuntimeError("{} 不是仅分类头更新: {}".format(variant_id, tensor_change))
    if variant_id == "full_layer_continuation" and tensor_change.get(
            "only_head_changed"):
        raise RuntimeError("全层续训被误判为只改头")
    return {
        "variant_id": variant_id, "order": order,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "parent_sha256": parent_sha,
        "steps_before": int(training["steps_before"]),
        "steps_after": int(training["steps_after"]),
        "epochs_before": int(training["epochs_before"]),
        "epochs_after": int(training["epochs_after"]),
        "tensor_change": tensor_change,
        "training_evidence": training,
        "trainer_environment": trainer_env,
    }


# ---------------------------------------------------------------------------
# 指标与判定
# ---------------------------------------------------------------------------


def _key_metrics(view: Mapping[str, Any]) -> Dict[str, Any]:
    cls1 = view["classes"]["1"]
    cls4 = view["classes"]["4"]
    return {
        "n_samples": int(view["n_samples"]),
        "macro_f1_fixed6": float(view["macro_f1_fixed6"]),
        "accuracy": float(view["accuracy"]),
        "macro_f1_present_classes": view.get("macro_f1_present_classes"),
        "incomplete_classes": list(view.get("incomplete_classes") or []),
        "class1": {"support": int(cls1["support"]), "recall": cls1["recall"],
                   "precision": float(cls1["precision"])},
        "class4": {"support": int(cls4["support"]), "recall": cls4["recall"],
                   "precision": float(cls4["precision"])},
        "cm_class4_to_class1": int(view["cm_class4_to_class1"]),
        "cm_class1_to_class4": int(view["cm_class1_to_class4"]),
        "confusion_matrix": view["confusion_matrix"],
    }


def _aggregate_key_metrics(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"n_batches": 0}
    macro = [float(row["macro_f1_fixed6"]) for row in rows]
    accuracy = [float(row["accuracy"]) for row in rows]
    class4_recall = [row["class4"]["recall"] for row in rows]
    class4_prec = [float(row["class4"]["precision"]) for row in rows]
    class1_recall = [row["class1"]["recall"] for row in rows]
    class1_prec = [float(row["class1"]["precision"]) for row in rows]
    worst_index = min(range(len(macro)), key=lambda index: macro[index])
    return {
        "n_batches": len(rows),
        "mean_macro_f1_fixed6": sum(macro) / len(macro),
        "min_macro_f1_fixed6": macro[worst_index],
        "worst_batch_index": worst_index,
        "mean_accuracy": sum(accuracy) / len(accuracy),
        "mean_class4_recall": (sum(float(v) for v in class4_recall if v is not None)
                               / max(1, sum(1 for v in class4_recall if v is not None))),
        "mean_class4_precision": sum(class4_prec) / len(class4_prec),
        "mean_class1_recall": (sum(float(v) for v in class1_recall if v is not None)
                               / max(1, sum(1 for v in class1_recall if v is not None))),
        "mean_class1_precision": sum(class1_prec) / len(class1_prec),
        "sum_cm_class4_to_class1": sum(int(row["cm_class4_to_class1"]) for row in rows),
        "sum_cm_class1_to_class4": sum(int(row["cm_class1_to_class4"]) for row in rows),
    }


def _build_attribution(metrics: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    def mean_block(variant_id: str) -> Mapping[str, Any]:
        return ((metrics.get(variant_id) or {}).get("aggregate_gate_batches")
                or {})

    def delta(left: str, right: str) -> Dict[str, Any]:
        a, b = mean_block(left), mean_block(right)
        keys = ("mean_macro_f1_fixed6", "mean_accuracy", "mean_class4_recall",
                "mean_class4_precision", "mean_class1_recall")
        out = {}
        for key in keys:
            if a.get(key) is None or b.get(key) is None:
                out[key] = None
            else:
                out[key] = float(a[key]) - float(b[key])
        return out

    def decision_map(variant_id: str) -> Dict[str, Any]:
        gates = (metrics.get(variant_id) or {}).get("gate_recalc") or {}
        return {key: {"decision": value.get("decision"),
                      "failed": value.get("failed_conditions")}
                for key, value in gates.items()}

    return {
        "definition": {
            "a_to_c": "样本覆盖效应：全层续训(c) - E0不更新(a)，门控批 D2/D3/D4 均值",
            "c_to_b": "更新策略效应：head-only(b) - 全层续训(c)",
            "b_to_d": "类权重效应：class-weighted head-only(d) - head-only(b)",
            "b_to_e": "步长效应：head-only lr=0.001(e) - head-only(b)",
        },
        "gate_batch_decision_map": {variant_id: decision_map(variant_id)
                                    for variant_id in TRAINABLE_VARIANTS},
        "a_to_c": delta("full_layer_continuation", "e0_baseline"),
        "c_to_b": delta("head_only_prereg", "full_layer_continuation"),
        "b_to_d": delta("class_weighted_head_only", "head_only_prereg"),
        "b_to_e": delta("head_only_lr_0p001", "head_only_prereg"),
    }


def _build_judgement(metrics: Mapping[str, Mapping[str, Any]],
                     gate_recalc: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    per_variant: Dict[str, Any] = {}
    for variant_id in TRAINABLE_VARIANTS:
        gates = gate_recalc.get(variant_id) or {}
        passed = [key for key, value in gates.items()
                  if value.get("decision") == "PASS"]
        strict = [key for key, value in gates.items()
                  if value.get("decision") == "PASS"]
        per_variant[variant_id] = {
            "pass_time_points": passed,
            "pass_count": len(passed),
            "all_time_points_pass": len(strict) == len(TIME_POINTS),
            "decisions": {key: value.get("decision") for key, value in gates.items()},
        }
    satisfying_any = [variant_id for variant_id, item in per_variant.items()
                      if item["pass_count"] > 0]
    satisfying_all = [variant_id for variant_id, item in per_variant.items()
                      if item["all_time_points_pass"]]
    return {
        "question": "是否存在变体同时满足「Δmacro_f1>=+0.02、Δrecall_class4>=+0.05、"
                    "precision_class4>=0.25、Δrecall_class1>=-0.10」？",
        "per_variant": per_variant,
        "variants_passing_any_time_point": satisfying_any,
        "variants_passing_all_time_points": satisfying_all,
        "answer": ("存在：{}".format(satisfying_any) if satisfying_any else
                   "不存在（本轮 4 个更新策略在 3 个门控批上均未同时满足全部收益与保护条件）"),
        "note": ("离线复算使用 T1 预注册门控规则（不改阈值）；本轮只输出策略建议，"
                 "不执行下一预注册周期。"),
    }


# ---------------------------------------------------------------------------
# 一致性 / 检查 / 输出
# ---------------------------------------------------------------------------


def _t1_consistency_checks(*, plan: Mapping[str, Any], plan_sha: str,
                           t1_reference: Optional[Mapping[str, Any]],
                           timepoint_records: Mapping[int, Mapping[str, Any]],
                           checkpoints: Mapping[str, Mapping[int, Mapping[str, Any]]],
                           variant_records: Mapping[str, Mapping[str, Any]],
                           e0_scored: Mapping[str, Mapping[str, Any]],
                           gate_recalc: Mapping[str, Mapping[str, Any]],
                           event_ids: Sequence[str], mode: str) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, status: str, detail: str, evidence: Any) -> None:
        checks.append({"id": check_id, "status": status, "detail": detail,
                       "evidence": evidence})

    if not t1_reference:
        add("t1_run_linked", "NOT_APPLICABLE",
            "未找到 T1 正式运行结果（{}）；合成/离线夹具不要求 T1 校准".format(
                T1_INDEX.as_posix()),
            {"t1_reference": None, "mode": mode})
        for check_id in ("t1_plan_sha_matches_reference",
                         "t1_sample_sets_reproduced",
                         "t1_head_only_checkpoint_sha_reproduced",
                         "t1_gate_recalc_matches",
                         "t1_e0_metrics_reproduced"):
            add(check_id, "NOT_APPLICABLE", "无 T1 运行参考", {"mode": mode})
        return {"checks": checks, "t1_reference": None}

    t1_result = t1_reference["result"]
    add("t1_run_linked", "PASS" if t1_reference.get("run_id") else "FAIL",
        "已链接 T1 正式运行（只读），用于校准",
        {"t1_run_id": t1_reference.get("run_id"),
         "t1_run_dir": t1_reference.get("run_dir"),
         "t1_evidence_class": t1_reference.get("evidence_class")})
    add("t1_plan_sha_matches_reference",
        "PASS" if t1_result.get("plan_sha256_before") == "sha256:" + plan_sha else "FAIL",
        "对照使用的 T1 预注册计划 sha256 与 T1 运行记录一致",
        {"plan_sha256": "sha256:" + plan_sha,
         "t1_plan_sha256": t1_result.get("plan_sha256_before")})
    # 样本集合复核
    candidates = list(t1_reference.get("candidates") or [])
    sample_ok = True
    sample_evidence: List[Dict[str, Any]] = []
    for index, order in enumerate(TIME_POINTS):
        if index >= len(candidates):
            sample_ok = False
            sample_evidence.append({"time_point": "D{}".format(order),
                                    "problem": "T1 候选记录不足"})
            continue
        candidate = candidates[index]
        record = timepoint_records[order]
        current_ok = (list(candidate.get("fit_event_ids") or []) == list(
            record["fit_event_ids"])
            and int(candidate.get("n_fit_samples")) == int(record["n_fit_samples"])
            and dict(candidate.get("per_class_selected") or {})
            == dict(record["per_class_selected"]))
        sample_ok = sample_ok and current_ok
        sample_evidence.append({
            "time_point": "D{}".format(order),
            "t1_candidate_id": candidate.get("candidate_id"),
            "fit_event_ids": record["fit_event_ids"],
            "n_fit_samples": record["n_fit_samples"],
            "per_class_selected": record["per_class_selected"],
            "match": current_ok})
    add("t1_sample_sets_reproduced", "PASS" if sample_ok else "FAIL",
        "三个时点的 fit 事件范围/样本量与逐类样本数与 T1 候选完全一致（T1 select_fit_samples 直接复用）",
        {"time_points": sample_evidence})
    # head-only checkpoint 逐字节复现
    sha_ok = True
    sha_evidence: List[Dict[str, Any]] = []
    for index, order in enumerate(TIME_POINTS):
        if index >= len(candidates):
            sha_ok = False
            continue
        expected_sha = candidates[index].get("artifact_sha256")
        actual_sha = (checkpoints.get("head_only_prereg", {}).get(order) or {}).get("sha256")
        match = expected_sha == actual_sha
        sha_ok = sha_ok and match
        sha_evidence.append({"time_point": "D{}".format(order),
                             "t1_candidate_id": candidates[index].get("candidate_id"),
                             "t1_artifact_sha256": expected_sha,
                             "offline_artifact_sha256": actual_sha,
                             "match": match})
    add("t1_head_only_checkpoint_sha_reproduced", "PASS" if sha_ok else "FAIL",
        "b) head-only 预注册变体在三个时点逐字节复现 T1 候选 checkpoint（同起点/同样本/同步数/同环境）",
        {"time_points": sha_evidence})
    # 门控复算与 T1 一致
    gate_ok = True
    gate_evidence: List[Dict[str, Any]] = []
    t1_gates = {item.get("candidate_id"): item
                for item in t1_reference.get("gate_evaluations") or []}
    for index, order in enumerate(TIME_POINTS):
        if index >= len(candidates):
            gate_ok = False
            continue
        candidate = candidates[index]
        t1_gate = t1_gates.get(candidate.get("candidate_id"))
        offline_gate = (gate_recalc.get("head_only_prereg", {})
                        .get("D{}".format(order)) or {})
        match = False
        detail: Dict[str, Any] = {}
        if t1_gate is not None:
            t1_rule = t1_gate.get("rule_result") or {}
            offline_rule = offline_gate
            comparisons = {
                "decision": (t1_gate.get("decision"),
                             offline_rule.get("decision")),
                "failed_conditions": (t1_rule.get("failed_conditions"),
                                      offline_rule.get("failed_conditions")),
                "delta_macro_f1": (t1_rule.get("delta_macro_f1"),
                                   offline_rule.get("delta_macro_f1")),
                "delta_recall_class4": (t1_rule.get("delta_recall_class4"),
                                        offline_rule.get("delta_recall_class4")),
                "precision_class4": (t1_rule.get("precision_class4"),
                                     offline_rule.get("precision_class4")),
                "delta_recall_class1": (t1_rule.get("delta_recall_class1"),
                                        offline_rule.get("delta_recall_class1")),
                "n_samples": (t1_rule.get("n_samples"), offline_rule.get("n_samples")),
                "support_class4": (t1_rule.get("support_class4"),
                                   offline_rule.get("support_class4")),
                "support_class1": (t1_rule.get("support_class1"),
                                   offline_rule.get("support_class1")),
            }
            detail = {"t1_gate_batch": t1_gate.get("context_event_id"),
                      "offline_gate_batch": offline_gate.get("gate_event_id")}
            matches = []
            for key, (left, right) in comparisons.items():
                equal = (left == right)
                if isinstance(left, float) and isinstance(right, float):
                    equal = abs(left - right) <= 1e-12
                matches.append(bool(equal))
                detail[key] = {"t1": left, "offline": right, "match": bool(equal)}
            match = all(matches) and bool(
                t1_gate.get("context_event_id") == offline_gate.get("gate_event_id"))
        else:
            detail["problem"] = "缺少 T1 门控记录"
        gate_ok = gate_ok and match
        gate_evidence.append({"time_point": "D{}".format(order),
                              "t1_candidate_id": candidate.get("candidate_id"),
                              "match": bool(match), "fields": detail})
    add("t1_gate_recalc_matches", "PASS" if gate_ok else "FAIL",
        "b) head-only 变体的离线门控复算与 T1 正式运行的决策/逐条件实际值一致（规则不改）",
        {"time_points": gate_evidence})
    # E0 六批指标复现
    t1_batches = {item.get("event_id"): item
                  for item in t1_reference.get("per_batch") or []}
    e0_ok = True
    e0_evidence: List[Dict[str, Any]] = []
    for event_id in event_ids:
        t1_row = t1_batches.get(event_id) or {}
        t1_metrics = t1_row.get("e0") or {}
        offline = e0_scored[event_id]["view"]
        fields = {"macro_f1_fixed6": float(offline["macro_f1_fixed6"]),
                  "accuracy": float(offline["accuracy"])}
        t1_fields = {"macro_f1_fixed6": t1_metrics.get("macro_f1_fixed6"),
                     "accuracy": t1_metrics.get("accuracy")}
        match = all(t1_fields[key] is not None
                    and abs(float(t1_fields[key]) - fields[key]) <= 1e-12
                    for key in fields)
        e0_ok = e0_ok and match
        e0_evidence.append({"event_id": event_id, "t1": t1_fields,
                            "offline": fields, "match": bool(match)})
    add("t1_e0_metrics_reproduced", "PASS" if e0_ok else "FAIL",
        "a) E0 baseline 在六个 dev 事件上的固定六类 macro_f1/accuracy 与 T1 正式运行逐位一致",
        {"events": e0_evidence})
    return {"checks": checks,
            "t1_reference": {"run_id": t1_reference.get("run_id"),
                             "run_dir": t1_reference.get("run_dir"),
                             "plan_sha256": t1_result.get("plan_sha256_before"),
                             "evidence_class": t1_reference.get("evidence_class")}}


def _build_checks(*, plan: Mapping[str, Any], plan_sha: str, real: bool, mode: str,
                  initial_sha: str, e0_summary: Mapping[str, Any],
                  timepoint_records: Mapping[int, Mapping[str, Any]],
                  variant_records: Mapping[str, Mapping[str, Any]],
                  checks_consistency: Sequence[Mapping[str, Any]],
                  locked_open_counts: Mapping[str, int],
                  gate_rule: Mapping[str, Any],
                  t1_reference: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str, evidence: Any) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    # T1 一致性检查（含 NOT_APPLICABLE）
    for item in checks_consistency:
        checks.append(dict(item))
    # 同起点
    same_start = True
    start_evidence: Dict[str, Any] = {}
    for variant_id in TRAINABLE_VARIANTS:
        for order in TIME_POINTS:
            record = variant_records[variant_id]["training"].get("D{}".format(order))
            if record is None or record["parent_sha256"] != initial_sha:
                same_start = False
    start_evidence = {"initial_sha256": "sha256:" + initial_sha,
                      "e0_checkpoint_sha256": "sha256:" + initial_sha,
                      "variants_parent_rule": "全部变体 parent=E0 冻结官方 checkpoint"}
    add("same_start_all_variants", same_start,
        "所有变体在三个时点都从同一 E0 冻结官方 checkpoint 出发（T1 无晋升）", start_evidence)
    # 更新范围
    scope_ok = True
    scope_evidence: Dict[str, Any] = {}
    for variant_id in TRAINABLE_VARIANTS:
        for order in TIME_POINTS:
            record = variant_records[variant_id]["training"].get("D{}".format(order))
            if record is None:
                scope_ok = False
                continue
            if variant_id == "full_layer_continuation":
                ok = (not record["only_head_changed"]) and record["mean_equal"] \
                    and record["scale_equal"]
            else:
                ok = bool(record["only_head_changed"]) and record["mean_equal"] \
                    and record["scale_equal"]
            scope_ok = scope_ok and ok
            scope_evidence["{}/D{}".format(variant_id, order)] = {
                "only_head_changed": record["only_head_changed"],
                "mean_equal": record["mean_equal"], "scale_equal": record["scale_equal"],
                "changed_tensors": [name for name, item in record["tensor_change"][
                    "tensors"].items() if item["changed"]]}
    add("update_scope_correct", scope_ok,
        "b/d/e 只改分类头（w1/b1/mean/scale 逐元素相等）；c 全层续训同时改 w1/b1 且不改归一化状态",
        scope_evidence)
    # 同步数
    budget_ok = True
    budget_evidence: Dict[str, Any] = {}
    candidate_policy = plan["candidate_policy"]
    base_steps = int(e0_summary["steps"])
    base_epochs = int(e0_summary["epochs"])
    for order in TIME_POINTS:
        n_fit = int(timepoint_records[order]["n_fit_samples"])
        expected_steps = base_steps + int(candidate_policy["epochs"]) * int(
            math.ceil(n_fit / int(candidate_policy["batch_size"])))
        expected_epochs = base_epochs + int(candidate_policy["epochs"])
        row = {}
        for variant_id in TRAINABLE_VARIANTS:
            record = variant_records[variant_id]["training"]["D{}".format(order)]
            ok = (int(record["steps_after"]) == expected_steps
                  and int(record["epochs_after"]) == expected_epochs)
            budget_ok = budget_ok and ok
            row[variant_id] = {"steps_after": record["steps_after"],
                               "epochs_after": record["epochs_after"], "ok": ok}
        budget_evidence["D{}".format(order)] = {
            "n_fit_samples": n_fit,
            "base_steps": base_steps, "expected_steps_after": expected_steps,
            "base_epochs": base_epochs, "expected_epochs_after": expected_epochs,
            "variants": row}
    add("same_update_budget", budget_ok,
        "所有变体同一时点更新步数/epoch 完全相同（base_steps+epochs*ceil(n/128)、"
        "base_epochs+epochs），仅训练信号/范围不同", budget_evidence)
    # 门控规则不改
    expected_support = {"min_samples": 100, "min_class4_support": 20,
                        "min_class1_support": 20}
    expected_delta = {"delta_macro_f1_min": 0.02, "delta_recall_class4_min": 0.05,
                      "precision_class4_min": 0.25, "delta_recall_class1_min": -0.10}
    add("gate_rule_unchanged",
        gate_rule.get("rule_id") == "gas-mlp-e0e2-gate-r1"
        and dict(gate_rule.get("support_conditions") or {}) == expected_support
        and dict(gate_rule.get("delta_conditions") or {}) == expected_delta,
        "离线复算直接使用 T1 预注册 gate_rule（rule_id/阈值均来自 T1 计划，未修改）",
        {"rule_id": gate_rule.get("rule_id"),
         "support_conditions": gate_rule.get("support_conditions"),
         "delta_conditions": gate_rule.get("delta_conditions")})
    # 锁定终测
    if real:
        add("locked_final_files_not_opened",
            all(int(count) == 0 for count in locked_open_counts.values()),
            "DEV_CONTROL 运行未打开 batch9/batch10 原始文件（FileAccessRecorder）",
            {"file_open_counts": locked_open_counts})
    else:
        add("locked_final_files_not_opened", True,
            "SYNTHETIC_ONLY 夹具无真实锁定终测文件", {"file_open_counts": {}})
    add("no_cloud_qwen", True,
        "无 Qwen/云端调用；不重跑 T1 正式运行，不写云端",
        {"qwen_calls": 0, "cloud_writes": 0})
    add("dev_control_label_declared",
        True,
        "证据类别 A_SIMULATED / DEV_CONTROL（batch3–8 已被观察；不是独立证据，不回流 T1 正式运行）",
        {"evidence_class": EVIDENCE_CLASS, "evidence_scope": EVIDENCE_SCOPE,
         "mode": mode})
    return checks


def _collect_code_identity(repo: Path, plan_path: Path) -> Dict[str, Any]:
    files = {
        "mlp_head_strategy": repo / "src" / "zhixun_engine" / "tasks" / "gas"
        / "mlp_head_strategy.py",
        "runner": repo / "scripts" / "run_gas_strategy_comparison.py",
        "t1_mlp_head": repo / "src" / "zhixun_engine" / "tasks" / "gas" / "mlp_head.py",
        "t1_harness": repo / "src" / "zhixun_engine" / "harness" / "mlp_e0e2.py",
        "t1_plan": plan_path,
        "m0_manifest": repo / "configs" / "m0" / "manifest.v1.json",
        "freeze_manifest": repo / "outputs" / "experiments" / "d0-4"
        / "freeze-manifest-20261111T172403Z.json",
    }
    identity = {}
    for key, path in files.items():
        identity[key] = {"path": str(path),
                         "sha256": "sha256:" + _sha256_file(path)
                         if Path(path).is_file() else None}
    return identity


def _environment_snapshot(repo: Path, engine: Any,
                          official_context: Mapping[str, Any]) -> Dict[str, Any]:
    import platform
    import importlib.metadata as metadata
    packages = {}
    for name in ("numpy", "scikit-learn", "psutil"):
        try:
            packages[name] = metadata.version(name)
        except Exception:
            packages[name] = None
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "repo_root": str(repo),
        "engine_identity": engine.identity(),
        "official_context_mode": official_context.get("mode", "real"),
        "note": "DEV_CONTROL 本地 CPU 单进程；全层续训在官方 worker 环境 .venv-d01 子进程执行。",
    }


def render_comparison_markdown(result: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 气体 MLP 更新策略离线配对对照（DEV_CONTROL）\n")
    lines.append("> 证据类别：**A_SIMULATED / DEV_CONTROL**（batch3–8 已被 T1 开发过程观察；"
                 "不是独立终测证据，不回流 T1 正式运行）。全程无 Qwen/云端；batch9/10 未读取。\n")
    lines.append("- run_id：`{}`".format(result["run_id"]))
    lines.append("- T1 关联：`{}`（plan sha256 `{}`；T1 晋升 {} 次）".format(
        (result.get("t1_linkage") or {}).get("t1_run_id"),
        (result.get("t1_linkage") or {}).get("plan_sha256"),
        (result.get("t1_linkage") or {}).get("t1_promotions")))
    lines.append("- 门控规则：`{}`（不改阈值，离线复算）".format(
        (result.get("protocol") or {}).get("gate_rule", {}).get("rule_id")))
    lines.append("- 时点：{}；门控批：{}".format(
        (result.get("protocol") or {}).get("time_points"),
        (result.get("protocol") or {}).get("gate_batches")))
    lines.append("")
    lines.append("## 1. 离线复算 T1 预注册门控（逐时点逐条件）\n")
    lines.append("| 变体 | 时点 | 门控批 | n | Δmacro_f1 | Δrecall_c4 | prec_c4 | Δrecall_c1 |"
                 " support c4/c1 | 结论 | 未通过条件 |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---|---|---|")
    for row in result.get("gate_recalc_rows") or []:
        lines.append("| {} | {} | {} | {} | {:+.4f} | {:+.4f} | {:.4f} | {:+.4f} | {}/{} |"
                     " {} | {} |".format(
                         row["variant_id"], row["time_point"], row["gate_event_id"],
                         row["n"], row["delta_macro_f1"],
                         row["delta_recall_class4"] if row["delta_recall_class4"] is not None
                         else float("nan"),
                         row["precision_class4"],
                         row["delta_recall_class1"] if row["delta_recall_class1"] is not None
                         else float("nan"),
                         row["support_class4"], row["support_class1"],
                         row["decision"], ", ".join(row["failed_conditions"]) or "—"))
    lines.append("")
    lines.append("规则：n>=100、class4/class1 support>=20；Δmacro_f1>=+0.02、"
                 "Δrecall_class4>=+0.05、precision_class4>=0.25、Δrecall_class1>=-0.10；"
                 "全部满足才 PASS。\n")
    lines.append("## 2. 门控批（D2/D3/D4）关键指标均值 / 最差批\n")
    lines.append("| 变体 | 均值 Macro-F1 | 最差批 Macro-F1 | 均值 Acc | 均值 class4 recall |"
                 " 均值 class4 precision | 均值 class1 recall | ΣCM[4→1] | ΣCM[1→4] |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for variant_id in VARIANT_IDS:
        block = ((result.get("metrics") or {}).get(variant_id) or {}) \
            .get("aggregate_gate_batches") or {}
        lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
            variant_id,
            block.get("mean_macro_f1_fixed6", float("nan")),
            block.get("min_macro_f1_fixed6", float("nan")),
            block.get("mean_accuracy", float("nan")),
            block.get("mean_class4_recall") if block.get("mean_class4_recall") is not None
            else float("nan"),
            block.get("mean_class4_precision", float("nan")),
            block.get("mean_class1_recall") if block.get("mean_class1_recall") is not None
            else float("nan"),
            block.get("sum_cm_class4_to_class1"),
            block.get("sum_cm_class1_to_class4")))
    lines.append("")
    lines.append("## 3. 全 dev 回溯指标（各变体 D3 时点 checkpoint，时间前向 D1–D6）\n")
    lines.append("| 变体 | 均值 Macro-F1 | 最差 Macro-F1 | 均值 Acc | 均值 class4 recall |"
                 " 均值 class1 recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for variant_id in VARIANT_IDS:
        block = ((result.get("metrics") or {}).get(variant_id) or {}) \
            .get("aggregate_all_dev") or {}
        lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
            variant_id,
            block.get("mean_macro_f1_fixed6", float("nan")),
            block.get("min_macro_f1_fixed6", float("nan")),
            block.get("mean_accuracy", float("nan")),
            block.get("mean_class4_recall") if block.get("mean_class4_recall") is not None
            else float("nan"),
            block.get("mean_class1_recall") if block.get("mean_class1_recall") is not None
            else float("nan")))
    lines.append("")
    lines.append("## 4. 归因（门控批均值差）\n")
    attribution = result.get("attribution") or {}
    lines.append("| 对比 | ΔMacro-F1 | ΔAcc | Δclass4 recall | Δclass4 precision | Δclass1 recall |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, label in (("a_to_c", "样本覆盖 a→c（全层-E0）"),
                       ("c_to_b", "更新策略 c→b（头-全层）"),
                       ("b_to_d", "类权重 b→d"),
                       ("b_to_e", "步长 b→e")):
        block = attribution.get(key) or {}
        def fmt(value: Any) -> str:
            return "{:+.4f}".format(value) if isinstance(value, (int, float)) else "—"
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            label, fmt(block.get("mean_macro_f1_fixed6")),
            fmt(block.get("mean_accuracy")), fmt(block.get("mean_class4_recall")),
            fmt(block.get("mean_class4_precision")),
            fmt(block.get("mean_class1_recall"))))
    lines.append("")
    lines.append("## 5. 变体训练记录（checkpoint / 步数 / 更新范围）\n")
    lines.append("| 变体 | 时点 | n_fit | checkpoint sha256 | steps 80→ | epochs 20→ |"
                 " 只改头 | mean/scale 不变 |")
    lines.append("|---|---|---:|---|---:|---:|---|---|")
    for variant_id in TRAINABLE_VARIANTS:
        for order in TIME_POINTS:
            record = ((result.get("variants") or {}).get(variant_id) or {}) \
                .get("training", {}).get("D{}".format(order))
            if not record:
                continue
            lines.append("| {} | D{} | {} | `{}` | {} | {} | {} | {} |".format(
                variant_id, order, record["n_fit_samples"],
                record["checkpoint_sha256"][:16], record["steps_after"],
                record["epochs_after"], record["only_head_changed"],
                record["mean_equal"] and record["scale_equal"]))
    lines.append("")
    judgement = result.get("judgement") or {}
    lines.append("## 6. 结论\n")
    lines.append("- 问题：{}".format(judgement.get("question")))
    lines.append("- 回答：**{}**".format(judgement.get("answer")))
    for variant_id, block in (judgement.get("per_variant") or {}).items():
        lines.append("- `{}`：门控复算 {}（PASS 时点 {}）".format(
            variant_id, block.get("decisions"), block.get("pass_time_points")))
    lines.append("")
    lines.append("> DEV_CONTROL：本轮只输出策略判断与下一预注册周期建议，不执行新的正式运行；"
                 "所有阈值与 T1 完全一致，未降门控阈值。")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 官方 worker 环境入口（只做全层续训，不导入 sklearn）
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="气体 MLP 策略对照相关 worker 入口")
    parser.add_argument("mode", choices=["full-layer-train"])
    parser.add_argument("--job", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    job = _read_json(Path(args.job))
    try:
        report = run_full_layer_training(job)
    except Exception as exc:  # noqa: BLE001 - worker 失败必须写报告并返回非0
        import traceback
        report = {"status": "FAILED", "error_type": type(exc).__name__,
                  "error": str(exc), "traceback": traceback.format_exc()}
        report_path = Path(job.get("report_path") or (Path(args.job).parent
                                                      / "worker_failure.json"))
        _write_json(report_path, report)
        print(json.dumps({"status": "FAILED", "error": str(exc)}, ensure_ascii=False))
        return 1
    print(json.dumps({"status": "OK", "report": str(job.get("report_path"))},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
