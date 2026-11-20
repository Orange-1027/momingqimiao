"""气体官方 CPU MLP 任务头：分类头训练、官方格式保存与官方隔离 worker 预测。

本模块只做三件事（不参与权限判定、不持有标签金库）：

1) 用官方 ``baselines/model.py`` 的 ``Model`` 加载/保存 ``contest.cpu-mlp.v1`` checkpoint；
2) 实现"只更新分类头 w2,b2"的候选训练：w1、b1、mean、scale 永久冻结，
   Adam 一阶/二阶矩、批次洗牌、特征标准化、特征裁剪与官方 ``Model.fit`` 同语义；
3) 通过官方隔离 worker（``.venv-d01``、numpy==1.26.4、
   ``zhixun_engine.tasks.d0_baseline.worker predict``）做预测，保证候选制品确实能被
   官方 ``Model.load`` 与官方预测入口加载。

设计约束：
- 不修改官方包源码；官方 ``model.py`` 按 ``configs/m0/manifest.v1.json`` 的
  ``source_sha256`` 先核验再导入（只导入单文件 ``model.py``，不构造 ``baselines`` 包命名空间）；
- 训练配置（epochs/lr/batch_size/seed/可训练参数/target 顺序）由预注册计划传入，本模块
  只校验、不自行选择；
- 头训练梯度裁剪范数只对可训练头参数 (w2,b2) 求（预注册 ``clip_scope``），
  w1/b1 的梯度不计算也不更新；
- 预测只接收特征行（128 维，顺序 f001..f128），不接收标签。

证据类别：真实运行 A_SIMULATED；合成夹具 SYNTHETIC_ONLY（``use_worker=False``）。
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

# BLAS 单线程必须在 numpy 导入前生效（若本机已导入 numpy 则此设置不改变既有状态）。
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("BASELINE_CPU_THREADS", "1")

import numpy as np  # noqa: E402  (线程环境必须先设置)

CLASS_NAMES: Tuple[str, ...] = (
    "Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")
LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
FEATURE_COUNT = 128
OFFICIAL_FORMAT = "contest.cpu-mlp.v1"
NUMPY_LOCK = "1.26.4"
PYTHON_MIN = (3, 10)
PYTHON_MAX = (3, 13)
WORKER_MODULE = "zhixun_engine.tasks.d0_baseline.worker"
SOURCE_FILES = ("model.py", "data.py", "predict.py", "train.py")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def normalize_digest(value: str) -> str:
    text = str(value or "")
    if text.startswith("sha256:"):
        text = text[len("sha256:"):]
    if len(text) != 64 or any(ch not in "0123456789abcdef" for ch in text):
        raise ValueError("非法 sha256 摘要: {!r}".format(value))
    return text


def _array_sha256(array: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(array, dtype=np.float64).tobytes())


def _load_py_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("无法导入官方模块: {}".format(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# 官方基线包：核验源码 + 加载/保存 Model
# ---------------------------------------------------------------------------


class OfficialBaselinePackage:
    """官方 baselines 包的只读封装（源码先按 m0 清单核对，再导入单文件 model.py）。"""

    def __init__(self, baseline_dir: Path,
                 source_sha256: Optional[Mapping[str, str]] = None) -> None:
        self.baseline_dir = Path(baseline_dir).resolve()
        self.source_sha256 = {name: normalize_digest(value)
                              for name, value in dict(source_sha256 or {}).items()}
        self._model_module = None

    # -- 源码核验 --------------------------------------------------------
    def verify_sources(self) -> Dict[str, Any]:
        problems: List[str] = []
        files: Dict[str, Any] = {}
        for name in SOURCE_FILES:
            path = self.baseline_dir / "baselines" / name
            if not path.is_file():
                problems.append("缺少官方源码: {}".format(path))
                files[name] = {"path": str(path), "exists": False, "sha256": None,
                               "expected": self.source_sha256.get(name), "match": False}
                continue
            actual = sha256_file(path)
            expected = self.source_sha256.get(name)
            match = expected is None or actual == expected
            if not match:
                problems.append("官方源码摘要不符: {} actual={} expected={}".format(
                    name, actual, expected))
            files[name] = {"path": str(path), "exists": True, "sha256": actual,
                           "expected": expected, "match": match}
        if not (self.baseline_dir / "baselines" / "configs" / "A.json").is_file():
            problems.append("缺少官方 profile: baselines/configs/A.json")
        return {"status": "PASS" if not problems else "FAIL",
                "problems": problems, "baseline_dir": str(self.baseline_dir),
                "files": files}

    def require_verified(self) -> Dict[str, Any]:
        report = self.verify_sources()
        if report["status"] != "PASS":
            raise RuntimeError("官方基线包核验失败: {}".format(report["problems"]))
        return report

    # -- Model 加载/保存 -------------------------------------------------
    def model_module(self):
        if self._model_module is None:
            self.require_verified()
            self._model_module = _load_py_module(
                "zxe_official_gas_model", self.baseline_dir / "baselines" / "model.py")
        return self._model_module

    def model_class(self):
        return self.model_module().Model

    def load_model(self, checkpoint: Path):
        return self.model_class().load(Path(checkpoint))

    def load_model_bytes(self, raw: bytes, scratch_dir: Path, name: str = "parent") -> Any:
        scratch = Path(scratch_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        path = scratch / "{}-{}.npz".format(name, sha256_bytes(raw)[:16])
        path.write_bytes(raw)
        try:
            return self.load_model(path)
        finally:
            try:
                path.unlink()
            except OSError:
                pass

    def save_model_bytes(self, model: Any, scratch_dir: Path) -> bytes:
        scratch = Path(scratch_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="save-", dir=str(scratch)) as temporary:
            path = Path(temporary) / "checkpoint.npz"
            model.save(path)
            return path.read_bytes()


def official_source_sha256_from_m0(m0_manifest: Mapping[str, Any],
                                   task_key: str = "A") -> Dict[str, str]:
    """从 m0 清单取官方源码 sha256（去 ``sha256:`` 前缀）。"""
    spec = m0_manifest["tasks"][task_key]
    return {name: normalize_digest(value)
            for name, value in dict(spec.get("source_sha256") or {}).items()}


def feature_schema_sha256(feature_paths: Sequence[str]) -> str:
    return sha256_bytes(json.dumps(list(feature_paths), ensure_ascii=False).encode("utf-8"))


# ---------------------------------------------------------------------------
# 模型状态摘要与头参数比较
# ---------------------------------------------------------------------------


def model_state_summary(model: Any, *, checkpoint_sha256: Optional[str] = None,
                        checkpoint_path: Optional[Path] = None) -> Dict[str, Any]:
    meta = model.meta
    tensors: Dict[str, Any] = {}
    for name in ("w1", "b1", "w2", "b2"):
        array = np.asarray(model.params[name], dtype=np.float64)
        tensors[name] = {
            "shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": _array_sha256(array),
            "abs_sum": float(np.sum(np.abs(array))),
        }
    adam = {}
    for group_name, group in (("first", model.first), ("second", model.second)):
        adam[group_name] = {name: {"sha256": _array_sha256(np.asarray(group[name])),
                                   "abs_sum": float(np.sum(np.abs(group[name])))}
                            for name in ("w1", "b1", "w2", "b2")}
    summary = {
        "format": meta.get("format"),
        "task": meta.get("task"),
        "device": meta.get("device"),
        "classes": list(meta.get("classes") or []),
        "hidden": int(meta.get("hidden")),
        "steps": int(meta.get("steps")),
        "epochs": int(meta.get("epochs")),
        "seed": int(meta.get("seed")),
        "parameter_count": int(meta.get("parameter_count")),
        "learning_rate": meta.get("learning_rate"),
        "batch_size": meta.get("batch_size"),
        "target_mean": float(meta.get("target_mean", 0.0)),
        "target_scale": float(meta.get("target_scale", 1.0)),
        "feature_count": len(meta.get("paths") or []),
        "feature_schema_sha256": feature_schema_sha256(meta.get("paths") or []),
        "tensors": tensors,
        "mean_sha256": _array_sha256(np.asarray(model.mean)),
        "scale_sha256": _array_sha256(np.asarray(model.scale)),
        "adam": adam,
        "checkpoint_sha256": checkpoint_sha256,
    }
    if checkpoint_path is not None:
        summary["checkpoint_path"] = str(checkpoint_path)
        summary["checkpoint_bytes"] = Path(checkpoint_path).stat().st_size
    return summary


def compare_models(parent: Any, candidate: Any) -> Dict[str, Any]:
    """候选与 parent 的逐张量比较：冻结参数必须逐元素相等，头参数应发生变化。"""
    frozen_names = ("w1", "b1")
    frozen_equal: Dict[str, bool] = {
        name: bool(np.array_equal(np.asarray(parent.params[name]),
                                  np.asarray(candidate.params[name])))
        for name in frozen_names}
    frozen_equal["mean"] = bool(np.array_equal(np.asarray(parent.mean),
                                               np.asarray(candidate.mean)))
    frozen_equal["scale"] = bool(np.array_equal(np.asarray(parent.scale),
                                                np.asarray(candidate.scale)))
    head: Dict[str, Any] = {}
    for name in ("w2", "b2"):
        before = np.asarray(parent.params[name], dtype=np.float64)
        after = np.asarray(candidate.params[name], dtype=np.float64)
        head[name] = {
            "changed": bool(not np.array_equal(before, after)),
            "max_abs_delta": float(np.max(np.abs(after - before))) if before.size else 0.0,
            "parent_sha256": _array_sha256(before),
            "candidate_sha256": _array_sha256(after),
        }
    frozen_adam_equal = {}
    for name in ("w1", "b1"):
        frozen_adam_equal[name] = {
            "first": bool(np.array_equal(np.asarray(parent.first[name]),
                                         np.asarray(candidate.first[name]))),
            "second": bool(np.array_equal(np.asarray(parent.second[name]),
                                          np.asarray(candidate.second[name]))),
        }
    return {
        "frozen_tensors_equal": frozen_equal,
        "frozen_adam_equal": frozen_adam_equal,
        "head_changed": head,
        "only_head_changed": bool(all(frozen_equal.values())
                                  and all(item["changed"] for item in head.values())),
        "classes_equal": list(parent.meta["classes"]) == list(candidate.meta["classes"]),
        "hidden_equal": int(parent.meta["hidden"]) == int(candidate.meta["hidden"]),
        "feature_schema_equal": parent.meta["paths"] == candidate.meta["paths"],
        "parameter_count_equal": int(parent.meta["parameter_count"])
        == int(candidate.meta["parameter_count"]),
        "target_scaling_equal": (float(parent.meta.get("target_mean", 0.0))
                                 == float(candidate.meta.get("target_mean", 0.0))
                                 and float(parent.meta.get("target_scale", 1.0))
                                 == float(candidate.meta.get("target_scale", 1.0))),
        "steps_delta": int(candidate.meta["steps"]) - int(parent.meta["steps"]),
        "epochs_delta": int(candidate.meta["epochs"]) - int(parent.meta["epochs"]),
        "batch_size": int(parent.meta.get("batch_size")),
        "learning_rate": parent.meta.get("learning_rate"),
    }


# ---------------------------------------------------------------------------
# 头训练：只更新 w2,b2，语义对齐官方 Model.fit
# ---------------------------------------------------------------------------


def validate_head_training_config(config: Mapping[str, Any],
                                  model: Any) -> Dict[str, Any]:
    required = ("epochs", "learning_rate", "batch_size", "seed")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError("候选训练配置缺少字段: {}".format(missing))
    epochs = int(config["epochs"])
    learning_rate = float(config["learning_rate"])
    batch_size = int(config["batch_size"])
    seed = int(config["seed"])
    optimizer = dict(config.get("optimizer") or {})
    expected_optimizer = {"name": "Adam", "beta1": 0.9, "beta2": 0.999,
                          "epsilon": 1e-08, "gradient_clip_norm": 5.0}
    problems: List[str] = []
    if not 1 <= epochs <= 10000:
        problems.append("epochs 不在 1..10000")
    if not 0 < learning_rate <= 1:
        problems.append("learning_rate 非法")
    if not 1 <= batch_size <= 65536:
        problems.append("batch_size 非法")
    for key, value in expected_optimizer.items():
        if optimizer.get(key) != value:
            problems.append("optimizer.{}={!r} != {!r}".format(key, optimizer.get(key), value))
    trainable = list(config.get("trainable_tensors") or ["w2", "b2"])
    frozen = list(config.get("frozen_tensors") or ["w1", "b1", "mean", "scale"])
    if trainable != ["w2", "b2"]:
        problems.append("可训练张量必须恰为 ['w2','b2']: {}".format(trainable))
    for name in ("w1", "b1", "mean", "scale"):
        if name not in frozen:
            problems.append("冻结张量缺少 {}".format(name))
    if model.meta.get("task") != "classification":
        problems.append("任务类型不是 classification")
    if list(model.meta.get("classes") or []) != list(CLASS_NAMES):
        problems.append("类别顺序与固定六类官方顺序不一致")
    if int(model.meta.get("hidden")) != 32:
        problems.append("hidden 不是 32")
    if int(model.meta.get("seed")) != seed:
        problems.append("parent seed={} 与预注册 seed={} 不一致（不得更换随机种子）".format(
            model.meta.get("seed"), seed))
    if int(model.meta.get("batch_size", -1)) != batch_size:
        problems.append("parent batch_size={} 与预注册 {} 不一致".format(
            model.meta.get("batch_size"), batch_size))
    if float(model.meta.get("learning_rate", -1.0)) != learning_rate:
        problems.append("parent learning_rate={} 与预注册 {} 不一致".format(
            model.meta.get("learning_rate"), learning_rate))
    if model.meta.get("format") != OFFICIAL_FORMAT:
        problems.append("parent checkpoint 格式不是 {}".format(OFFICIAL_FORMAT))
    if problems:
        raise ValueError("候选训练配置/父制品校验失败: {}".format("; ".join(problems)))
    return {"status": "PASS", "epochs": epochs, "learning_rate": learning_rate,
            "batch_size": batch_size, "seed": seed, "optimizer": optimizer,
            "trainable_tensors": trainable, "frozen_tensors": frozen,
            "clip_scope": optimizer.get("clip_scope", "trainable_head_gradients")}


def fit_head_only(model: Any, features: Sequence[Sequence[float]],
                  labels: Sequence[int], config: Mapping[str, Any]) -> Dict[str, Any]:
    """只更新 w2、b2 的候选训练；返回逐 epoch loss 与步数证据。

    Adam 与官方 ``Model.fit`` 相同（beta1=.9、beta2=.999、eps=1e-8、
    梯度范数裁剪到 5.0、按 (seed, epochs_before_epoch) 洗牌）。区别仅在：
    - 只对可训练头 (w2,b2) 求梯度/首二阶矩/裁剪范数，w1/b1/mean/scale 不变；
    - 网络前向与 softmax 交叉熵与官方实现逐行一致。
    """
    checks = validate_head_training_config(config, model)
    optimizer = checks["optimizer"]
    beta1 = float(optimizer["beta1"])
    beta2 = float(optimizer["beta2"])
    epsilon = float(optimizer["epsilon"])
    clip = float(optimizer["gradient_clip_norm"])
    epochs = checks["epochs"]
    learning_rate = checks["learning_rate"]
    batch_size = checks["batch_size"]
    seed = checks["seed"]

    x = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
    target_labels = np.asarray([int(v) for v in labels], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT:
        raise ValueError("候选训练特征矩阵形状非法: {}".format(x.shape))
    if target_labels.shape != (len(x),):
        raise ValueError("候选训练特征与标签数量不一致")
    if not len(x):
        raise ValueError("候选训练集为空")
    unknown = sorted(set(target_labels.tolist()) - set(LABELS))
    if unknown:
        raise ValueError("候选训练标签超出固定六类: {}".format(unknown))
    target_index = target_labels - 1  # 官方类别下标 0..5

    normalized = model.normalized(x)
    before_steps = int(model.meta["steps"])
    before_epochs = int(model.meta["epochs"])
    steps_per_epoch = int(math.ceil(len(x) / batch_size))
    epoch_losses: List[float] = []
    parameter_checksums: List[Dict[str, Any]] = []
    for _ in range(epochs):
        rng = np.random.default_rng(
            np.random.SeedSequence([seed, int(model.meta["epochs"])]))
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = normalized[indices]
            expected = target_index[indices]
            hidden = np.tanh(batch @ model.params["w1"] + model.params["b1"])
            logits = hidden @ model.params["w2"] + model.params["b2"]
            logits = logits - logits.max(axis=1, keepdims=True)
            probabilities = np.exp(logits)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
            loss_sum -= float(np.log(np.maximum(
                probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
            delta = probabilities
            delta[np.arange(len(indices)), expected] -= 1
            delta /= len(indices)
            gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
            norm = math.sqrt(sum(float(np.sum(gradient * gradient))
                                 for gradient in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("非有限梯度，拒绝继续训练")
            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                scaled = gradient * min(1.0, clip / max(norm, 1e-12))
                model.first[name] = beta1 * model.first[name] + (1 - beta1) * scaled
                model.second[name] = beta2 * model.second[name] + (1 - beta2) * scaled ** 2
                first_hat = model.first[name] / (1 - beta1 ** model.meta["steps"])
                second_hat = model.second[name] / (1 - beta2 ** model.meta["steps"])
                model.params[name] -= (learning_rate * first_hat
                                       / (np.sqrt(second_hat) + epsilon))
            if not (np.all(np.isfinite(model.params["w2"]))
                    and np.all(np.isfinite(model.params["b2"]))):
                raise ValueError("头参数出现非有限值，拒绝保存")
        model.meta["epochs"] += 1
        epoch_losses.append(loss_sum / len(x))
        parameter_checksums.append({
            "epoch": int(model.meta["epochs"]),
            "step": int(model.meta["steps"]),
            "loss": epoch_losses[-1],
            "w2_sha256": _array_sha256(model.params["w2"]),
            "b2_sha256": _array_sha256(model.params["b2"]),
        })
    model.validate()
    if int(model.meta["steps"]) != before_steps + epochs * steps_per_epoch:
        raise RuntimeError("步数与预注册 epoch×step 不一致")
    if int(model.meta["epochs"]) != before_epochs + epochs:
        raise RuntimeError("epoch 计数与预注册不一致")
    return {
        "status": "PASS",
        "config": checks,
        "n_fit_samples": int(len(x)),
        "steps_per_epoch": steps_per_epoch,
        "steps_before": before_steps,
        "steps_after": int(model.meta["steps"]),
        "epochs_before": before_epochs,
        "epochs_after": int(model.meta["epochs"]),
        "epoch_losses": epoch_losses,
        "epoch_checksums": parameter_checksums,
        "n_batches_total": epochs * steps_per_epoch,
        "feature_count": int(x.shape[1]),
        "label_set": sorted(set(target_labels.tolist())),
        "label_to_index_note": "官方训练目标为类别下标 0..5（标签1..6减1），类别顺序固定 Ethanol..Toluene",
    }


# ---------------------------------------------------------------------------
# 样本按类上限选择（确定性 sha256 排序）
# ---------------------------------------------------------------------------


def select_fit_samples(pool: Sequence[Mapping[str, Any]], *, per_class_cap: int,
                       salt: str) -> Dict[str, Any]:
    """按类确定性上限选样；pool 元素需含 sample_id/event_id/label/features。"""
    if per_class_cap <= 0:
        raise ValueError("per_class_cap 必须为正")
    by_class: Dict[int, List[Mapping[str, Any]]] = {label: [] for label in LABELS}
    per_event_available: Dict[str, Dict[str, int]] = {}
    for item in pool:
        label = int(item["label"])
        if label not in by_class:
            raise ValueError("样本标签超出固定六类: {!r}".format(item.get("sample_id")))
        by_class[label].append(item)
        event_id = str(item["event_id"])
        row = per_event_available.setdefault(event_id, {str(v): 0 for v in LABELS})
        row[str(label)] += 1
    selected: List[Mapping[str, Any]] = []
    per_class_available: Dict[str, int] = {}
    per_class_selected: Dict[str, int] = {}
    for label in LABELS:
        items = by_class[label]
        per_class_available[str(label)] = len(items)
        ranked = sorted(items, key=lambda item: (
            sha256_bytes("{}|{}".format(salt, item["sample_id"]).encode("utf-8")),
            str(item["sample_id"])))
        chosen = ranked[:per_class_cap]
        per_class_selected[str(label)] = len(chosen)
        selected.extend(chosen)
    selected.sort(key=lambda item: str(item["sample_id"]))
    per_event_selected: Dict[str, Dict[str, int]] = {}
    for item in selected:
        event_id = str(item["event_id"])
        row = per_event_selected.setdefault(event_id, {str(v): 0 for v in LABELS})
        row[str(int(item["label"]))] += 1
    return {
        "n_pool": len(pool),
        "n_selected": len(selected),
        "per_class_cap": int(per_class_cap),
        "salt": salt,
        "ranking": "sha256(salt + '|' + sample_id) 十六进制升序，同类取前 cap 条",
        "per_class_available": per_class_available,
        "per_class_selected": per_class_selected,
        "per_event_per_class_available": {
            event_id: dict(sorted(row.items())) for event_id, row in sorted(per_event_available.items())},
        "per_event_per_class_selected": {
            event_id: dict(sorted(row.items())) for event_id, row in sorted(per_event_selected.items())},
        "selected_sample_ids": [str(item["sample_id"]) for item in selected],
        "selected_features": [tuple(float(v) for v in item["features"]) for item in selected],
        "selected_labels": [int(item["label"]) for item in selected],
        "selection_sha256": sha256_bytes(json.dumps(
            [str(item["sample_id"]) for item in selected],
            ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
    }


# ---------------------------------------------------------------------------
# 官方隔离 worker 预测 / 进程内预测（合成夹具）
# ---------------------------------------------------------------------------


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


class OfficialMlpEngine:
    """官方 MLP 制品加载/保存/训练/预测引擎。

    ``use_worker=True``：预测走官方隔离 worker（真实运行，A_SIMULATED）；
    ``use_worker=False``：预测在进程内用官方 ``Model.predict``（仅合成夹具，SYNTHETIC_ONLY）。
    """

    def __init__(self, *, baseline_dir: Path, package: OfficialBaselinePackage,
                 worker_python: Optional[Path], repo_root: Path,
                 feature_paths: Sequence[str], classes: Sequence[str],
                 profile_path: Path, profile_sha256: str,
                 python_range: Sequence[int] = (3, 10, 3, 13),
                 numpy_lock: str = NUMPY_LOCK, timeout: float = 900.0,
                 use_worker: bool = True) -> None:
        self.package = package
        self.baseline_dir = Path(baseline_dir).resolve()
        self.worker_python = Path(worker_python).resolve() if worker_python else None
        self.repo_root = Path(repo_root).resolve()
        self.repo_src = self.repo_root / "src"
        self.feature_paths = list(feature_paths)
        self.classes = list(classes)
        self.profile_path = Path(profile_path).resolve()
        self.profile_sha256 = normalize_digest(profile_sha256)
        self.python_range = tuple(int(v) for v in python_range)
        self.numpy_lock = str(numpy_lock)
        self.timeout = float(timeout)
        self.use_worker = bool(use_worker)
        if self.use_worker and self.worker_python is None:
            raise ValueError("官方 worker 预测需要 --worker-python")
        if sha256_file(self.profile_path) != self.profile_sha256:
            raise ValueError("官方 profile 摘要不符: {}".format(self.profile_path))
        if feature_schema_sha256(self.feature_paths) == "":
            raise ValueError("feature_paths 为空")
        self.source_sha256 = dict(package.source_sha256)

    # -- 引擎身份 --------------------------------------------------------
    def identity(self) -> Dict[str, Any]:
        info = {
            "engine_version": "gas-official-mlp-engine/1.0",
            "baseline_dir": str(self.baseline_dir),
            "profile_path": str(self.profile_path),
            "profile_sha256": "sha256:" + self.profile_sha256,
            "feature_count": len(self.feature_paths),
            "feature_schema_sha256": "sha256:" + feature_schema_sha256(self.feature_paths),
            "classes": list(self.classes),
            "predict_engine": "official_isolated_worker" if self.use_worker else "in_process_official_model",
            "worker_python": str(self.worker_python) if self.worker_python else None,
            "numpy_lock": self.numpy_lock,
            "source_sha256": {name: "sha256:" + value
                              for name, value in self.source_sha256.items()},
        }
        if self.use_worker:
            probe = (
                "import json,platform,numpy\n"
                "print(json.dumps({'python': platform.python_version(),"
                " 'numpy': numpy.__version__}))\n")
            completed = subprocess.run(
                [str(self.worker_python), "-X", "utf8", "-c", probe],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                env=_worker_env(self.repo_src), timeout=120)
            if completed.returncode != 0:
                raise RuntimeError("官方 worker 探测失败: {}".format(
                    (completed.stderr or completed.stdout or "").strip()[-500:]))
            info["worker_environment"] = json.loads(completed.stdout.strip().splitlines()[-1])
            if info["worker_environment"]["numpy"] != self.numpy_lock:
                raise RuntimeError("worker numpy {} != lock {}".format(
                    info["worker_environment"]["numpy"], self.numpy_lock))
        return info

    # -- 加载/保存 -------------------------------------------------------
    def load(self, checkpoint_path: Path) -> Dict[str, Any]:
        path = Path(checkpoint_path)
        if not path.is_file():
            raise ValueError("checkpoint 不存在: {}".format(path))
        sha = sha256_file(path)
        model = self.package.load_model(path)
        summary = model_state_summary(model, checkpoint_sha256=sha, checkpoint_path=path)
        if summary["format"] != OFFICIAL_FORMAT:
            raise ValueError("checkpoint 格式不是 {}".format(OFFICIAL_FORMAT))
        if summary["feature_count"] != len(self.feature_paths):
            raise ValueError("checkpoint 特征数与官方 feature_paths 不一致")
        if summary["feature_schema_sha256"] != feature_schema_sha256(self.feature_paths):
            raise ValueError("checkpoint 特征顺序与官方 feature_paths 不一致")
        if summary["classes"] != list(self.classes):
            raise ValueError("checkpoint 类别顺序与官方 profile 不一致")
        return {"path": path, "sha256": sha, "summary": summary, "model": model}

    def save_model_bytes(self, model: Any, scratch_dir: Path) -> Dict[str, Any]:
        raw = self.package.save_model_bytes(model, scratch_dir)
        sha = sha256_bytes(raw)
        reloaded = self.package.load_model_bytes(raw, scratch_dir, name="reload")
        summary = model_state_summary(reloaded, checkpoint_sha256=sha)
        if summary["format"] != OFFICIAL_FORMAT:
            raise RuntimeError("候选 checkpoint 重载后格式不符")
        return {"bytes": raw, "sha256": sha, "bytes_size": len(raw),
                "reload_summary": summary, "reload_ok": True}

    def train_head_only(self, parent_checkpoint: Path, features: Sequence[Sequence[float]],
                        labels: Sequence[int], config: Mapping[str, Any],
                        scratch_dir: Path) -> Dict[str, Any]:
        parent_path = Path(parent_checkpoint)
        parent_raw = parent_path.read_bytes()
        parent_sha = sha256_bytes(parent_raw)
        parent_model = self.package.load_model_bytes(parent_raw, scratch_dir, name="parent")
        parent_cmp = self.package.load_model_bytes(parent_raw, scratch_dir, name="parent_cmp")
        parent_summary = model_state_summary(parent_model, checkpoint_sha256=parent_sha)
        fit = fit_head_only(parent_model, features, labels, config)
        saved = self.save_model_bytes(parent_model, scratch_dir)
        candidate_model = self.package.load_model_bytes(saved["bytes"], scratch_dir,
                                                        name="candidate")
        comparison = compare_models(parent_cmp, candidate_model)
        candidate_summary = model_state_summary(
            candidate_model, checkpoint_sha256=saved["sha256"])
        if not comparison["only_head_changed"]:
            raise RuntimeError("候选并非仅分类头更新: {}".format(comparison))
        return {
            "status": "PASS",
            "parent_checkpoint": str(parent_path),
            "parent_sha256": parent_sha,
            "parent_summary": parent_summary,
            "training": fit,
            "candidate_bytes": saved["bytes"],
            "candidate_sha256": saved["sha256"],
            "candidate_bytes_size": saved["bytes_size"],
            "candidate_summary": candidate_summary,
            "comparison": comparison,
            "reload_ok": True,
        }

    # -- 预测 ------------------------------------------------------------
    def predict(self, handle: Mapping[str, Any], features: Sequence[Sequence[float]],
                *, scratch_dir: Path) -> Dict[str, Any]:
        rows = [[float(v) for v in row] for row in features]
        if not rows:
            raise ValueError("预测特征行为空")
        for index, row in enumerate(rows):
            if len(row) != len(self.feature_paths):
                raise ValueError("第{}行特征数 {} != {}".format(
                    index, len(row), len(self.feature_paths)))
        if self.use_worker:
            return self._predict_with_worker(handle, rows, Path(scratch_dir))
        return self._predict_in_process(handle, rows)

    def _predict_in_process(self, handle: Mapping[str, Any],
                            rows: Sequence[Sequence[float]]) -> Dict[str, Any]:
        matrix = np.asarray(rows, dtype=np.float64)
        model = handle["model"]
        scores = np.asarray(model.predict(matrix), dtype=np.float64)
        if scores.shape != (len(rows), len(self.classes)):
            raise RuntimeError("进程内预测输出形状非法: {}".format(scores.shape))
        probabilities = [[float(v) for v in row] for row in scores]
        predictions = [int(np.argmax(row)) + 1 for row in probabilities]
        return {"predictions": predictions, "probabilities": probabilities,
                "classes": list(self.classes), "n_samples": len(predictions),
                "engine": "in_process_official_model",
                "labels_present": False,
                "input_fields": ["features"]}

    def _predict_with_worker(self, handle: Mapping[str, Any],
                             rows: Sequence[Sequence[float]],
                             scratch_dir: Path) -> Dict[str, Any]:
        summary = handle["summary"]
        scratch = Path(scratch_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        requests_path = scratch / "requests.jsonl"
        predictions_path = scratch / "predictions.jsonl"
        report_path = scratch / "predict_report.json"
        job_path = scratch / "job.json"
        with requests_path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps({"inputs": {"features": list(row)}},
                                        ensure_ascii=False, allow_nan=False) + "\n")
        job = {
            "baseline_dir": str(self.baseline_dir),
            "checkpoint": str(Path(handle["path"]).resolve()),
            "profile": str(self.profile_path),
            "task_type": "classification",
            "feature_paths": list(self.feature_paths),
            "classes": list(self.classes),
            "requests": str(requests_path),
            "request_rows": len(rows),
            "predictions_out": str(predictions_path),
            "report_path": str(report_path),
            "fixed_indices": [0, len(rows) // 2, len(rows) - 1],
            "tolerance": 1e-9,
            "expected": {
                "python_min": [self.python_range[0], self.python_range[1]],
                "python_max": [self.python_range[2], self.python_range[3]],
                "numpy_version": self.numpy_lock,
                "checkpoint_sha256": summary["checkpoint_sha256"],
                "profile_sha256": self.profile_sha256,
                "source_sha256": {name: value
                                  for name, value in self.source_sha256.items()
                                  if name in ("model.py", "data.py", "predict.py")},
                **{name: summary[name] for name in
                   ("hidden", "steps", "epochs", "seed", "parameter_count")},
            },
        }
        job_path.write_text(json.dumps(job, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
        command = [str(self.worker_python), "-X", "utf8", "-m", WORKER_MODULE,
                   "predict", "--job", str(job_path)]
        completed = subprocess.run(
            command, cwd=str(self.repo_root), env=_worker_env(self.repo_src),
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=self.timeout)
        if not report_path.is_file():
            raise RuntimeError("官方 worker 未写预测报告: rc={} stderr={}".format(
                completed.returncode, (completed.stderr or "").strip()[-800:]))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "OK":
            raise RuntimeError("官方 worker 预测失败: {} {}".format(
                report.get("error_type"), report.get("error")))
        if completed.returncode != 0:
            raise RuntimeError("官方 worker 退出码非0: {}".format(completed.returncode))
        if not report.get("row_vs_batch", {}).get("pass"):
            raise RuntimeError("官方 worker 逐行/批量预测不一致")
        model_meta = report.get("model_meta") or {}
        for name in ("hidden", "steps", "epochs", "seed", "parameter_count"):
            if int(model_meta.get(name)) != int(summary[name]):
                raise RuntimeError("官方 worker 加载的 {} 与登记不一致: {} != {}".format(
                    name, model_meta.get(name), summary[name]))
        if model_meta.get("feature_schema_sha256") != summary["feature_schema_sha256"]:
            raise RuntimeError("官方 worker 特征顺序与登记不一致")
        with predictions_path.open("r", encoding="utf-8") as stream:
            outputs = [json.loads(line)["outputs"] for line in stream if line.strip()]
        if len(outputs) != len(rows):
            raise RuntimeError("官方 worker 预测行数不符")
        probabilities: List[List[float]] = []
        for index, output in enumerate(outputs):
            if [item["label"] for item in output] != list(self.classes):
                raise RuntimeError("第{}行类别列顺序不符".format(index))
            probabilities.append([float(item["score"]) for item in output])
        predictions = [int(np.argmax(row)) + 1 for row in probabilities]
        return {"predictions": predictions, "probabilities": probabilities,
                "classes": list(self.classes), "n_samples": len(predictions),
                "engine": "official_isolated_worker",
                "labels_present": False,
                "input_fields": ["features"],
                "worker": {
                    "command": command,
                    "returncode": completed.returncode,
                    "report_path": str(report_path),
                    "checkpoint_sha256_before": report.get("checkpoint_sha256_before"),
                    "checkpoint_sha256_after": report.get("checkpoint_sha256_after"),
                    "feature_schema_sha256": model_meta.get("feature_schema_sha256"),
                    "row_vs_batch_pass": True,
                    "environment": report.get("environment"),
                    "timing": report.get("timing"),
                    "model_meta": model_meta,
                }}
