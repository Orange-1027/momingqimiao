"""气体任务（A）的 live drift-stream 驱动。

实现 ``zhixun_engine.harness.live_stream.TaskDriver``：

- 两阶段数据源：复用 ``harness/data_source.build_event_source("real", ...)``
  （启动 0 打开；begin_event 只特征；read_feedback 封存核验后才解析标签）。
- 模型：官方 A 包 ``contest.cpu-mlp.v1`` checkpoint；E0/E2 各自独立复制初始制品，
  字节相同（同一起点）；候选=全层续训（r2 语义：5 epoch、lr=0.003、bs=128、seed=42，
  mean/scale 冻结）。
- 指标：固定六类 Macro-F1（主指标）、Accuracy、乙醛（class4）召回/精确率/误报率、
  乙醇（class1）召回、甲苯→乙醛与乙醛→乙醇混淆、最差批。
- 门控：逐字沿用 r1/r2 冻结阈值；气体 PASS=STAGE、REJECT=REJECT，不产生 DEFER。
- 监测：support_share_c4 / precision_c4 / false_alarm_rate_c4 / class1_recall /
  macro_f1 独立判断支持数；缺标签→UNJUDGEABLE；不写入门控决策。
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.harness import data_source as ds_mod
from zhixun_engine.harness.live_stream import (
    ArmModel,
    ArmPrediction,
    CandidateArtifact,
    DecisionRecord,
    FitSample,
    GateVerdict,
    StreamEvent,
    _digest_json,
    _sha256_bytes,
    _sha256_file,
)
from zhixun_engine.harness.mlp_e0e2 import metric_view
from zhixun_engine.harness.mlp_e0e2_full import train_full_layer_candidate
from zhixun_engine.tasks.gas import metrics as gas_metrics
from zhixun_engine.tasks.gas import mlp_head
from zhixun_engine.tasks.gas import mlp_head_strategy

GAS_CLASSES = [1, 2, 3, 4, 5, 6]
CLASS_NAMES = {1: "ethanol", 2: "ethylene", 3: "ammonia", 4: "acetaldehyde",
               5: "acetone", 6: "toluene"}


def _fit_class_counts(labels: Sequence[float]) -> Dict[str, int]:
    counts = {str(label): 0 for label in GAS_CLASSES}
    for value in labels:
        counts[str(int(value))] += 1
    return counts


def _normalized_class_weights(spec: Mapping[str, Any],
                              labels: Sequence[float]
                              ) -> Tuple[List[float], Dict[str, Any]]:
    """按当前拟合池标签计算逐类权重（因果：只用已获准历史标签）。"""
    counts = _fit_class_counts(labels)
    total = int(sum(counts.values()))
    if total <= 0:
        raise ValueError("拟合池为空，无法计算类权重")
    formula = str(spec.get("formula") or "explicit")
    raw: Dict[int, Optional[float]] = {}
    for label in GAS_CLASSES:
        count = int(counts[str(label)])
        if formula == "inverse_sqrt":
            raw[label] = (math.sqrt(total / (len(GAS_CLASSES) * count))
                          if count > 0 else None)
        else:
            raw[label] = 1.0
    for key, value in (spec.get("multipliers") or {}).items():
        label = int(key)
        if raw.get(label) is not None:
            raw[label] = float(raw[label]) * float(value)
    for key, value in (spec.get("explicit") or {}).items():
        raw[int(key)] = float(value)
    present = [value for value in raw.values() if value is not None]
    mean_raw = float(sum(present) / len(present))
    vector = [(float(raw[label]) / mean_raw if raw[label] is not None else 1.0)
              for label in GAS_CLASSES]
    return vector, {"formula": formula, "class_counts": counts,
                    "normalized_vector": [round(value, 12) for value in vector],
                    "mean_normalized": 1.0, "n_samples": total}


def _prior_boost_vector(spec: Mapping[str, Any],
                        prior: Sequence[float]) -> List[float]:
    """先验校准增益 g_c = prior_c^{-tau_c}（可逐类覆盖与额外增益）。"""
    tau = float(spec.get("tau", 1.0))
    boost: List[float] = []
    for index, value in enumerate(prior):
        exponent = tau
        for key, override in (spec.get("per_class_tau") or {}).items():
            if int(key) == index + 1:
                exponent = float(override)
        boost.append(float(np.power(max(float(value), 1e-12), -exponent)))
    for key, value in (spec.get("extra_boost") or {}).items():
        boost[int(key) - 1] *= float(value)
    return boost


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


REPLAY_POLICIES = ("balanced", "class6_heavy", "class46_heavy")


def _replay_fit_samples(samples: Sequence["FitSample"],
                        policy: str) -> List["FitSample"]:
    """r5：同一总样本数下的逐类重采样（历史回放），不改变训练步数预算。

    与 ``scripts/run_gas_round4_offline.py::replay_rows`` 同语义，逐位复刻：
    - balanced：六类等量；
    - class6_heavy：class6 目标 20%，其余按原比例缩放；
    - class46_heavy：class4+6 目标 34%（对半），其余按原比例缩放。
    只使用已经释放的拟合池标签（因果），不引入任何未来样本。
    """
    if policy not in REPLAY_POLICIES:
        raise ValueError("未知 replay 策略: {}".format(policy))
    by_class: Dict[int, List["FitSample"]] = {label: [] for label in GAS_CLASSES}
    for sample in samples:
        by_class[int(sample.label)].append(sample)
    total = len(samples)
    counts = {label: len(by_class[label]) for label in GAS_CLASSES}
    rng = np.random.default_rng(np.random.SeedSequence([42, 20261112]))
    target: Dict[int, int] = {label: counts[label] for label in GAS_CLASSES}
    if policy == "balanced":
        target = {label: total // 6 for label in GAS_CLASSES}
        target[1] += total - sum(target.values())
    elif policy == "class6_heavy":
        if counts[6] == 0:
            return list(samples)
        want6 = int(round(0.20 * total))
        pool = {label: counts[label] for label in GAS_CLASSES if label != 6}
        pool_total = sum(pool.values())
        keep = total - want6
        scaled = {label: max(1, int(round(keep * pool[label] / pool_total)))
                  for label in pool}
        target = dict(scaled)
        target[6] = total - sum(scaled.values())
    elif policy == "class46_heavy":
        if counts[6] == 0:
            return list(samples)
        want46 = int(round(0.34 * total))
        half = want46 // 2
        target[4] = max(counts[4], half)
        target[6] = max(counts[6], want46 - target[4])
        pool = {label: counts[label] for label in GAS_CLASSES
                if label not in (4, 6)}
        pool_total = sum(pool.values())
        keep = total - target[4] - target[6]
        for label in pool:
            target[label] = max(1, int(round(keep * pool[label] / pool_total)))
        diff = total - sum(target.values())
        target[2] = max(1, target[2] + diff)
    out: List["FitSample"] = []
    for label in GAS_CLASSES:
        rows = by_class[label]
        if not rows:
            continue
        need = target[label]
        picks: List["FitSample"] = []
        while need > 0:
            if need >= len(rows):
                picks.extend(rows)
                need -= len(rows)
            else:
                order = rng.permutation(len(rows))[:need]
                picks.extend(rows[i] for i in order)
                need = 0
        out.extend(picks)
    return out[:total]


def _fit_sample_label_counts(samples: Sequence["FitSample"]) -> Dict[str, int]:
    counts = {str(label): 0 for label in GAS_CLASSES}
    for sample in samples:
        counts[str(int(sample.label))] += 1
    return counts


class GasStreamDriver:
    task_key = "A"
    task_type = "classification"
    unit_label = "batch"
    metric_primary = "macro_f1_fixed6"
    support_unit = "batch"

    def __init__(self, *, config: Mapping[str, Any],
                 baseline_root: Any = None) -> None:
        self.config = dict(config)
        self.repo = _repo_root()
        plan_rel = str((self.config.get("source") or {})
                       .get("plan_config")
                       or "configs/data_splits/gas_e0e2_mlp_full.json")
        self.plan_path = (self.repo / plan_rel).resolve()
        self.plan = json.loads(self.plan_path.read_text(encoding="utf-8"))
        self.baseline_root = Path(baseline_root) if baseline_root else (
            Path(os.environ.get("BASELINE_ROOT", "")) if
            os.environ.get("BASELINE_ROOT") else None)
        self.worker_python = Path(
            (self.config.get("worker_python")
             or os.environ.get("ZHIXUN_WORKER_PYTHON")
             or (self.repo / ".venv-d01" / "Scripts" / "python.exe"))).resolve()
        self._context: Optional[Dict[str, Any]] = None
        self._handles: Dict[str, Dict[str, Any]] = {}
        self._init_payload: Optional[Dict[str, Any]] = None
        self._source: Any = None
        self._gate_rule = dict(self.config.get("gate_rule") or {})
        self._dry_counter = 0

    # ------------------------------------------------------------------
    # 数据源
    # ------------------------------------------------------------------
    def build_source(self, *, config: Mapping[str, Any], data_root: Any,
                     baseline_root: Any) -> Any:
        data_root = Path(data_root) if data_root else Path(
            os.environ.get("ZHIXUN_DATA_ROOT", ""))
        if not str(data_root):
            raise ValueError("气体数据流需要 --data-root / ZHIXUN_DATA_ROOT")
        source = ds_mod.build_event_source(
            "real", self.plan, data_root,
            audit=ds_mod.FileAccessAudit())
        self._source = source
        return source

    def source_checks(self) -> Dict[str, Any]:
        return {"kind": "gas_two_phase_real_source",
                "plan_config": str(self.plan_path),
                "plan_sha256": _sha256_file(self.plan_path),
                "locked_units": list((self.config.get("source") or {})
                                     .get("locked_units") or []),
                "evidence_class": "A_SIMULATED",
                "label_provenance": "A 包原始 .dat 整数标签 1..6"}

    # ------------------------------------------------------------------
    # 模型上下文
    # ------------------------------------------------------------------
    def _official_context(self) -> Dict[str, Any]:
        if self._context is not None:
            return self._context
        self._context = mlp_head_strategy.build_official_context(
            self.repo, self.plan, self.worker_python, use_worker=True)
        return self._context

    def _copy_artifact(self, source_path: Path, target: Path) -> str:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            return _sha256_file(target)
        data = source_path.read_bytes()
        target.write_bytes(data)
        return _sha256_bytes(data)

    def initial_arms(self, *, config: Mapping[str, Any], baseline_root: Any,
                     out_dir: Any) -> Dict[str, ArmModel]:
        context = self._official_context()
        initial_path = Path(context["initial_path"])
        initial_sha = str(context["initial_sha"])
        arms: Dict[str, ArmModel] = {}
        out_dir = Path(out_dir)
        base_digests = {
            "checkpoint_sha256": initial_sha,
            "format": "contest.cpu-mlp.v1",
            "task": "classification",
            "feature_count": len(context["feature_paths"]),
            "classes": list(GAS_CLASSES),
        }
        for arm_id, kind in (("E0", "E0_STATIC_MLP"),
                             ("E2", "E2_FULL_LAYER_TRIGGERED_MLP")):
            target = out_dir / arm_id / "checkpoint.npz"
            sha = self._copy_artifact(initial_path, target)
            if sha != initial_sha:
                raise RuntimeError("初始制品复制失败: {} != {}".format(
                    sha, initial_sha))
            arms[arm_id] = ArmModel(
                arm_id=arm_id, artifact_path=str(target), sha256=sha,
                digests=dict(base_digests),
                meta={"kind": kind, "source": "official_initial_copy",
                      "same_start": True})
        return arms

    def load_model(self, model: ArmModel) -> Any:
        key = str(model.artifact_path)
        if key not in self._handles:
            engine = self._official_context()["engine"]
            self._handles[key] = engine.load(Path(model.artifact_path))
        return self._handles[key]

    def predict(self, *, model: ArmModel, features: Sequence[Sequence[float]],
                sample_ids: Sequence[str], scratch_dir: Any) -> ArmPrediction:
        engine = self._official_context()["engine"]
        handle = self.load_model(model)
        scratch = Path(scratch_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        result = engine.predict(handle, features, scratch_dir=scratch)
        probabilities = result.get("probabilities")
        if probabilities is None:
            raise RuntimeError("官方 MLP 预测缺少 probabilities")
        matrix = np.asarray(probabilities, dtype=np.float64)
        calibration = dict((model.meta or {}).get("predict_calibration") or {})
        applied_calibration = None
        if calibration.get("kind") == "prior_boost":
            boost = np.asarray(calibration["boost"], dtype=np.float64)
            if boost.shape != (len(GAS_CLASSES),) or np.any(boost <= 0):
                raise RuntimeError("候选先验校准向量非法")
            logp = np.log(np.maximum(matrix, 1e-300)) + np.log(boost)[None, :]
            logp = logp - logp.max(axis=1, keepdims=True)
            matrix = np.exp(logp)
            matrix = matrix / matrix.sum(axis=1, keepdims=True)
            applied_calibration = {"kind": "prior_boost",
                                   "tau": calibration.get("tau"),
                                   "per_class_tau": calibration.get("per_class_tau"),
                                   "extra_boost": calibration.get("extra_boost"),
                                   "fit_prior": list(calibration.get("fit_prior") or []),
                                   "boost": [float(v) for v in boost]}
        predictions = result.get("predictions")
        if applied_calibration is not None or predictions is None:
            predictions = list(np.argmax(matrix, axis=1) + 1)
        extra = {"classes": list(GAS_CLASSES)}
        if applied_calibration is not None:
            extra["predict_calibration"] = applied_calibration
        return ArmPrediction(
            task_type="classification",
            values=[int(value) for value in predictions],
            probabilities=[[float(v) for v in row] for row in matrix],
            unit="class",
            extra=extra)

    def artifact_from_candidate(self, candidate: CandidateArtifact) -> ArmModel:
        return ArmModel(arm_id=candidate.candidate_id,
                        artifact_path=candidate.artifact_path,
                        sha256=candidate.sha256,
                        digests=dict(candidate.digests),
                        meta=dict(candidate.meta))

    # ------------------------------------------------------------------
    # 训练
    # ------------------------------------------------------------------
    def train_candidate(self, *, base: ArmModel,
                        fit_samples: Sequence[FitSample],
                        preset: Mapping[str, Any], out_dir: Any,
                        candidate_id: str, round_index: int
                        ) -> CandidateArtifact:
        context = self._official_context()
        engine = context["engine"]
        package = context["package"]
        work_dir = Path(out_dir) / candidate_id
        work_dir.mkdir(parents=True, exist_ok=True)
        if not fit_samples:
            raise ValueError("候选训练缺少获准拟合样本")
        replay_policy = str(preset.get("replay") or "")
        replay_record = None
        if replay_policy:
            base_samples = list(fit_samples)
            fit_samples = _replay_fit_samples(fit_samples, replay_policy)
            if len(fit_samples) != len(base_samples):
                raise RuntimeError("r5 回放改变了总样本数（预算不允许）")
            replay_record = {
                "policy": replay_policy,
                "n_before": len(base_samples),
                "n_after": len(fit_samples),
                "class_counts_before": _fit_sample_label_counts(base_samples),
                "class_counts_after": _fit_sample_label_counts(fit_samples),
                "sample_count_unchanged": True,
                "causal_note": "回放只用本候选拟合池内已获准历史样本；"
                               "总样本数/训练步数预算不变",
            }
        selection = {
            "selected_features": [list(sample.features)
                                  for sample in fit_samples],
            "selected_labels": [int(sample.label) for sample in fit_samples],
            "fit_event_ids": sorted({sample.source_event_id
                                     for sample in fit_samples}),
        }
        candidate_policy = {
            "epochs": int(preset.get("epochs", 5)),
            "learning_rate": float(preset.get("learning_rate", 0.003)),
            "batch_size": int(preset.get("batch_size", 128)),
            "seed": int(preset.get("seed", 42)),
        }
        loss_variant = dict(preset.get("loss_variant") or {})
        for key in ("focal_gamma", "label_smoothing"):
            if preset.get(key) is not None and key not in loss_variant:
                loss_variant[key] = float(preset[key])
        if loss_variant:
            candidate_policy["loss_variant"] = loss_variant
        fit_labels = [int(sample.label) for sample in fit_samples]
        weight_record = None
        weight_spec = preset.get("class_weights")
        if weight_spec:
            vector, weight_record = _normalized_class_weights(
                dict(weight_spec), fit_labels)
            candidate_policy["class_weights"] = weight_record
        calibration_record = None
        calibration_spec = preset.get("predict_calibration")
        if calibration_spec:
            counts = _fit_class_counts(fit_labels)
            total = max(1, sum(counts.values()))
            prior = [counts[str(label)] / total for label in GAS_CLASSES]
            boost = _prior_boost_vector(dict(calibration_spec), prior)
            calibration_record = {
                "kind": "prior_boost",
                "tau": float(calibration_spec.get("tau", 1.0)),
                "per_class_tau": dict(calibration_spec.get("per_class_tau") or {}),
                "extra_boost": dict(calibration_spec.get("extra_boost") or {}),
                "fit_prior": [round(value, 12) for value in prior],
                "boost": [round(value, 12) for value in boost],
                "causal_note": "prior 仅来自本候选拟合池的已获准历史标签",
            }
        result = train_full_layer_candidate(
            parent_path=Path(base.artifact_path), selection=selection,
            candidate_policy=candidate_policy, engine=engine,
            package=package, repo=self.repo, work_dir=work_dir,
            worker_python=self.worker_python, use_worker=True,
            feature_paths=list(context["feature_paths"]),
            classes=list(context["classes"]), m0=context["m0"])
        candidate_path = work_dir / "checkpoint.npz"
        candidate_path.write_bytes(result["candidate_bytes"])
        sha = _sha256_file(candidate_path)
        if sha != result["candidate_sha256"]:
            raise RuntimeError("候选 checkpoint 摘要不一致")
        training = dict(result.get("training") or {})
        digests = {
            "parent_sha256": result["parent_sha256"],
            "tensor_change": result.get("tensor_change"),
            "expected_steps_after": result.get("expected_steps_after"),
        }
        return CandidateArtifact(
            candidate_id=candidate_id, artifact_path=str(candidate_path),
            sha256=sha, steps=int(training.get("steps_after") or 0),
            digests=digests,
            fit_summary={
                "n_fit_samples": len(fit_samples),
                "fit_event_ids": selection["fit_event_ids"],
                "preset_id": preset.get("preset_id"),
                "epochs": candidate_policy["epochs"],
                "learning_rate": candidate_policy["learning_rate"],
                "batch_size": candidate_policy["batch_size"],
                "seed": candidate_policy["seed"],
                "steps_before": training.get("steps_before"),
                "steps_after": training.get("steps_after"),
                "epoch_losses": training.get("epoch_losses"),
                "trainer_environment": result.get("trainer_environment"),
                "loss_mode": training.get("loss_mode", "official_ce"),
                "class_weights": weight_record,
                "loss_variant": loss_variant or None,
                "predict_calibration": calibration_record,
                "replay": replay_record,
            },
            meta={"parent_sha256": result["parent_sha256"],
                  "tensor_change": result.get("tensor_change"),
                  "predict_calibration": calibration_record})

    # ------------------------------------------------------------------
    # 评分
    # ------------------------------------------------------------------
    def score(self, *, prediction: ArmPrediction,
              labels: Sequence[float], set_name: str) -> Dict[str, Any]:
        predicted = [int(value) for value in prediction.values]
        truth = [int(value) for value in labels]
        metrics_obj = gas_metrics.compute_classification_metrics(
            truth, predicted, set_name)
        view = metric_view(metrics_obj)
        c4 = view["classes"]["4"]
        c1 = view["classes"]["1"]
        n = int(view["n_samples"])
        support4 = int(c4["support"])
        predicted4 = int(c4["predicted_support"])
        false_alarm_c4 = ((predicted4 - int(c4["true_positive"]))
                          / (n - support4)) if n > support4 else None
        toluene_to_acetaldehyde = int(view["cm_class4_to_class1"])
        # 混淆矩阵行=真值, 列=预测：class4→class1 为乙醛真值被判乙醇
        cm = view["confusion_matrix"]
        c4_to_c1 = int(cm[3][0])
        c6_to_c4 = int(cm[5][3]) if len(cm) > 5 else 0
        toluene_support = int(view["classes"]["6"]["support"])
        result = dict(view)
        result.update({
            "support_share_c4": (support4 / n) if n else None,
            "precision_c4": float(c4["precision"]),
            "recall_c4": c4["recall"],
            "false_alarm_rate_c4": false_alarm_c4,
            "class1_recall": c1["recall"],
            "class1_precision": float(c1["precision"]),
            "class4_to_class1": c4_to_c1,
            "class6_to_class4": c6_to_c4,
            "class6_to_class4_rate": ((c6_to_c4 / toluene_support)
                                       if toluene_support else None),
            "toluene_support": toluene_support,
            "display": {
                "primary": float(view["macro_f1_fixed6"]),
                "metric": "macro_f1_fixed6",
                "support": n,
                "accuracy": float(view["accuracy"]),
                "class4_precision": float(c4["precision"]),
                "class4_recall": c4["recall"],
                "class4_false_alarm_rate": false_alarm_c4,
                "class1_recall": c1["recall"],
                "class6_to_class4_rate": ((c6_to_c4 / toluene_support)
                                           if toluene_support else None),
                "macro_f1_present_classes": view.get(
                    "macro_f1_present_classes"),
            },
        })
        return result

    def support(self, *, metrics: Mapping[str, Any]) -> Dict[str, Any]:
        display = dict(metrics.get("display") or {})
        return {"n": int(display.get("support")
                         or metrics.get("n_samples") or 0),
                "units": 1, "unit_kind": "batch",
                "n_samples": int(metrics.get("n_samples") or 0),
                "class4_support": int((metrics.get("classes") or {})
                                      .get("4", {}).get("support") or 0),
                "class1_support": int((metrics.get("classes") or {})
                                      .get("1", {}).get("support") or 0)}

    # ------------------------------------------------------------------
    # 前向门控
    # ------------------------------------------------------------------
    def gate(self, *, candidate: Mapping[str, Any],
             incumbent: Mapping[str, Any], static: Mapping[str, Any],
             support: Mapping[str, Any],
             gate_rule: Mapping[str, Any]) -> GateVerdict:
        rule = dict(gate_rule or self._gate_rule)
        n = int((candidate.get("display") or {}).get("support")
                or candidate.get("n_samples") or 0)
        c4 = (candidate.get("classes") or {}).get("4") or {}
        c1 = (candidate.get("classes") or {}).get("1") or {}
        inc_c4 = (incumbent.get("classes") or {}).get("4") or {}
        inc_c1 = (incumbent.get("classes") or {}).get("1") or {}
        delta_macro = float(candidate.get("macro_f1_fixed6", 0.0)) - float(
            incumbent.get("macro_f1_fixed6", 0.0))
        delta_recall4 = (None if c4.get("recall") is None or
                         inc_c4.get("recall") is None else
                         float(c4["recall"]) - float(inc_c4["recall"]))
        delta_recall1 = (None if c1.get("recall") is None or
                         inc_c1.get("recall") is None else
                         float(c1["recall"]) - float(inc_c1["recall"]))
        min_support = int(rule.get("min_support", 100))
        min_support_c4 = int(rule.get("min_support_c4", 20))
        min_support_c1 = int(rule.get("min_support_c1", 20))
        conditions = [
            {"id": "min_support", "actual": n, "threshold": min_support,
             "satisfied": n >= min_support},
            {"id": "class4_support", "actual": int(c4.get("support") or 0),
             "threshold": min_support_c4,
             "satisfied": int(c4.get("support") or 0) >= min_support_c4},
            {"id": "class1_support", "actual": int(c1.get("support") or 0),
             "threshold": min_support_c1,
             "satisfied": int(c1.get("support") or 0) >= min_support_c1},
            {"id": "delta_macro_f1", "actual": delta_macro,
             "threshold": float(rule.get("min_delta_macro_f1", 0.02)),
             "satisfied": delta_macro >= float(
                 rule.get("min_delta_macro_f1", 0.02)) - 1e-9},
            {"id": "delta_recall_class4", "actual": delta_recall4,
             "threshold": float(rule.get("min_delta_class4_recall", 0.05)),
             "satisfied": (delta_recall4 is not None and delta_recall4 >=
                           float(rule.get("min_delta_class4_recall", 0.05))
                           - 1e-9)},
            {"id": "class4_precision", "actual": float(c4.get("precision") or 0.0),
             "threshold": float(rule.get("min_class4_precision", 0.25)),
             "satisfied": float(c4.get("precision") or 0.0) >= float(
                 rule.get("min_class4_precision", 0.25)) - 1e-9},
            {"id": "class1_recall_drop", "actual": delta_recall1,
             "threshold": -float(rule.get("max_class1_recall_drop", 0.10)),
             "satisfied": (delta_recall1 is None or delta_recall1 >=
                           -float(rule.get("max_class1_recall_drop", 0.10))
                           - 1e-9)},
        ]
        failed = [item for item in conditions if not item["satisfied"]]
        if not failed:
            return GateVerdict(decision="PASS", reason_code="GATE_PASS",
                               detail={"conditions": conditions,
                                       "delta_macro_f1": delta_macro,
                                       "delta_recall_class4": delta_recall4})
        return GateVerdict(decision="REJECT",
                           reason_code="GATE_FAILED:{}".format(
                               failed[0]["id"]),
                           detail={"conditions": conditions,
                                   "failed": [item["id"] for item in failed]})

    # ------------------------------------------------------------------
    # 触发规则
    # ------------------------------------------------------------------
    def trigger(self, *, event: StreamEvent,
                arm_metrics: Mapping[str, Any],
                static_metrics: Mapping[str, Any],
                history: Sequence[Mapping[str, Any]],
                trigger_rule: Mapping[str, Any]) -> DecisionRecord:
        rule = dict(trigger_rule or {})
        # r5 预注册扩展：机会时点调度（trigger_rule.r5_schedule）。
        # 只在配置显式登记 train_on_scored_events 时启用；未登记时语义与 r1/r2/r4
        # 完全一致（r5 用同预算配对 P0 对照验证）。历史里已包含当前事件（先评分再决策），
        # 因此 scored == 当前事件序号。
        schedule = dict(rule.get("r5_schedule") or {})
        train_on = [int(value) for value in
                    schedule.get("train_on_scored_events") or []]
        scored_events = len([item for item in history
                             if item.get("judgeable")])
        first_preset = ((self.config.get("fit_rule") or {}).get("presets")
                        or [{}])[0].get("preset_id")
        if train_on and scored_events in train_on:
            return DecisionRecord(
                decision="TRAIN", source="RULE",
                reason="预注册机会时点触发：第 {} 个已评分事件后训练"
                       "（r5_schedule.train_on_scored_events={}）".format(
                           scored_events, train_on),
                preset_id=first_preset,
                reason_code="SCHEDULED_TRAINING")
        display = dict(arm_metrics.get("display") or {})
        flat = {
            "macro_f1_fixed6": float(arm_metrics.get("macro_f1_fixed6")
                                     or display.get("primary") or 0.0),
            "recall_c4": arm_metrics.get("recall_c4"),
            "precision_c1": arm_metrics.get("class1_precision"),
            "class4_false_alarm_rate": arm_metrics.get(
                "false_alarm_rate_c4"),
            "class4_support": int(((arm_metrics.get("classes") or {})
                                   .get("4") or {}).get("support") or 0),
            "class1_support": int(((arm_metrics.get("classes") or {})
                                   .get("1") or {}).get("support") or 0),
        }
        clauses: List[Dict[str, Any]] = []
        for spec in rule.get("clauses") or []:
            metric = str(spec.get("metric"))
            value = flat.get(metric)
            if metric == "recall_c4":
                value = (arm_metrics.get("classes") or {}).get("4", {}).get(
                    "recall")
            elif metric == "precision_c1":
                value = ((arm_metrics.get("classes") or {}).get("1") or {}
                         ).get("precision")
            if metric == "class4_false_alarm_rate":
                value = arm_metrics.get("false_alarm_rate_c4")
            threshold = float(spec.get("value", 0.0))
            min_support = int(spec.get("min_support") or 0)
            support = flat.get("class4_support") if metric == "recall_c4" \
                else flat.get("class1_support")
            if metric not in ("recall_c4", "precision_c1"):
                support = int(display.get("support") or 0)
            satisfied = value is not None and (
                float(value) <= threshold + 1e-9
                if str(spec.get("op") or "<=") == "<=" else
                float(value) >= threshold - 1e-9)
            if min_support and int(support or 0) < min_support:
                satisfied = False
            clauses.append({"id": str(spec.get("id")), "metric": metric,
                            "actual": None if value is None else float(value),
                            "threshold": threshold,
                            "support": int(support or 0),
                            "min_support": min_support,
                            "satisfied": bool(satisfied)})
        hits = [item for item in clauses if item["satisfied"]]
        min_events = int(rule.get("min_scored_events_before_train", 1))
        scored = len([item for item in history if item.get("judgeable")])
        if scored < min_events:
            return DecisionRecord(decision="KEEP", source="RULE",
                                  reason="已评分事件数 {} < {}".format(
                                      scored, min_events),
                                  reason_code="NOT_ENOUGH_EVENTS")
        if not hits:
            return DecisionRecord(
                decision="KEEP", source="RULE",
                reason="触发条件均未命中: {}".format(
                    [item["id"] for item in clauses]),
                reason_code="NO_TRIGGER")
        return DecisionRecord(
            decision="TRAIN", source="RULE",
            reason="命中触发条件: {}".format([item["id"] for item in hits]),
            preset_id=((self.config.get("fit_rule") or {}).get("presets")
                       or [{}])[0].get("preset_id"),
            reason_code="TRIGGERED")

    # ------------------------------------------------------------------
    # 晋升后监测与回滚参考
    # ------------------------------------------------------------------
    def monitor(self, *, arm: Mapping[str, Any],
                event_metrics: Mapping[str, Any],
                reference: Optional[Mapping[str, Any]],
                monitoring_rule: Mapping[str, Any]) -> Dict[str, Any]:
        rule = dict(monitoring_rule or {})
        display = dict(event_metrics.get("display") or {})
        static = dict((reference or {}).get("static_current") or {})
        static_display = dict(static.get("display") or {})
        n = int(display.get("support") or 0)
        min_support = int(rule.get("min_support", 100))
        if n < min_support:
            return {"verdict": "DEFER", "alerts": [],
                    "detail": {"reason": "支持数 {} < {}".format(
                        n, min_support), "support": n}}
        alerts: List[Dict[str, Any]] = []
        precision4 = display.get("class4_precision")
        fpr4 = display.get("class4_false_alarm_rate")
        class1 = display.get("class1_recall")
        static_class1 = static_display.get("class1_recall")
        macro = display.get("primary")
        static_macro = static_display.get("primary")
        if precision4 is not None and precision4 < 0.25:
            alerts.append({"metric": "precision_c4", "value": precision4,
                           "threshold": 0.25, "op": "<"})
        if fpr4 is not None and fpr4 > 0.10:
            alerts.append({"metric": "false_alarm_rate_c4", "value": fpr4,
                           "threshold": 0.10, "op": ">"})
        if class1 is not None and static_class1 is not None and \
                float(static_class1) - float(class1) > 0.10:
            alerts.append({"metric": "class1_recall_drop",
                           "value": float(static_class1) - float(class1),
                           "threshold": 0.10, "op": ">"})
        if macro is not None and static_macro is not None and \
                float(static_macro) - float(macro) > 0.02:
            alerts.append({"metric": "macro_f1_below_static",
                           "value": float(static_macro) - float(macro),
                           "threshold": 0.02, "op": ">"})
        return {"verdict": "ALERT" if alerts else "OK", "alerts": alerts,
                "detail": {"support": n, "macro_f1": macro,
                           "static_macro_f1": static_macro,
                           "precision_c4": precision4,
                           "false_alarm_rate_c4": fpr4,
                           "class1_recall": class1}}

    def rollback_reference(self, *, event_metrics: Mapping[str, Any],
                           static_metrics: Mapping[str, Any],
                           previous_stable: Optional[Mapping[str, Any]]
                           ) -> Dict[str, Any]:
        display = dict(event_metrics.get("display") or {})
        static_display = dict(static_metrics.get("display") or {})
        reference = dict(previous_stable or {})
        pre = dict(reference.get("static_same_batch") or {})
        pre_display = dict(pre.get("display") or {})
        macro = display.get("primary")
        static_macro = static_display.get("primary")
        pre_macro = pre_display.get("primary")
        baseline = None
        for value in (static_macro, pre_macro):
            if value is not None:
                baseline = float(value) if baseline is None else max(
                    baseline, float(value))
        if macro is None or baseline is None:
            return {"trigger": False,
                    "conditions": {"reason": "macro_f1 不可判"}}
        trigger = float(macro) < baseline - 0.02
        return {"trigger": trigger,
                "conditions": {"macro_f1": float(macro),
                               "reference_macro_f1": baseline,
                               "threshold": baseline - 0.02}}

    # ------------------------------------------------------------------
    # 拟合样本
    # ------------------------------------------------------------------
    def _load_init_payload(self, init_fit: Mapping[str, Any]) -> Dict[str, Any]:
        if self._init_payload is not None:
            return self._init_payload
        path = init_fit.get("payload_path")
        if path and Path(path).is_file():
            self._init_payload = json.loads(Path(path).read_text(
                encoding="utf-8"))
        else:
            raise RuntimeError("缺少 init_fit 载荷路径，无法构造拟合样本")
        return self._init_payload

    def build_fit_samples(self, *, init_fit: Mapping[str, Any],
                          released: Mapping[str, Mapping[str, Any]],
                          fit_rule: Mapping[str, Any]) -> List[FitSample]:
        payload = self._load_init_payload(init_fit)
        samples: List[FitSample] = []
        max_samples = int(fit_rule.get("max_samples", 8000))
        for item in payload.get("init_fit") or []:
            samples.append(FitSample(
                sample_id=str(item["sample_id"]),
                features=[float(v) for v in item["features"]],
                label=float(item["label"]),
                source_event_id="init_fit"))
        for event_id in sorted(released):
            row = released[event_id]
            for sample_id, features, label in zip(
                    row["sample_ids"], row["features"], row["labels"]):
                samples.append(FitSample(
                    sample_id=str(sample_id),
                    features=[float(v) for v in features],
                    label=float(label), source_event_id=str(event_id)))
        if max_samples > 0 and len(samples) > max_samples:
            # 确定性截断：按 sample_id sha256 排序，保留覆盖全部类别的分层配额
            import hashlib

            def rank(sample: FitSample) -> str:
                return hashlib.sha256(
                    "zxe-gas-fit:{}".format(sample.sample_id).encode(
                        "utf-8")).hexdigest()

            by_class: Dict[int, List[FitSample]] = {}
            for sample in samples:
                by_class.setdefault(int(sample.label), []).append(sample)
            per_class = max(1, max_samples // max(1, len(by_class)))
            selected: List[FitSample] = []
            for label in sorted(by_class):
                rows = sorted(by_class[label], key=rank)[:per_class]
                selected.extend(rows)
            samples = selected[:max_samples]
        return samples

    # ------------------------------------------------------------------
    # 诊断（只含聚合证据）
    # ------------------------------------------------------------------
    def diagnose(self, *, event: StreamEvent, metrics: Mapping[str, Any],
                 history: Sequence[Mapping[str, Any]],
                 features_digest: Mapping[str, Any],
                 features: Optional[Sequence[Sequence[float]]] = None
                 ) -> Dict[str, Any]:
        scores = dict(metrics or {})
        e0 = dict(scores.get("E0") or {})
        e2 = dict(scores.get("E2") or {})
        cand = dict(scores.get("candidate") or {})
        display = dict(e2.get("display") or {})
        static_display = dict(e0.get("display") or {})
        evidence_ids = [
            "ev-{}-perf.macro_f1".format(event.event_id),
            "ev-{}-perf.class_support".format(event.event_id),
            "ev-{}-perf.class4_metrics".format(event.event_id),
            "ev-{}-perf.class1_metrics".format(event.event_id),
            "ev-{}-perf.confusion_pairs".format(event.event_id),
            "ev-{}-trigger.hint".format(event.event_id),
        ]
        drift_summary: Dict[str, Any] = {}
        if features:
            matrix = np.asarray(features, dtype=np.float64)
            row_mean = matrix.mean(axis=1)
            drift_summary = {
                "n_rows": int(matrix.shape[0]),
                "mean_row": round(float(row_mean.mean()), 6),
                "std_row": round(float(row_mean.std()), 6),
                "feature_abs_mean": round(float(np.abs(matrix).mean()), 6),
            }
            evidence_ids.append("ev-{}-drift.input_summary".format(
                event.event_id))
        observed = {
            "macro_f1": display.get("primary"),
            "static_macro_f1": static_display.get("primary"),
            "delta_macro_f1": (
                None if display.get("primary") is None or
                static_display.get("primary") is None else
                float(display["primary"]) - float(static_display["primary"])),
            "accuracy": display.get("accuracy"),
            "class4_precision": display.get("class4_precision"),
            "class4_recall": display.get("class4_recall"),
            "class4_false_alarm_rate": display.get("class4_false_alarm_rate"),
            "class1_recall": display.get("class1_recall"),
            "class6_to_class4_rate": display.get("class6_to_class4_rate"),
            "support": display.get("support"),
            "candidate_macro_f1": (cand.get("display") or {}).get("primary"),
        }
        return {
            "schema": "zxe-live-diagnosis/1.0",
            "task_key": self.task_key,
            "event_id": event.event_id,
            "unit_id": event.unit_id,
            "input_drift": drift_summary,
            "performance": observed,
            "class_support": {
                str(label): int(((e2.get("classes") or {}).get(str(label))
                                 or {}).get("support") or 0)
                for label in GAS_CLASSES},
            "evidence_ids": evidence_ids,
            "trigger_hint": {
                "macro_f1_delta": observed["delta_macro_f1"],
                "class4_false_alarm_rate": observed[
                    "class4_false_alarm_rate"],
                "class1_recall": observed["class1_recall"]},
            "history_summary": {
                "n_events": len(history),
                "macro_f1_series": [
                    {"event_id": item.get("event_id"),
                     "E0": ((item.get("scores") or {}).get("E0") or {})
                     .get("macro_f1_fixed6"),
                     "E2": ((item.get("scores") or {}).get("E2") or {})
                     .get("macro_f1_fixed6")}
                    for item in history]},
            "data_quality": {
                "judgeable": bool(features_digest),
                "label_access": "封存核验后释放",
                "raw_labels_in_payload": False},
        }

    # ------------------------------------------------------------------
    # 汇总与判定
    # ------------------------------------------------------------------
    def aggregate(self, *, per_event: Sequence[Mapping[str, Any]],
                  baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        rows = [item for item in per_event
                if item.get("judgeable") and (item.get("scores") or {})]
        e0_values = [float(item["scores"]["E0"]["macro_f1_fixed6"])
                     for item in rows]
        e2_values = [float(item["scores"]["E2"]["macro_f1_fixed6"])
                     for item in rows]
        deltas = [e2 - e0 for e0, e2 in zip(e0_values, e2_values)]
        per_event_delta = [
            {"event_id": item.get("event_id"),
             "E0": e0, "E2": e2, "delta": e2 - e0}
            for item, e0, e2 in zip(rows, e0_values, e2_values)]
        worst_static = min(e0_values) if e0_values else None
        worst_live = min(e2_values) if e2_values else None
        return {
            "n_events": len(rows),
            "E0_mean_macro_f1": (sum(e0_values) / len(e0_values)
                                 if e0_values else None),
            "E2_mean_macro_f1": (sum(e2_values) / len(e2_values)
                                 if e2_values else None),
            "mean_delta": (sum(deltas) / len(deltas) if deltas else None),
            "worst_batch_E0": worst_static,
            "worst_batch_E2": worst_live,
            "per_event_delta": per_event_delta,
            "n_events_improved_0.02": len([d for d in deltas if d >= 0.02]),
            "n_events_degraded_0.02": len([d for d in deltas if d <= -0.02]),
            "judged_class4_precision": [
                {"event_id": item.get("event_id"),
                 "precision_c4": (item.get("scores") or {}).get(
                     "E2", {}).get("precision_c4"),
                 "false_alarm_rate_c4": (item.get("scores") or {}).get(
                     "E2", {}).get("false_alarm_rate_c4")}
                for item in rows],
        }

    def verdict(self, *, per_event: Sequence[Mapping[str, Any]],
                aggregation: Mapping[str, Any],
                baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        agg = dict(aggregation or {})
        claim = dict(baseline_claim or {})
        n = int(agg.get("n_events") or 0)
        if n == 0:
            return {"status": "INSUFFICIENT",
                    "detail": {"reason": "没有可判定的评分事件"}}
        e0_mean = agg.get("E0_mean_macro_f1")
        e2_mean = agg.get("E2_mean_macro_f1")
        mean_delta = agg.get("mean_delta")
        worst_delta = ((agg.get("worst_batch_E2") - agg.get("worst_batch_E0"))
                       if agg.get("worst_batch_E0") is not None and
                       agg.get("worst_batch_E2") is not None else None)
        detail = {"n_events": n, "E0_mean_macro_f1": e0_mean,
                  "E2_mean_macro_f1": e2_mean, "mean_delta": mean_delta,
                  "worst_batch_delta": worst_delta,
                  "improved_events": agg.get("n_events_improved_0.02"),
                  "degraded_events": agg.get("n_events_degraded_0.02")}
        if mean_delta is None:
            return {"status": "INSUFFICIENT", "detail": detail}
        improve_rule = float(((claim.get("improve") or {}).get("min_mean_delta"))
                             or 0.02)
        maintain_rule = float(((claim.get("maintain") or {})
                               .get("min_mean_delta")) or -0.005)
        worst_guard = -0.02
        if (float(mean_delta) >= improve_rule and
                int(agg.get("n_events_improved_0.02") or 0) >= 2 and
                (worst_delta is None or float(worst_delta) >= worst_guard)):
            return {"status": "IMPROVE", "detail": detail}
        if (float(mean_delta) >= maintain_rule and
                (worst_delta is None or float(worst_delta) >= worst_guard)):
            return {"status": "MAINTAIN", "detail": detail}
        if float(mean_delta) < -0.02:
            return {"status": "REGRESS", "detail": detail}
        return {"status": "INSUFFICIENT", "detail": detail}
