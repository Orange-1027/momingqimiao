"""轴承（B）/ 发动机（C）的 live drift-stream 驱动。

实现 ``zhixun_engine.harness.live_stream.TaskDriver``。模型操作复用已验收的官方
checkpoint 接续链：隔离 worker（.venv-d01，numpy 1.26.4）执行官方 predict/train
作业；E0/E2 各自独立复制初始制品（字节相同），候选只从当前现役制品接续。

指标口径（D0-3 已登记，非官方评分规则）：
- 主指标 RMSE（轴承分钟 / 发动机循环）；
- 次级 MAE、高估率（e=pred-truth, e>0 高估）、正误差 P95、逐设备/整机最差组；
- 门控/监测/回滚阈值来自 configs/drift/{bearing,engine}_stream_r1.json。
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from zhixun_engine.core.task_contract import sha256_bytes, sha256_json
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
from zhixun_engine.tasks import regression_stream_source as srcmod
from zhixun_engine.tasks.regression_stream_source import (
    BEARING_PACKAGE_ID,
    ENGINE_PACKAGE_ID,
    BearingLiveSource,
    EngineLiveSource,
    flatten_feature_paths,
)

WORKER_MODULE = "zhixun_engine.tasks.d0_baseline.worker"


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _set_path(inputs: Dict[str, Any], path: Sequence[Sequence[Any]],
              value: float) -> None:
    node: Any = inputs
    for position, (kind, item) in enumerate(path):
        last = position == len(path) - 1
        next_kind = path[position + 1][0] if not last else None
        if kind == "key":
            if not isinstance(node, dict):
                raise ValueError("key 路径要求 dict 节点: {}".format(path))
            if last:
                node[item] = float(value)
            else:
                if item not in node or node[item] is None:
                    node[item] = [] if next_kind == "index" else {}
                node = node[item]
        elif kind == "index":
            if not isinstance(node, list):
                raise ValueError("index 路径要求 list 节点: {}".format(path))
            index = int(item)
            while len(node) <= index:
                node.append(None)
            if last:
                node[index] = float(value)
            else:
                if node[index] is None:
                    node[index] = [] if next_kind == "index" else {}
                node = node[index]
        else:
            raise ValueError("未知路径段: {}".format(kind))


def build_inputs(feature_paths: Sequence[str],
                 vector: Sequence[float]) -> Dict[str, Any]:
    """按官方 feature_paths 把扁平特征还原成官方 inputs 结构。"""

    inputs: Dict[str, Any] = {}
    for spec, value in zip(feature_paths, vector):
        _set_path(inputs, json.loads(spec), float(value))
    return inputs


def _import_hook_module(module_name: Any) -> Any:
    """导入预注册的预设扩展模块；未配置返回 None，配置但不可导入则抛错。"""

    if not module_name:
        return None
    import importlib

    name = str(module_name)
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(
            "预注册扩展模块不可导入: {} ({})".format(name, exc)) from exc


class _RegressionStreamDriverBase:
    task_key = ""
    task_type = "regression"
    unit_label = ""
    metric_primary = "rmse"
    support_unit = ""
    package_id = ""
    package_module: Any = None
    source_class: Any = None

    def __init__(self, *, config: Mapping[str, Any],
                 baseline_root: Any = None) -> None:
        self.config = dict(config)
        self.repo = _repo_root()
        self.baseline_root = Path(baseline_root) if baseline_root else Path(
            os.environ.get("BASELINE_ROOT", ""))
        self.worker_python = Path(
            (self.config.get("worker_python")
             or os.environ.get("ZHIXUN_WORKER_PYTHON")
             or (self.repo / ".venv-d01" / "Scripts" / "python.exe"))).resolve()
        self._facts: Optional[Dict[str, Any]] = None
        self._source: Any = None
        self._work_root: Optional[Path] = None
        self._train_label_provenance: Optional[Path] = None

    # -- 子类钩子 ------------------------------------------------------
    def _package_dir(self) -> Path:
        pkg = self.baseline_root / self.package_id
        return pkg if pkg.is_dir() else self.baseline_root

    def _worker_evidence_dir(self) -> Path:
        if self._work_root is None:
            self._work_root = Path(self.config.get("_work_root")
                                   or "outputs/experiments/d4-stream/_work")
        return self._work_root

    def facts(self) -> Dict[str, Any]:
        if self._facts is None:
            bundle = self.package_module.verify_package(
                zip_dir=self.baseline_root, baseline_root=self._package_dir())
            self._facts = bundle["facts"]
        return self._facts

    def group_of(self, sample_id: str) -> str:
        raise NotImplementedError

    # -- 数据源 --------------------------------------------------------
    def build_source(self, *, config: Mapping[str, Any], data_root: Any,
                     baseline_root: Any) -> Any:
        self._source = self.source_class(
            baseline_root=baseline_root or self.baseline_root,
            data_root=data_root or os.environ.get("ZHIXUN_DATA_ROOT"))
        return self._source

    def source_checks(self) -> Dict[str, Any]:
        facts = self.facts()
        return {
            "kind": "{}_two_phase".format(self.task_key),
            "package_id": facts["package_id"],
            "checkpoint": facts["checkpoint"],
            "train_rows": facts["train"]["rows"],
            "validation_rows": facts["validation"]["rows"],
            "feature_count": facts["feature_count"],
            "batch_size": facts["batch_size"],
            "steps": facts["steps"],
            "epochs": facts["epochs"],
            "seed": facts["seed"],
            "evidence_class": "A_SIMULATED",
        }

    # -- 模型 ----------------------------------------------------------
    def initial_arms(self, *, config: Mapping[str, Any], baseline_root: Any,
                     out_dir: Any) -> Dict[str, ArmModel]:
        facts = self.facts()
        source_path = Path(facts["checkpoint"]["path"])
        initial_sha = self.package_module.normalize_digest(
            facts["checkpoint"]["sha256"])
        out_dir = Path(out_dir)
        arms: Dict[str, ArmModel] = {}
        for arm_id, kind in (("E0", "E0_STATIC_OFFICIAL"),
                             ("E2", "E2_ADAPTIVE_CONTINUATION")):
            target = out_dir / arm_id / "checkpoint.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                target.write_bytes(source_path.read_bytes())
            sha = _sha256_file(target)
            if sha != initial_sha:
                raise RuntimeError("初始制品复制失败: {} != {}".format(
                    sha, initial_sha))
            arms[arm_id] = ArmModel(
                arm_id=arm_id, artifact_path=str(target), sha256=sha,
                digests={"checkpoint_sha256": sha,
                         "format": "contest.cpu-mlp.v1",
                         "feature_count": facts["feature_count"]},
                meta={"kind": kind, "same_start": True,
                      "steps": int(facts["steps"]),
                      "epochs": int(facts["epochs"])})
        return arms

    def load_model(self, model: ArmModel) -> Any:
        return {"path": model.artifact_path, "sha256": model.sha256,
                "steps": int(model.meta.get("steps") or 0),
                "epochs": int(model.meta.get("epochs") or 0)}

    def _write_requests(self, path: Path,
                        sample_ids: Sequence[str],
                        features: Sequence[Sequence[float]]) -> int:
        facts = self.facts()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for sample_id, vector in zip(sample_ids, features):
                record = {"task": self.task_type,
                          "inputs": build_inputs(facts["feature_paths"], vector)}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return len(sample_ids)

    def predict(self, *, model: ArmModel, features: Sequence[Sequence[float]],
                sample_ids: Sequence[str], scratch_dir: Any) -> ArmPrediction:
        custom = self._custom_predict(
            model=model, features=features, sample_ids=sample_ids,
            scratch_dir=scratch_dir)
        if custom is not None:
            return custom
        return self._official_predict(
            model=model, features=features, sample_ids=sample_ids,
            scratch_dir=scratch_dir)

    def _official_predict(self, *, model: ArmModel,
                          features: Sequence[Sequence[float]],
                          sample_ids: Sequence[str],
                          scratch_dir: Any) -> ArmPrediction:
        """官方 worker 预测（供扩展预测钩子取基准 MLP 输出）。"""

        facts = self.facts()
        scratch = Path(scratch_dir)
        scratch.mkdir(parents=True, exist_ok=True)
        requests_path = scratch / "requests.jsonl"
        rows = self._write_requests(requests_path, sample_ids, features)
        predictions_path = scratch / "predictions.raw.jsonl"
        report_path = scratch / "predict_report.json"
        job_path = scratch / "predict_job.json"
        handle = self.load_model(model)
        job = self.package_module.build_predict_job(
            facts=facts, checkpoint_path=Path(handle["path"]),
            checkpoint_sha256=handle["sha256"],
            requests_path=requests_path, predictions_out=predictions_path,
            report_path=report_path, request_rows=rows,
            steps=int(handle["steps"]), epochs=int(handle["epochs"]),
            label="live-{}".format(model.arm_id))
        self.package_module.write_json(job_path, job)
        run = self.package_module.run_isolated_worker(
            self.worker_python, "predict", job_path,
            evidence_dir=scratch, label="live-predict", timeout=1800.0)
        if run.get("returncode") not in (0, None):
            raise RuntimeError("predict worker failed: {}".format(
                run.get("stderr_tail")))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "OK":
            raise RuntimeError("predict worker reported {}: {}".format(
                report.get("status"), report.get("error")))
        raw_rows = self.package_module.read_jsonl(predictions_path)
        if len(raw_rows) != rows:
            raise RuntimeError("预测行数不一致")
        sealed = self.package_module.seal_predictions(list(sample_ids), raw_rows)
        values: List[float] = []
        for row in sealed:
            outputs = row.get("outputs") or {}
            values.append(float(outputs["value"]))
        return ArmPrediction(task_type="regression", values=values,
                             unit=self.unit_label,
                             extra={"rows": rows,
                                    "sample_ids": [str(item) for item in sample_ids]})

    def artifact_from_candidate(self, candidate: CandidateArtifact) -> ArmModel:
        return ArmModel(arm_id=candidate.candidate_id,
                        artifact_path=candidate.artifact_path,
                        sha256=candidate.sha256,
                        digests=dict(candidate.digests),
                        meta=dict(candidate.meta))

    # -- 预设扩展钩子（第四轮；未配置时零行为变化） --------------------
    def _custom_train_candidate(self, *, base: ArmModel,
                                fit_samples: Sequence[FitSample],
                                preset: Mapping[str, Any], out_dir: Any,
                                candidate_id: str, round_index: int
                                ) -> Optional[CandidateArtifact]:
        """任务专用候选训练钩子（可选，预注册）。

        约定：``preset.custom_trainer_module``（或
        ``fit_rule.custom_trainer_module``）指向可导入模块 ``<module>``，
        模块实现 ``train_candidate(driver, **kwargs) -> CandidateArtifact``。
        未配置或模块无该函数 → 返回 None → 走官方 worker 全层续训（零行为变化）。
        配置了模块但导入/执行失败 → 抛错（候选记为 CANDIDATE_FAILED，运行继续）。
        """
        module_name = (preset.get("custom_trainer_module")
                       or (self.config.get("fit_rule") or {})
                       .get("custom_trainer_module"))
        module = _import_hook_module(module_name)
        hook = getattr(module, "train_candidate", None) if module else None
        if hook is None:
            return None
        return hook(self, base=base, fit_samples=fit_samples,
                    preset=preset, out_dir=out_dir,
                    candidate_id=candidate_id, round_index=round_index)

    def _custom_predict(self, *, model: ArmModel,
                        features: Sequence[Sequence[float]],
                        sample_ids: Sequence[str], scratch_dir: Any
                        ) -> Optional[ArmPrediction]:
        """制品级预测钩子（可选，预注册）。

        约定：候选 ``meta.custom_predictor_module`` 指向可导入模块，
        模块实现 ``predict(driver, **kwargs) -> ArmPrediction``。E0 与普通
        官方制品 meta 无该字段 → 返回 None → 官方 worker 预测（零行为变化）。
        """
        module_name = dict(model.meta or {}).get("custom_predictor_module")
        module = _import_hook_module(module_name)
        hook = getattr(module, "predict", None) if module else None
        if hook is None:
            return None
        return hook(self, model=model, features=features,
                    sample_ids=sample_ids, scratch_dir=scratch_dir)

    def _custom_gate(self, *, candidate: Mapping[str, Any],
                     incumbent: Mapping[str, Any], static: Mapping[str, Any],
                     support: Mapping[str, Any],
                     gate_rule: Mapping[str, Any]
                     ) -> Optional[GateVerdict]:
        """任务专用门控钩子（可选，预注册替代证据）。

        约定：``gate_rule.custom_gate_module`` 指向可导入模块，模块实现
        ``gate(driver, **kwargs) -> Optional[GateVerdict]``；返回 GateVerdict
        即采用，返回 None 走默认门控逻辑（零行为变化）。
        """
        module_name = dict(gate_rule or {}).get("custom_gate_module")
        module = _import_hook_module(module_name)
        hook = getattr(module, "gate", None) if module else None
        if hook is None:
            return None
        return hook(self, candidate=candidate, incumbent=incumbent,
                    static=static, support=support,
                    gate_rule=dict(gate_rule or {}))

    # -- 训练 ----------------------------------------------------------
    def _fit_records(self, fit_samples: Sequence[FitSample]) -> List[Dict[str, Any]]:
        facts = self.facts()
        records: List[Dict[str, Any]] = []
        for sample in fit_samples:
            records.append({
                "id": str(sample.sample_id),
                "inputs": build_inputs(facts["feature_paths"],
                                       list(sample.features)),
                "answer": float(sample.label),
            })
        return records

    def _write_jsonl(self, path: Path, rows: Sequence[Mapping[str, Any]]) -> int:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(rows)

    def _validation_records(self) -> List[Dict[str, Any]]:
        payload_path = getattr(self, "_init_payload_path", None)
        if not payload_path or not Path(payload_path).is_file():
            return []
        payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
        validation = list(payload.get("validation") or [])
        facts = self.facts()
        records: List[Dict[str, Any]] = []
        for item in validation:
            records.append({
                "id": str(item["sample_id"]),
                "inputs": build_inputs(facts["feature_paths"],
                                       list(item["features"])),
                "answer": float(item["label"]),
            })
        return records

    def train_candidate(self, *, base: ArmModel,
                        fit_samples: Sequence[FitSample],
                        preset: Mapping[str, Any], out_dir: Any,
                        candidate_id: str, round_index: int
                        ) -> CandidateArtifact:
        custom = self._custom_train_candidate(
            base=base, fit_samples=fit_samples, preset=preset,
            out_dir=out_dir, candidate_id=candidate_id,
            round_index=round_index)
        if custom is not None:
            return custom
        facts = dict(self.facts())
        work = Path(out_dir) / candidate_id
        work.mkdir(parents=True, exist_ok=True)
        train_rows = self._fit_records(fit_samples)
        if not train_rows:
            raise ValueError("候选训练缺少获准拟合样本")
        validation_rows = self._validation_records()
        train_path = work / "fit.train.jsonl"
        validation_path = work / "fit.validation.jsonl"
        rows = self._write_jsonl(train_path, train_rows)
        vrows = self._write_jsonl(validation_path, validation_rows)
        facts = dict(facts)
        facts["train"] = {"path": str(train_path),
                          "sha256": "sha256:" + _sha256_file(train_path),
                          "rows": rows}
        facts["validation"] = {
            "path": str(validation_path),
            "sha256": "sha256:" + _sha256_file(validation_path),
            "rows": vrows}
        facts["checkpoint"] = {"path": base.artifact_path,
                               "sha256": "sha256:" + base.sha256}
        facts["steps"] = int(base.meta.get("steps")
                             or facts["steps"])
        facts["epochs"] = int(base.meta.get("epochs")
                              or facts["epochs"])
        output = work / "model"
        report_path = work / "train_report.json"
        job_path = work / "train_job.json"
        label_provenance_path = self._label_provenance_path(work)
        epochs = int(preset.get("epochs", 1))
        learning_rate = float(preset.get("learning_rate", 0.0003))
        if self.task_key == "B":
            job = self.package_module.build_train_job(
                facts=facts, learning_rate=learning_rate, epochs=epochs,
                output=output, stage_id="live-{}".format(candidate_id),
                label_provenance_path=label_provenance_path,
                report_path=report_path)
        else:
            job = self.package_module.build_train_job(
                facts=facts, learning_rate=learning_rate, epochs=epochs,
                output=output, stage_id="live-{}".format(candidate_id),
                report_path=report_path)
        self.package_module.write_json(job_path, job)
        run = self.package_module.run_isolated_worker(
            self.worker_python, "train", job_path,
            evidence_dir=work, label="live-train", timeout=2400.0)
        if run.get("returncode") not in (0, None):
            raise RuntimeError("train worker failed: {}".format(
                run.get("stderr_tail")))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "OK":
            raise RuntimeError("train worker reported {}: {}".format(
                report.get("status"), report.get("error")))
        candidate_checkpoint = output / "checkpoint.npz"
        if not candidate_checkpoint.is_file():
            raise RuntimeError("候选 checkpoint 缺失: {}".format(
                candidate_checkpoint))
        sha = _sha256_file(candidate_checkpoint)
        candidate_sha = report.get("checkpoint_sha256") or sha
        if sha != candidate_sha:
            raise RuntimeError("候选 checkpoint 摘要与 worker 报告不一致")
        inner = dict(report.get("report") or {})
        meta_steps = int(inner.get("final_steps")
                         or report.get("final_steps") or 0)
        meta_epochs = int(inner.get("final_epochs")
                          or report.get("final_epochs") or 0)
        return CandidateArtifact(
            candidate_id=candidate_id,
            artifact_path=str(candidate_checkpoint), sha256=sha,
            steps=meta_steps,
            digests={"parent_sha256": base.sha256,
                     "trainer": "official_worker_venv_d01"},
            fit_summary={
                "n_fit_samples": rows, "n_validation_rows": vrows,
                "fit_event_ids": sorted({sample.source_event_id
                                         for sample in fit_samples}),
                "preset_id": preset.get("preset_id"),
                "epochs": epochs, "learning_rate": learning_rate,
                "steps_before": int(facts["steps"]),
                "steps_after": meta_steps,
                "epochs_after": meta_epochs,
                "training_seconds": report.get("training_seconds"),
                "worker_report": str(report_path),
                "worker_wall_seconds": run.get("wall_seconds"),
                "worker_peak_rss_mb": run.get("peak_rss_mb")},
            meta={"steps": meta_steps, "epochs": meta_epochs,
                  "parent_sha256": base.sha256})

    def _label_provenance_path(self, work_dir: Path) -> Optional[Path]:
        if self.task_key != "B":
            return None
        path = Path(work_dir) / "label_provenance_bearing_live.json"
        payload = dict(self.package_module.LABEL_PROVENANCE)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2)
                        + "\n", encoding="utf-8")
        return path

    # -- 评分 ----------------------------------------------------------
    def _score_overall(self, *, prediction: ArmPrediction,
                       labels: Sequence[float], set_name: str) -> Dict[str, Any]:
        metrics_fn = self.package_module.regression_metrics
        predictions = [float(value) for value in prediction.values]
        truths = [float(value) for value in labels]
        overall = metrics_fn(predictions, truths)
        result = dict(overall)
        result["set_name"] = set_name
        result["display"] = {
            "primary": float(overall["rmse"]), "metric": "rmse",
            "support": int(overall["n_samples"]),
            "mae": float(overall["mae"]),
            "overestimate_rate": float(overall["overestimate_rate"]),
            "overestimate_p95": float(overall["positive_error_p95"]),
            "unit": self.unit_label,
        }
        return result

    def score(self, *, prediction: ArmPrediction,
              labels: Sequence[float], set_name: str) -> Dict[str, Any]:
        return self._score_overall(prediction=prediction, labels=labels,
                                   set_name=set_name)

    def score_with_groups(self, *, prediction: ArmPrediction,
                          labels: Sequence[float], sample_ids: Sequence[str],
                          set_name: str) -> Dict[str, Any]:
        result = self._score_overall(prediction=prediction, labels=labels,
                                     set_name=set_name)
        group_by_id = {str(sample_id): self.group_of(str(sample_id))
                       for sample_id in sample_ids}
        groups = self.package_module.group_regression(
            ids=[str(item) for item in sample_ids],
            predictions=[float(value) for value in prediction.values],
            truths=[float(value) for value in labels],
            group_by_id=group_by_id)
        result["groups"] = groups
        if groups:
            worst = max(groups, key=lambda item: float(item["rmse"]))
            result["worst_group"] = {"group": worst["group"],
                                     "rmse": float(worst["rmse"]),
                                     "count": int(worst["count"])}
            result["display"]["worst_group_rmse"] = float(worst["rmse"])
            result["display"]["n_groups"] = len(groups)
        return result

    def support(self, *, metrics: Mapping[str, Any]) -> Dict[str, Any]:
        display = dict(metrics.get("display") or {})
        n = int(display.get("support") or metrics.get("n_samples") or 0)
        groups = metrics.get("groups") or []
        return {"n": n, "units": len(groups) if groups else 1,
                "unit_kind": self.support_unit, "n_samples": n}

    # -- 门控/触发 ------------------------------------------------------
    def gate(self, *, candidate: Mapping[str, Any],
             incumbent: Mapping[str, Any], static: Mapping[str, Any],
             support: Mapping[str, Any],
             gate_rule: Mapping[str, Any]) -> GateVerdict:
        custom = self._custom_gate(
            candidate=candidate, incumbent=incumbent, static=static,
            support=support, gate_rule=gate_rule)
        if custom is not None:
            return custom
        rule = dict(gate_rule or {})
        n = int((candidate.get("display") or {}).get("support")
                or candidate.get("n_samples") or 0)
        units = int((candidate.get("display") or {}).get("n_groups") or 0)
        if units == 0:
            units = int((support or {}).get("units") or 0)
        min_samples = int(rule.get("min_support_samples", 200))
        min_units = int(rule.get("min_independent_units", 2))
        inc_rmse = float((incumbent.get("display") or {}).get("primary")
                         or incumbent.get("rmse") or 0.0)
        cand_rmse = float((candidate.get("display") or {}).get("primary")
                          or candidate.get("rmse") or 0.0)
        relative = ((cand_rmse - inc_rmse) / inc_rmse) if inc_rmse else None
        cand_over = float((candidate.get("display") or {})
                          .get("overestimate_rate") or 0.0)
        inc_over = float((incumbent.get("display") or {})
                         .get("overestimate_rate") or 0.0)
        over_delta = cand_over - inc_over
        detail = {"n_samples": n, "n_units": units,
                  "incumbent_rmse": inc_rmse, "candidate_rmse": cand_rmse,
                  "relative_rmse_delta": relative,
                  "overestimate_rate_delta": over_delta,
                  "thresholds": {"min_support_samples": min_samples,
                                 "min_independent_units": min_units,
                                 "improve_relative": float(rule.get(
                                     "improve_rmse_relative", -0.01)),
                                 "reject_relative": float(rule.get(
                                     "reject_rmse_relative", 0.01)),
                                 "reject_overestimate_delta": float(
                                     rule.get("reject_overestimate_rate_delta",
                                              0.02))}}
        if n < min_samples or units < min_units:
            detail["reason"] = "支持不足：{} 样本 / {} 独立单位".format(n, units)
            return GateVerdict(decision="DEFER",
                               reason_code="GATE_SUPPORT_INSUFFICIENT",
                               detail=detail)
        if relative is None:
            return GateVerdict(decision="DEFER",
                               reason_code="GATE_METRIC_UNJUDGEABLE",
                               detail=detail)
        if relative <= float(rule.get("improve_rmse_relative", -0.01)) and \
                over_delta <= float(rule.get(
                    "reject_overestimate_rate_delta", 0.02)):
            return GateVerdict(decision="PASS", reason_code="GATE_PASS",
                               detail=detail)
        if relative >= float(rule.get("reject_rmse_relative", 0.01)) or \
                over_delta > float(rule.get(
                    "reject_overestimate_rate_delta", 0.02)):
            return GateVerdict(decision="REJECT",
                               reason_code="GATE_REGRESSED",
                               detail=detail)
        return GateVerdict(decision="REJECT",
                           reason_code="GATE_NO_MATERIAL_IMPROVEMENT",
                           detail=detail)

    def trigger(self, *, event: StreamEvent,
                arm_metrics: Mapping[str, Any],
                static_metrics: Mapping[str, Any],
                history: Sequence[Mapping[str, Any]],
                trigger_rule: Mapping[str, Any]) -> DecisionRecord:
        rule = dict(trigger_rule or {})
        scored = [item for item in history if item.get("judgeable")]
        if int(rule.get("min_scored_events_before_train", 1)) > len(scored):
            return DecisionRecord(decision="KEEP", source="RULE",
                                  reason="已评分事件不足",
                                  reason_code="NOT_ENOUGH_EVENTS")
        preset_id = ((self.config.get("fit_rule") or {}).get("presets")
                     or [{}])[0].get("preset_id")
        if bool(rule.get("explore_first_event")) and len(scored) <= 1:
            return DecisionRecord(
                decision="TRAIN", source="RULE",
                reason="预注册探索预算：首个已评分事件后训练 1 个候选做前向门控",
                preset_id=preset_id, reason_code="EXPLORATION_BUDGET")
        display = dict(arm_metrics.get("display") or {})
        static_display = dict(static_metrics.get("display") or {})
        rmse = display.get("primary")
        static_rmse = static_display.get("primary")
        over = display.get("overestimate_rate")
        static_over = static_display.get("overestimate_rate")
        relative = ((float(rmse) - float(static_rmse)) / float(static_rmse)
                    if rmse is not None and static_rmse else None)
        over_delta = (float(over) - float(static_over)
                      if over is not None and static_over is not None else None)
        if relative is not None and relative >= 0.01:
            return DecisionRecord(
                decision="TRAIN", source="RULE",
                reason="静态性能漂移：RMSE 相对上升 {:.4f} >= 1%".format(
                    relative), preset_id=preset_id,
                reason_code="TRIGGER_RMSE_DRIFT")
        if over_delta is not None and over_delta >= 0.02:
            return DecisionRecord(
                decision="TRAIN", source="RULE",
                reason="高估风险上升 {:.4f} >= 2pp".format(over_delta),
                preset_id=preset_id, reason_code="TRIGGER_OVERESTIMATE")
        return DecisionRecord(decision="KEEP", source="RULE",
                              reason="RMSE/高估风险未越过触发阈值",
                              reason_code="NO_TRIGGER")

    # -- 监测/回滚 ------------------------------------------------------
    def monitor(self, *, arm: Mapping[str, Any],
                event_metrics: Mapping[str, Any],
                reference: Optional[Mapping[str, Any]],
                monitoring_rule: Mapping[str, Any]) -> Dict[str, Any]:
        rule = dict(monitoring_rule or {})
        display = dict(event_metrics.get("display") or {})
        static = dict((reference or {}).get("static_current") or {})
        static_display = dict(static.get("display") or {})
        n = int(display.get("support") or 0)
        units = int(display.get("n_groups") or 0) or 1
        if n < int(rule.get("min_support_samples", 200)) or \
                units < int(rule.get("min_support_units", 1)):
            return {"verdict": "DEFER", "alerts": [],
                    "detail": {"reason": "支持不足", "support": n,
                               "units": units}}
        alerts: List[Dict[str, Any]] = []
        rmse = display.get("primary")
        static_rmse = static_display.get("primary")
        if rmse is not None and static_rmse:
            relative = (float(rmse) - float(static_rmse)) / float(static_rmse)
            if relative > float(rule.get("alert_when_any", {})
                                .get("rmse_vs_static_relative", {})
                                .get("value", 0.02)):
                alerts.append({"metric": "rmse_vs_static_relative",
                               "value": relative, "threshold": 0.02,
                               "op": ">"})
        over = display.get("overestimate_rate")
        static_over = static_display.get("overestimate_rate")
        if over is not None and static_over is not None:
            delta = float(over) - float(static_over)
            if delta > float(rule.get("alert_when_any", {})
                             .get("overestimate_rate_delta", {})
                             .get("value", 0.02)):
                alerts.append({"metric": "overestimate_rate_delta",
                               "value": delta, "threshold": 0.02,
                               "op": ">"})
        return {"verdict": "ALERT" if alerts else "OK", "alerts": alerts,
                "detail": {"support": n, "units": units, "rmse": rmse,
                           "static_rmse": static_rmse,
                           "overestimate_rate": over,
                           "static_overestimate_rate": static_over}}

    def rollback_reference(self, *, event_metrics: Mapping[str, Any],
                           static_metrics: Mapping[str, Any],
                           previous_stable: Optional[Mapping[str, Any]]
                           ) -> Dict[str, Any]:
        display = dict(event_metrics.get("display") or {})
        static_display = dict(static_metrics.get("display") or {})
        rmse = display.get("primary")
        static_rmse = static_display.get("primary")
        reference = dict(previous_stable or {})
        pre = dict(reference.get("static_same_batch") or {})
        pre_display = dict(pre.get("display") or {})
        pre_rmse = pre_display.get("primary")
        baseline = None
        for value in (static_rmse, pre_rmse):
            if value is not None:
                baseline = float(value) if baseline is None else min(
                    baseline, float(value))
        if rmse is None or baseline is None:
            return {"trigger": False,
                    "conditions": {"reason": "RMSE 不可判"}}
        trigger = float(rmse) > baseline * 1.02
        return {"trigger": trigger,
                "conditions": {"rmse": float(rmse),
                               "reference_rmse": baseline,
                               "threshold": baseline * 1.02}}

    # -- 拟合样本 ------------------------------------------------------
    def build_fit_samples(self, *, init_fit: Mapping[str, Any],
                          released: Mapping[str, Mapping[str, Any]],
                          fit_rule: Mapping[str, Any]) -> List[FitSample]:
        payload_path = init_fit.get("payload_path")
        if not payload_path or not Path(payload_path).is_file():
            raise RuntimeError("缺少 init_fit 载荷路径")
        self._init_payload_path = payload_path
        payload = json.loads(Path(payload_path).read_text(encoding="utf-8"))
        samples: List[FitSample] = []
        for item in payload.get("init_fit") or []:
            samples.append(FitSample(
                sample_id=str(item["sample_id"]),
                features=[float(v) for v in item["features"]],
                label=float(item["label"]), source_event_id="init_fit"))
        for event_id in sorted(released):
            row = released[event_id]
            for sample_id, features, label in zip(
                    row["sample_ids"], row["features"], row["labels"]):
                samples.append(FitSample(
                    sample_id=str(sample_id),
                    features=[float(v) for v in features],
                    label=float(label), source_event_id=str(event_id)))
        max_samples = int(fit_rule.get("max_samples", 0) or 0)
        if max_samples > 0 and len(samples) > max_samples:
            import hashlib

            def rank(sample: FitSample) -> str:
                return hashlib.sha256(
                    "zxe-{}-fit:{}".format(self.task_key,
                                           sample.sample_id).encode(
                        "utf-8")).hexdigest()

            samples = sorted(samples, key=rank)[:max_samples]
        return samples

    # -- 诊断 ----------------------------------------------------------
    def diagnose(self, *, event: StreamEvent, metrics: Mapping[str, Any],
                 history: Sequence[Mapping[str, Any]],
                 features_digest: Mapping[str, Any],
                 features: Optional[Sequence[Sequence[float]]] = None
                 ) -> Dict[str, Any]:
        scores = dict(metrics or {})
        e0 = dict(scores.get("E0") or {})
        e2 = dict(scores.get("E2") or {})
        cand = dict(scores.get("candidate") or {})
        e2_display = dict(e2.get("display") or {})
        e0_display = dict(e0.get("display") or {})
        evidence_ids = [
            "ev-{}-perf.rmse".format(event.event_id),
            "ev-{}-perf.overestimate".format(event.event_id),
            "ev-{}-perf.worst_group".format(event.event_id),
            "ev-{}-trigger.hint".format(event.event_id),
        ]
        drift: Dict[str, Any] = {}
        if features:
            import numpy as np

            matrix = np.asarray(features, dtype=np.float64)
            drift = {"n_rows": int(matrix.shape[0]),
                     "feature_abs_mean": round(float(np.abs(matrix).mean()), 6),
                     "row_std_mean": round(float(matrix.std(axis=1).mean()), 6)}
            evidence_ids.append("ev-{}-drift.input_summary".format(
                event.event_id))
        return {
            "schema": "zxe-live-diagnosis/1.0",
            "task_key": self.task_key,
            "event_id": event.event_id,
            "unit_id": event.unit_id,
            "input_drift": drift,
            "performance": {
                "rmse": e2_display.get("primary"),
                "static_rmse": e0_display.get("primary"),
                "mae": e2_display.get("mae"),
                "overestimate_rate": e2_display.get("overestimate_rate"),
                "static_overestimate_rate": e0_display.get(
                    "overestimate_rate"),
                "overestimate_p95": e2_display.get("overestimate_p95"),
                "worst_group_rmse": e2_display.get("worst_group_rmse"),
                "candidate_rmse": (cand.get("display") or {}).get("primary"),
                "support": e2_display.get("support")},
            "evidence_ids": evidence_ids,
            "trigger_hint": {
                "rmse_relative_delta": (
                    None if e2_display.get("primary") is None or
                    e0_display.get("primary") is None else
                    (float(e2_display["primary"]) -
                     float(e0_display["primary"])) /
                    float(e0_display["primary"])),
                "overestimate_rate_delta": (
                    None if e2_display.get("overestimate_rate") is None or
                    e0_display.get("overestimate_rate") is None else
                    float(e2_display["overestimate_rate"]) -
                    float(e0_display["overestimate_rate"]))},
            "history_summary": {
                "n_events": len(history),
                "rmse_series": [
                    {"event_id": item.get("event_id"),
                     "E0": ((item.get("scores") or {}).get("E0") or {})
                     .get("rmse"),
                     "E2": ((item.get("scores") or {}).get("E2") or {})
                     .get("rmse")}
                    for item in history]},
            "data_quality": {"judgeable": True,
                             "label_access": "封存核验后释放",
                             "raw_labels_in_payload": False},
        }

    # -- 汇总与判定 ----------------------------------------------------
    def aggregate(self, *, per_event: Sequence[Mapping[str, Any]],
                  baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        rows = [item for item in per_event
                if item.get("judgeable") and (item.get("scores") or {})]
        e0_rmse = [float(item["scores"]["E0"]["rmse"]) for item in rows]
        e2_rmse = [float(item["scores"]["E2"]["rmse"]) for item in rows]
        deltas = [(e2 - e0) / e0 if e0 else None
                  for e0, e2 in zip(e0_rmse, e2_rmse)]
        valid = [value for value in deltas if value is not None]
        over_deltas = []
        for item in rows:
            e0 = (item["scores"]["E0"].get("display") or {})
            e2 = (item["scores"]["E2"].get("display") or {})
            if e0.get("overestimate_rate") is not None and \
                    e2.get("overestimate_rate") is not None:
                over_deltas.append(float(e2["overestimate_rate"]) -
                                   float(e0["overestimate_rate"]))
        return {
            "n_events": len(rows),
            "E0_mean_rmse": (sum(e0_rmse) / len(e0_rmse)
                             if e0_rmse else None),
            "E2_mean_rmse": (sum(e2_rmse) / len(e2_rmse)
                             if e2_rmse else None),
            "mean_relative_delta": (sum(valid) / len(valid)
                                    if valid else None),
            "max_relative_delta": max(valid) if valid else None,
            "worst_event_E0": max(e0_rmse) if e0_rmse else None,
            "worst_event_E2": max(e2_rmse) if e2_rmse else None,
            "mean_overestimate_rate_delta": (
                sum(over_deltas) / len(over_deltas) if over_deltas else None),
            "n_events_improved_1pct": len([value for value in valid
                                           if value <= -0.01]),
            "n_events_degraded_1pct": len([value for value in valid
                                           if value >= 0.01]),
            "per_event": [
                {"event_id": item.get("event_id"),
                 "E0_rmse": e0, "E2_rmse": e2,
                 "relative_delta": ((e2 - e0) / e0 if e0 else None)}
                for item, e0, e2 in zip(rows, e0_rmse, e2_rmse)],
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
        mean_delta = agg.get("mean_relative_delta")
        max_delta = agg.get("max_relative_delta")
        over_delta = agg.get("mean_overestimate_rate_delta")
        detail = {"n_events": n,
                  "E0_mean_rmse": agg.get("E0_mean_rmse"),
                  "E2_mean_rmse": agg.get("E2_mean_rmse"),
                  "mean_relative_delta": mean_delta,
                  "max_event_relative_delta": max_delta,
                  "mean_overestimate_rate_delta": over_delta,
                  "improved_events": agg.get("n_events_improved_1pct"),
                  "degraded_events": agg.get("n_events_degraded_1pct")}
        if mean_delta is None:
            return {"status": "INSUFFICIENT", "detail": detail}
        improve_rule = float(((claim.get("improve") or {}).get(
            "min_mean_relative_improvement")) or -0.01)
        maintain_rule = float(((claim.get("maintain") or {}).get(
            "max_mean_relative_regression")) or 0.01)
        if mean_delta <= improve_rule and \
                (max_delta is None or max_delta <= 0.02) and \
                (over_delta is None or over_delta <= 0.02):
            return {"status": "IMPROVE", "detail": detail}
        if mean_delta <= maintain_rule and \
                (max_delta is None or max_delta <= 0.02) and \
                (over_delta is None or over_delta <= 0.02):
            return {"status": "MAINTAIN", "detail": detail}
        if mean_delta >= 0.02:
            return {"status": "REGRESS", "detail": detail}
        return {"status": "INSUFFICIENT", "detail": detail}


class BearingStreamDriver(_RegressionStreamDriverBase):
    task_key = "B"
    unit_label = "minutes"
    metric_primary = "rmse"
    support_unit = "bearing"
    package_id = BEARING_PACKAGE_ID
    source_class = BearingLiveSource

    def __init__(self, *, config: Mapping[str, Any],
                 baseline_root: Any = None) -> None:
        from zhixun_engine.tasks.bearing import training as bt

        self.package_module = bt
        super().__init__(config=config, baseline_root=baseline_root)

    def facts(self) -> Dict[str, Any]:
        if self._facts is None:
            bundle = self.package_module.verify_bearing_package(
                zip_dir=self.baseline_root,
                baseline_root=self._package_dir())
            self._facts = bundle["facts"]
        return self._facts

    def group_of(self, sample_id: str) -> str:
        text = str(sample_id)
        if text.startswith("xjtu_"):
            rest = text[len("xjtu_"):]
            return rest.split("_s")[0]
        return text

    def score(self, *, prediction: ArmPrediction,
              labels: Sequence[float], set_name: str) -> Dict[str, Any]:
        sample_ids = list(prediction.extra.get("sample_ids") or [])
        if sample_ids:
            return self.score_with_groups(
                prediction=prediction, labels=labels,
                sample_ids=sample_ids, set_name=set_name)
        return super().score(prediction=prediction, labels=labels,
                             set_name=set_name)


class EngineStreamDriver(_RegressionStreamDriverBase):
    task_key = "C"
    unit_label = "cycles"
    metric_primary = "rmse"
    support_unit = "engine"
    package_id = ENGINE_PACKAGE_ID
    source_class = EngineLiveSource

    def __init__(self, *, config: Mapping[str, Any],
                 baseline_root: Any = None) -> None:
        from zhixun_engine.tasks.engine_rul import training as et

        self.package_module = et
        super().__init__(config=config, baseline_root=baseline_root)

    def facts(self) -> Dict[str, Any]:
        if self._facts is None:
            bundle = self.package_module.verify_engine_package(
                zip_dir=self.baseline_root,
                baseline_root=self._package_dir())
            self._facts = bundle["facts"]
        return self._facts

    def group_of(self, sample_id: str) -> str:
        text = str(sample_id)
        if "_c" in text:
            return text.split("_c")[0]
        return text

    def score(self, *, prediction: ArmPrediction,
              labels: Sequence[float], set_name: str) -> Dict[str, Any]:
        sample_ids = list(prediction.extra.get("sample_ids") or [])
        if sample_ids:
            return self.score_with_groups(
                prediction=prediction, labels=labels,
                sample_ids=sample_ids, set_name=set_name)
        return super().score(prediction=prediction, labels=labels,
                             set_name=set_name)
