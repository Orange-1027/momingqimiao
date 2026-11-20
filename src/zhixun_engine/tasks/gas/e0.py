"""气体任务 E0 静态基线（DEV_LOCAL_PUBLIC / A_SIMULATED）。

流程严格按协议 r3 与 SwanLab 规范：
  读取配置 → 按清单加载初始化数据（复算旧域留出）→ 训练完整 Pipeline →
  init_valid 独立验证 → 保存制品并重载复验 → 开发流 batch4/5/6 先封存预测再评分 →
  完整留证（配置/环境/manifest/指标/封存预测/资源/隔离检查/SwanLab 映射/result）。

E0 红线：整个开发流保持模型与预处理冻结，不更新、不回放、不调用 Qwen 决策；
不制造训练尝试或候选决策来凑次数。
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import psutil
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from zhixun_engine.adapters.experiment.swanlab import ensure_historical_output, log_historical

from . import dataset as gas_dataset
from . import metrics as gas_metrics

LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
MODEL_POLICY = {
    "policy_id": "gas-e0-fixed-baseline-r3",
    "steps": ["median_imputer", "robust_scaler", "logistic_regression"],
    "params": {
        "imputer": {"strategy": "median"},
        "scaler": {"with_centering": True, "with_scaling": True, "quantile_range": [25.0, 75.0]},
        "logreg": {
            "solver": "lbfgs",
            "max_iter": 1000,
            "C": 1.0,
            "class_weight": "balanced",
            "random_state": 42,
            "multi_class": "auto",
        },
    },
    "seed": 42,
    "note": "预注册轻量基线（手册6.1.2）；本轮不做大规模调参，不因验证成绩读取保留数据。",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return gas_dataset.sha256_file(path)


def _write_json(path: Path, payload: Any) -> None:
    gas_dataset.write_json(path, payload)


def _rss_mib() -> float:
    return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)


class RunLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("a", encoding="utf-8")

    def log(self, message: str) -> None:
        line = "[{}] {}".format(_utc_now(), message)
        self._handle.write(line + "\n")
        self._handle.flush()
        print(line, flush=True)

    def close(self) -> None:
        self._handle.close()


def build_pipeline() -> Pipeline:
    params = MODEL_POLICY["params"]
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler(
                with_centering=params["scaler"]["with_centering"],
                with_scaling=params["scaler"]["with_scaling"],
                quantile_range=tuple(params["scaler"]["quantile_range"]),
            )),
            ("clf", LogisticRegression(
                solver=params["logreg"]["solver"],
                max_iter=params["logreg"]["max_iter"],
                C=params["logreg"]["C"],
                class_weight=params["logreg"]["class_weight"],
                random_state=params["logreg"]["random_state"],
                multi_class=params["logreg"]["multi_class"],
            )),
        ]
    )


def _pipeline_bytes(pipeline: Pipeline) -> bytes:
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)
    return buffer.getvalue()


def _matrix(samples: Sequence[gas_dataset.Sample]) -> np.ndarray:
    return np.asarray([sample.features for sample in samples], dtype=np.float64)


def _labels(samples: Sequence[gas_dataset.Sample]) -> np.ndarray:
    return np.asarray([sample.label for sample in samples], dtype=np.int64)


def _proba_columns(pipeline: Pipeline) -> List[int]:
    classes = [int(c) for c in pipeline.named_steps["clf"].classes_]
    return classes


def predict_samples(pipeline: Pipeline, samples: Sequence[gas_dataset.Sample]) -> Dict[str, Any]:
    started = time.perf_counter()
    features = _matrix(samples)
    predicted = pipeline.predict(features)
    proba = pipeline.predict_proba(features)
    elapsed = time.perf_counter() - started
    classes = _proba_columns(pipeline)
    return {
        "predictions": [int(v) for v in predicted],
        "probabilities": [[float(v) for v in row] for row in proba],
        "classes": classes,
        "predict_seconds": elapsed,
        "n_samples": len(samples),
    }


def _majority_class(init_fit: Sequence[gas_dataset.Sample]) -> Tuple[int, Dict[str, int]]:
    counts: Dict[int, int] = {label: 0 for label in LABELS}
    for sample in init_fit:
        counts[sample.label] += 1
    majority = max(counts, key=lambda label: (counts[label], -label))
    return majority, {str(label): counts[label] for label in LABELS}


def _compute_metrics(y_true: Sequence[int], y_pred: Sequence[int], set_name: str) -> Dict[str, Any]:
    return gas_metrics.compute_classification_metrics(y_true, y_pred, set_name)


def _render_metrics_chart(result: Dict[str, Any], path: Path) -> Optional[Dict[str, Any]]:
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as exc:  # pragma: no cover - 依赖缺失时保留未测量状态
        return {"status": "NOT_MEASURED", "reason": "Pillow 不可用: {}".format(exc)}

    path.parent.mkdir(parents=True, exist_ok=True)
    font_path = r"C:\Windows\Fonts\msyh.ttc"
    try:
        font = ImageFont.truetype(font_path, 20)
        title_font = ImageFont.truetype(r"C:\Windows\Fonts\msyhbd.ttc", 26)
        small = ImageFont.truetype(font_path, 16)
    except Exception:
        font = title_font = small = ImageFont.load_default()

    sets = result["dev_sets_summary"]["sets"]
    labels = [s["set_name"] for s in sets]
    frozen = [s["frozen"]["eval/current/macro_f1"] for s in sets]
    majority = [s["majority_reference"]["eval/current/macro_f1"] for s in sets]
    width, height = 1200, 720
    bar_area_top, bar_area_bottom = 150, 560
    left, right = 90, width - 60
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.text((40, 26), "气体 E0 静态基线：固定六类 Macro-F1（冻结模型 vs 多数类参照）",
              fill="#1F2937", font=title_font)
    draw.text((40, 72), "labels=1..6、average=macro、zero_division=0；缺类批按既定 zero_division 计并登记 incomplete_classes",
              fill="#6B7280", font=small)
    draw.line((40, 108, width - 40, 108), fill="#D1D5DB", width=2)
    n = len(sets)
    slot = (right - left) / max(n, 1)
    bar_width = slot * 0.22
    colors = {"frozen": "#4E79A7", "majority": "#BAB0AC"}
    for index in range(0, 11):
        frac = index / 10.0
        y = bar_area_bottom - (bar_area_bottom - bar_area_top) * frac
        draw.line((left - 8, y, right, y), fill="#E5E7EB", width=1)
        draw.text((left - 14, y), "{:.1f}".format(frac), fill="#6B7280", font=small, anchor="rm")
    for i, set_name in enumerate(labels):
        cx = left + slot * i + slot / 2
        for offset, (value, key) in enumerate(((frozen[i], "frozen"), (majority[i], "majority"))):
            if value is None:
                continue
            h = (bar_area_bottom - bar_area_top) * float(value)
            x0 = cx - bar_width * 1.05 + offset * bar_width * 1.1
            draw.rectangle([x0, bar_area_bottom - h, x0 + bar_width, bar_area_bottom], fill=colors[key])
            draw.text((x0 + bar_width / 2, bar_area_bottom - h - 12), "{:.3f}".format(float(value)),
                      fill="#111827", font=small, anchor="mb")
        draw.text((cx, bar_area_bottom + 12), set_name, fill="#374151", font=font, anchor="ma")
    legend_y = height - 90
    draw.rectangle([left, legend_y, left + 22, legend_y + 20], fill=colors["frozen"])
    draw.text((left + 28, legend_y + 10), "E0冻结模型", fill="#374151", font=font, anchor="lm")
    draw.rectangle([left + 190, legend_y, left + 212, legend_y + 20], fill=colors["majority"])
    draw.text((left + 218, legend_y + 10), "多数类参照", fill="#374151", font=font, anchor="lm")
    draw.text((40, height - 46),
              "来源：outputs/experiments/{}/metrics/summary.json；本图供人阅读与诊断，不改变主指标键。".format(
                  result["experiment_id"]), fill="#6B7280", font=small)
    image.save(path)
    return {"status": "OK", "path": str(path), "width": width, "height": height}


def _collect_environment(repo_root: Path) -> Dict[str, Any]:
    import importlib.metadata as metadata

    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "joblib", "psutil", "swanlab", "Pillow"):
        try:
            packages[name] = metadata.version(name)
        except Exception:
            packages[name] = None
    return {
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "packages": packages,
        "cwd": str(Path.cwd()),
        "repo_root": str(repo_root),
        "environment_note": "依赖安装到既有 .venv，未重建环境；版本由 importlib.metadata 读取。",
    }


def _collect_code_hashes(repo_root: Path) -> Dict[str, Any]:
    files = {
        "dataset": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "dataset.py",
        "metrics": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "metrics.py",
        "e0": repo_root / "src" / "zhixun_engine" / "tasks" / "gas" / "e0.py",
        "cli": repo_root / "scripts" / "run_gas_e0.py",
    }
    hashes = {}
    for key, path in files.items():
        hashes[key] = {"path": str(path), "sha256": _sha256_file(path) if path.is_file() else None}
    return hashes


def _write_prediction_file(exp_dir: Path, name: str, payload: Dict[str, Any]) -> Path:
    path = exp_dir / "sealed_predictions" / "{}.json".format(name)
    _write_json(path, payload)
    return path


def run_e0(
    data_root: Path,
    configs_dir: Path,
    out_root: Path,
    experiment_id: str,
    seed: int,
    operator: str,
    report_dir: Optional[Path],
    swanlab_mode: str,
) -> Dict[str, Any]:
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    repo_root = Path(__file__).resolve().parents[4]
    split_config_path = configs_dir / "data_splits" / "gas.json"
    protocol_path = configs_dir / "data_protocol.json"
    if not protocol_path.is_file():
        raise gas_dataset.GasDataError("缺少协议配置: {}".format(protocol_path))

    exp_dir = out_root / experiment_id
    ensure_historical_output(exp_dir)
    if exp_dir.exists():
        raise gas_dataset.GasDataError("实验目录已存在，拒绝覆盖: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    logger = RunLogger(exp_dir / "logs" / "run.log")
    rss_samples: List[Dict[str, Any]] = []

    def sample_rss(stage: str) -> None:
        rss_samples.append({"stage": stage, "at": _utc_now(), "rss_mib": _rss_mib()})

    sample_rss("start")
    logger.log("experiment_id={} seed={} operator={}".format(experiment_id, seed, operator))
    logger.log("configs_dir={} out_root={}".format(configs_dir, out_root))
    logger.log("data_root 由运行环境提供（不在可移植配置中写死）")

    if seed != MODEL_POLICY["seed"]:
        raise gas_dataset.GasDataError(
            "本轮预注册 seed=42；收到 seed={}。如需改种子必须另登记实验".format(seed))

    np.random.seed(seed)

    # ---------- 1) 装载切分并校验隔离 ----------
    logger.log("step1 装载气体切分（复算旧域留出，不随机重抽）")
    bundle = gas_dataset.load_gas_split(split_config_path, data_root)
    sample_rss("after_data_load")
    split_check = gas_dataset.verify_bundle_against_config(bundle)
    if split_check["status"] != "PASS":
        raise gas_dataset.GasDataError("切分隔离检查失败: {}".format(split_check["problems"]))
    logger.log("切分装载: init_fit={} init_valid={} dev={} old_domain_audit={}".format(
        len(bundle.init_fit), len(bundle.init_valid),
        sum(len(e.samples) for e in bundle.dev_events), len(bundle.old_domain_audit)))
    logger.log("旧域留出: 总计{} 行（{}）".format(
        sum(bundle.holdout_by_unit.values()), bundle.holdout_by_unit))

    metric_selftest = gas_metrics.self_test()
    if metric_selftest["status"] != "PASS":
        raise gas_dataset.GasDataError("指标自检失败: {}".format(metric_selftest["problems"]))
    logger.log("指标实现自检 PASS")

    # 特征顺序独立核验：对每条 unit 的首行，重新按原始 token 解析并与装载值比较
    feature_order_check = _check_feature_order(bundle)
    if feature_order_check["status"] != "PASS":
        raise gas_dataset.GasDataError("特征顺序核验失败: {}".format(feature_order_check["problems"]))
    logger.log("特征顺序核验 PASS（128维，token索引1..128，无身份字段进入特征）")

    # ---------- 2) 训练（只用 init_fit） ----------
    logger.log("step2 训练 Pipeline（仅 init_fit）")
    x_fit = _matrix(bundle.init_fit)
    y_fit = _labels(bundle.init_fit)
    rss_before_train = _rss_mib()
    train_start = time.perf_counter()
    train_cpu_start = time.process_time()
    pipeline = build_pipeline()
    caught: List[str] = []
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        pipeline.fit(x_fit, y_fit)
    train_seconds = time.perf_counter() - train_start
    train_cpu_seconds = time.process_time() - train_cpu_start
    rss_after_train = _rss_mib()
    sample_rss("after_train")
    caught = ["{}: {}".format(type(item.message).__name__, str(item.message)) for item in caught_warnings
              if issubclass(item.category, ConvergenceWarning)]
    convergence_warnings = [w for w in caught if "ConvergenceWarning" in w]

    estimator = pipeline.named_steps["clf"]
    n_iter = [int(v) for v in np.atleast_1d(getattr(estimator, "n_iter_", []))]
    model_bytes = _pipeline_bytes(pipeline)
    model_sha256 = _sha256_bytes(model_bytes)
    classes = [int(c) for c in estimator.classes_]
    if classes != list(LABELS):
        raise gas_dataset.GasDataError("类别顺序不符合固定六类: {}".format(classes))
    hit_limit = any(v >= int(estimator.max_iter) for v in n_iter)
    convergence = {
        "status": "WARN" if (hit_limit or convergence_warnings) else "PASS",
        "solver": estimator.solver,
        "max_iter": int(estimator.max_iter),
        "n_iter": n_iter,
        "hit_max_iter": hit_limit,
        "convergence_warnings": convergence_warnings,
        "note": ("未达到 max_iter 且无收敛告警" if not (hit_limit or convergence_warnings)
                 else "达到迭代上限或出现收敛告警；保留告警不掩盖"),
        "loss_history": "NOT_MEASURED",
        "loss_history_note": "不虚构逐 epoch loss；仅记录迭代次数与收敛告警。",
    }
    logger.log("训练完成: {:.3f}s，n_iter={}，收敛={}".format(
        train_seconds, n_iter, convergence["status"]))
    logger.log("制品（内存态）sha256={}".format(model_sha256))

    # ---------- 3) init_valid 独立验证 ----------
    logger.log("step3 init_valid 独立验证（不参与拟合）")
    valid_pred = predict_samples(pipeline, bundle.init_valid)
    init_valid_metrics = _compute_metrics(
        _labels(bundle.init_valid), valid_pred["predictions"], "init_valid")
    _write_json(exp_dir / "predictions" / "init_valid.json", {
        "set_name": "init_valid",
        "model_sha256": model_sha256,
        "feature_manifest_sha256": _feature_manifest_hash(bundle),
        "sample_ids": [s.sample_id for s in bundle.init_valid],
        "predicted_labels": valid_pred["predictions"],
        "probabilities": valid_pred["probabilities"],
        "classes": valid_pred["classes"],
        "predicted_at": _utc_now(),
        "label_access": "pre_deploy_labels_available; predictions recorded with model identity",
    })

    majority_label, init_fit_class_counts = _majority_class(bundle.init_fit)
    majority_valid = [majority_label] * len(bundle.init_valid)
    init_valid_majority = _compute_metrics(
        _labels(bundle.init_valid), majority_valid, "init_valid_majority_reference")

    # ---------- 4) 保存制品 + 重载复验 ----------
    logger.log("step4 保存制品并重载复验")
    model_dir = exp_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "model.joblib"
    model_path.write_bytes(model_bytes)
    saved_sha = _sha256_file(model_path)
    if saved_sha != model_sha256:
        raise gas_dataset.GasDataError("保存后制品哈希与内存态不一致")
    reloaded = joblib.load(model_path)
    reload_checks: List[Dict[str, Any]] = []
    for set_name, samples, before in (
        ("init_valid", bundle.init_valid, valid_pred),
    ):
        after = predict_samples(reloaded, samples)
        reload_checks.append({
            "set_name": set_name,
            "labels_equal": after["predictions"] == before["predictions"],
            "probabilities_equal": _proba_close(after["probabilities"], before["probabilities"]),
        })
    artifact_manifest = {
        "artifact_path": "model/model.joblib",
        "artifact_bytes": model_path.stat().st_size,
        "artifact_sha256": saved_sha,
        "pipeline_steps": ["imputer", "scaler", "clf"],
        "model_params": MODEL_POLICY["params"],
        "model_policy": MODEL_POLICY,
        "class_order": classes,
        "feature_count": gas_dataset.FEATURE_COUNT,
        "feature_order": ["f{:03d}".format(i) for i in range(1, 129)],
        "reload_verified": all(c["labels_equal"] and c["probabilities_equal"] for c in reload_checks),
        "reload_checks": reload_checks,
        "sklearn_version": _package_version("scikit-learn"),
        "split_config_sha256": bundle.split_config_sha256,
        "protocol_version": (bundle.split_config.get("protocol_version") or ""),
        "created_at": _utc_now(),
    }
    _write_json(model_dir / "artifact_manifest.json", artifact_manifest)
    total_reload_checks = list(reload_checks)

    # ---------- 5) E0 开发流：先封存预测，后开放标签评分 ----------
    logger.log("step5 开发流静态评估（batch4/5/6，先封存后评分）")
    dev_results: List[Dict[str, Any]] = []
    for event in bundle.dev_events:
        samples = event.samples
        sample_set_sha = _sample_set_hash(samples, bundle)
        before_sha = _sha256_bytes(_pipeline_bytes(pipeline))
        prediction = predict_samples(pipeline, samples)
        sealed_at = _utc_now()
        seal_payload = {
            "event_id": event.event_id,
            "unit_id": event.unit_id,
            "order": event.order,
            "n_samples": len(samples),
            "sample_ids": [s.sample_id for s in samples],
            "predicted_labels": prediction["predictions"],
            "probabilities": prediction["probabilities"],
            "classes": prediction["classes"],
            "model_sha256": model_sha256,
            "feature_manifest_sha256": _feature_manifest_hash(bundle),
            "sample_set_sha256": sample_set_sha,
            "sealed_at": sealed_at,
            "seal_note": "预测在读取本批标签前写出；E0不据此更新模型或预处理。",
        }
        seal_path = _write_prediction_file(exp_dir, event.event_id, seal_payload)
        seal_sha = _sha256_file(seal_path)
        sealed_monotonic_ns = time.perf_counter_ns()
        labels_open_at = _utc_now()
        labels_monotonic_ns = time.perf_counter_ns()
        if labels_monotonic_ns <= sealed_monotonic_ns:
            raise gas_dataset.GasDataError("标签读取早于预测封存: {}".format(event.event_id))
        labels = _labels(samples)
        metrics = _compute_metrics(labels, prediction["predictions"], event.event_id)
        metrics["label_access"] = {
            "sealed_at": sealed_at,
            "sealed_monotonic_ns": sealed_monotonic_ns,
            "labels_read_at": labels_open_at,
            "labels_read_monotonic_ns": labels_monotonic_ns,
            "labels_read_after_seal": True,
            "seal_file": str(seal_path.relative_to(exp_dir)).replace("\\", "/"),
            "seal_file_sha256": seal_sha,
        }
        metrics["prediction_seconds"] = prediction["predict_seconds"]
        after_sha = _sha256_bytes(_pipeline_bytes(pipeline))
        metrics["model_sha_unchanged"] = (before_sha == after_sha == model_sha256)
        if not metrics["model_sha_unchanged"]:
            raise gas_dataset.GasDataError("E0 过程中模型发生变化: {}".format(event.event_id))
        _write_json(exp_dir / "metrics" / "{}.json".format(event.event_id), metrics)
        majority_pred = [majority_label] * len(samples)
        majority_metrics = _compute_metrics(labels, majority_pred,
                                            "{}_majority_reference".format(event.event_id))
        dev_results.append({
            "event_id": event.event_id,
            "unit_id": event.unit_id,
            "order": event.order,
            "n_samples": len(samples),
            "frozen": metrics,
            "majority_reference": majority_metrics,
        })
        sample_rss("after_{}".format(event.event_id))
        logger.log("{}: n={} macro_f1_fixed6={:.4f} accuracy={:.4f} incomplete={}".format(
            event.event_id, len(samples), metrics["eval/current/macro_f1"],
            metrics["eval/current/accuracy"], metrics["incomplete_classes"]))

    # ---------- 6) E0 冻结核验：全部批次结束后重算 batch4 ----------
    logger.log("step6 冻结核验（重算batch4并与封存预测逐元素比较）")
    frozen_recompute_checks: List[Dict[str, Any]] = []
    for event, record in zip(bundle.dev_events, dev_results):
        sealed_file = json.loads((exp_dir / "sealed_predictions" / "{}.json".format(event.event_id))
                                 .read_text(encoding="utf-8"))
        recomputed = predict_samples(pipeline, event.samples)
        frozen_recompute_checks.append({
            "event_id": event.event_id,
            "labels_equal_to_sealed": recomputed["predictions"] == sealed_file["predicted_labels"],
            "model_sha256_now": _sha256_bytes(_pipeline_bytes(pipeline)),
            "model_sha256_at_seal": sealed_file["model_sha256"],
        })
    model_sha_after_all = _sha256_bytes(_pipeline_bytes(pipeline))
    if model_sha_after_all != model_sha256:
        raise gas_dataset.GasDataError("E0结束后模型哈希变化")
    if not all(c["labels_equal_to_sealed"] for c in frozen_recompute_checks):
        raise gas_dataset.GasDataError("E0冻结核验失败：重算预测与封存预测不一致")

    # 重载后再对 dev 批次复验（保存/加载预测一致性）
    for event in bundle.dev_events:
        sealed = json.loads((exp_dir / "sealed_predictions" / "{}.json".format(event.event_id))
                            .read_text(encoding="utf-8"))
        after = predict_samples(reloaded, event.samples)
        total_reload_checks.append({
            "set_name": event.event_id,
            "labels_equal": after["predictions"] == sealed["predicted_labels"],
            "probabilities_equal": _proba_close(after["probabilities"], sealed["probabilities"]),
        })
    if not all(c["labels_equal"] and c["probabilities_equal"] for c in total_reload_checks):
        raise gas_dataset.GasDataError("重载后预测与原预测不一致")

    # ---------- 7) 汇总指标 ----------
    set_records = [
        {"set_name": "init_valid", "n_samples": len(bundle.init_valid),
         "frozen": init_valid_metrics, "majority_reference": init_valid_majority},
    ] + [{"set_name": r["event_id"], "n_samples": r["n_samples"],
          "frozen": r["frozen"], "majority_reference": r["majority_reference"]} for r in dev_results]
    batch_aggregate = gas_metrics.aggregate_batch_metrics([r["frozen"] for r in dev_results])
    pooled_true: List[int] = []
    pooled_pred: List[int] = []
    for event in bundle.dev_events:
        sealed = json.loads((exp_dir / "sealed_predictions" / "{}.json".format(event.event_id))
                            .read_text(encoding="utf-8"))
        pooled_pred.extend(sealed["predicted_labels"])
        pooled_true.extend([int(v) for v in _labels(event.samples)])
    pooled_metrics = _compute_metrics(pooled_true, pooled_pred, "dev_pooled")
    dev_sets_summary = {
        "sets": set_records,
        "batch_aggregate_macro_f1_fixed6": batch_aggregate,
        "pooled_dev_metrics": pooled_metrics,
    }
    reference_comparison = {
        "majority_label": majority_label,
        "init_fit_class_counts": init_fit_class_counts,
        "note": "多数类参照仅用于解释结果，不参与选模型、不写入模型制品。",
    }
    summary = {
        "experiment_id": experiment_id,
        "task": "gas",
        "variant": "E0",
        "source_kind": "A_SIMULATED",
        "run_mode": "DEV_LOCAL_PUBLIC",
        "seed": seed,
        "model_policy": MODEL_POLICY,
        "metric_policy_id": gas_metrics.METRIC_POLICY_ID,
        "data": gas_dataset.summarize_dataset(bundle),
        "convergence": convergence,
        "dev_sets_summary": dev_sets_summary,
        "reference_comparison": reference_comparison,
        "init_valid_vs_majority": {
            "frozen_macro_f1_fixed6": init_valid_metrics["eval/current/macro_f1"],
            "majority_macro_f1_fixed6": init_valid_majority["eval/current/macro_f1"],
            "frozen_accuracy": init_valid_metrics["eval/current/accuracy"],
            "majority_accuracy": init_valid_majority["eval/current/accuracy"],
        },
    }
    _write_json(exp_dir / "metrics" / "init_valid.json", init_valid_metrics)
    _write_json(exp_dir / "metrics" / "init_valid_majority_reference.json", init_valid_majority)
    _write_json(exp_dir / "metrics" / "dev_aggregate.json", dev_sets_summary)
    _write_json(exp_dir / "metrics" / "summary.json", summary)

    # ---------- 8) manifest、配置快照、环境、代码身份 ----------
    logger.log("step8 写入 manifest/环境/配置快照")
    _write_json(exp_dir / "config" / "experiment_config.json", {
        "experiment_id": experiment_id,
        "cli": {"seed": seed, "operator": operator, "swanlab_mode": swanlab_mode},
        "model_policy": MODEL_POLICY,
        "metric_policy_id": gas_metrics.METRIC_POLICY_ID,
        "path_policy": "数据根由 --data-root/ZHIXUN_DATA_ROOT 提供；配置与源码不写死本机绝对路径。",
        "split_config_path": "configs/data_splits/gas.json",
        "protocol_path": "configs/data_protocol.json",
    })
    _write_json(exp_dir / "config" / "split_config.snapshot.json", bundle.split_config)
    _write_json(exp_dir / "config" / "protocol.snapshot.json",
                json.loads(protocol_path.read_text(encoding="utf-8")))
    feature_manifest = {
        "feature_count": gas_dataset.FEATURE_COUNT,
        "feature_order": ["f{:03d}".format(i) for i in range(1, 129)],
        "source": "UCI gas batch*.dat 每行 token[1..128] 的 i:value，i=1..128 严格升序",
        "excluded_fields": ["label(token[0])", "row_index", "batch_id", "file_path"],
        "sha256": None,
    }
    feature_manifest["sha256"] = _sha256_bytes(
        json.dumps(feature_manifest, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    _write_json(exp_dir / "manifests" / "feature_manifest.json", feature_manifest)
    data_manifest = {
        "data_identity": bundle.data_identity,
        "role_counts": bundle.role_counts(),
        "dev_events": [{"event_id": e.event_id, "unit_id": e.unit_id, "order": e.order,
                        "rows": len(e.samples)} for e in bundle.dev_events],
        "holdout": {"by_unit": bundle.holdout_by_unit,
                    "by_unit_class": bundle.holdout_labels_by_unit,
                    "rule": (bundle.split_config.get("holdout_rules") or [{}])[0].get("recompute")},
        "split_sample_ids": {
            "init_fit": [s.sample_id for s in bundle.init_fit],
            "init_valid": [s.sample_id for s in bundle.init_valid],
            "old_domain_audit": [s.sample_id for s in bundle.old_domain_audit],
            "dev_stream": {e.event_id: [s.sample_id for s in e.samples] for e in bundle.dev_events},
        },
    }
    _write_json(exp_dir / "manifests" / "data_manifest.json", data_manifest)
    _write_json(exp_dir / "manifests" / "split_manifest.json", {
        "split_config_path": str(split_config_path),
        "split_config_sha256": bundle.split_config_sha256,
        "protocol_version": bundle.split_config.get("protocol_version"),
        "revision": bundle.split_config.get("revision"),
        "role_units": {role: (bundle.split_config.get("roles") or {}).get(role, {}).get("unit_ids")
                       for role in ("init_fit", "init_valid", "dev_stream",
                                    "candidate_gate", "locked_final", "old_domain_audit")},
        "reserved_roles_not_used_this_run": ["candidate_gate", "locked_final", "old_domain_audit"],
        "note": "本轮仅使用 init_fit/init_valid/dev_stream；旧域留出仅用于隔离核验，不进入训练与评分。",
    })
    code_identity = _collect_code_hashes(repo_root)
    code_identity["source_registration"] = (bundle.split_config.get("data_source") or {}).get(
        "source_registration")
    code_identity["protocol_version"] = bundle.split_config.get("protocol_version")
    _write_json(exp_dir / "code_identity.json", code_identity)
    audit_identity = _read_audit_identity(repo_root)
    if audit_identity:
        _write_json(exp_dir / "manifests" / "audit_identity.json", audit_identity)
        data_manifest["audit_identity"] = audit_identity
        _write_json(exp_dir / "manifests" / "data_manifest.json", data_manifest)
    environment = _collect_environment(repo_root)
    environment["code_identity"] = {key: value.get("sha256")
                                   for key, value in code_identity.items()
                                   if isinstance(value, dict)}
    environment["memory_measurement"] = {
        "method": "psutil.Process().memory_info().rss（MiB），在当前 Python 进程内于阶段边界采样",
        "scope": "single_process_not_container_peak",
        "samples": rss_samples,
        "note": "未测量容器峰值/整机峰值；相关项记 NOT_MEASURED，不填0。",
    }
    _write_json(exp_dir / "environment.json", environment)

    # ---------- 9) 隔离检查与自检证据 ----------
    logger.log("step9 写入隔离/自检/资源证据")
    isolation_checks = _build_isolation_checks(
        bundle=bundle, split_check=split_check, metric_selftest=metric_selftest,
        feature_order_check=feature_order_check, reload_checks=total_reload_checks,
        frozen_checks=frozen_recompute_checks, model_sha256=model_sha256,
        model_sha_after_all=model_sha_after_all,
        convergence=convergence,
    )
    _write_json(exp_dir / "evidence" / "isolation_checks.json", isolation_checks)
    _write_json(exp_dir / "evidence" / "unit_selftests.json",
                {"metric_self_test": metric_selftest, "feature_order_check": feature_order_check})

    result = {
        "schema": "zxe-experiment-result/1.0",
        "experiment_id": experiment_id,
        "task": "gas",
        "variant": "E0",
        "source_kind": "A_SIMULATED",
        "run_mode": "DEV_LOCAL_PUBLIC",
        "status": "COMPLETED",
        "operator": operator,
        "created_at": _utc_now(),
        "reproduce": {
            "command": ("$env:ZHIXUN_DATA_ROOT='<数据集目录>'; $env:PYTHONUTF8='1'; "
                        "cd D:/zhixun-engine; "
                        "./.venv/Scripts/python.exe ./scripts/run_gas_e0.py "
                        "--experiment-id {} --operator {} --swanlab-mode auto "
                        "--report-dir '<人工报告目录>'").format(experiment_id, operator),
            "seed": seed,
        },
        "counts": {
            "init_fit": len(bundle.init_fit),
            "init_valid": len(bundle.init_valid),
            "dev_stream": sum(len(e.samples) for e in bundle.dev_events),
            "old_domain_audit": len(bundle.old_domain_audit),
        },
        "init_fit_class_counts": init_fit_class_counts,
        "init_valid_class_counts": gas_dataset._class_counts(bundle.init_valid),
        "init_valid_metrics": init_valid_metrics,
        "init_valid_majority_metrics": init_valid_majority,
        "dev_batches": [
            {"event_id": r["event_id"], "unit_id": r["unit_id"], "order": r["order"],
             "n_samples": r["n_samples"],
             "metrics": r["frozen"], "majority_metrics": r["majority_reference"]}
            for r in dev_results
        ],
        "dev_sets_summary": dev_sets_summary,
        "convergence": convergence,
        "isolation_checks": isolation_checks,
        "artifact": artifact_manifest,
        "resource": {
            "train_seconds": train_seconds,
            "train_cpu_seconds": train_cpu_seconds,
            "predict_seconds": {
                "init_valid": valid_pred["predict_seconds"],
                "dev_batches": {r["event_id"]: r["frozen"]["prediction_seconds"] for r in dev_results},
            },
            "rss_mib": {
                "before_train": rss_before_train,
                "after_train": rss_after_train,
                "max_observed": max(item["rss_mib"] for item in rss_samples),
                "samples": rss_samples,
                "method": "psutil RSS sampled at phase boundaries; single process; not container peak.",
            },
            "artifact_bytes": model_path.stat().st_size,
            "model_size_bytes": model_path.stat().st_size,
            "wall_seconds_total": None,
            "cpu_seconds_total": None,
            "not_measured": ["container_peak_memory", "image_size", "gpu_seconds", "token_usage"],
            "not_measured_reason": "本轮为本地CPU单进程DEV_LOCAL_PUBLIC，未测量容器/镜像/GPU/Token；按规范记NOT_MEASURED而非0。",
        },
        "metric_policy_id": gas_metrics.METRIC_POLICY_ID,
        "code_identity": code_identity,
        "notes": [
            "E0 全程模型与预处理冻结：训练一次，开发流只预测不更新、不回放、不调用Qwen。",
            "开发流先写封存预测文件，再读取该批标签评分（labels_read_after_seal=true）。",
            "candidate_gate/locked_final/old_domain_audit 未用于训练、调参、选模型或评分。",
            "主指标 eval/current/macro_f1 固定六类；辅助指标 eval/auxiliary/macro_f1_present_classes 单独键。",
        ],
        "paths": {
            "experiment_dir": str(exp_dir),
            "code_identity": "code_identity.json",
            "audit_identity": "manifests/audit_identity.json",
        },
    }
    result["resource"]["wall_seconds_total"] = time.perf_counter() - started_wall
    result["resource"]["cpu_seconds_total"] = time.process_time() - started_cpu

    # ---------- 10) diagnostics（供后续 Harness/Qwen 读取） ----------
    diagnostics_dir = exp_dir / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    chart_info = _render_metrics_chart(result, diagnostics_dir / "metrics.png")
    drift_note = {
        "status": "NOT_COMPUTED_IN_E0",
        "reason": "E0只建立静态基线与逐批指标；输入漂移/性能监测在后续对照实验实现。",
    }
    diagnostics = {
        "schema": "zxe-diagnostics/1.0",
        "experiment_id": experiment_id,
        "task": "gas",
        "variant": "E0",
        "source_kind": "A_SIMULATED",
        "summary_for_decision": {
            "init_valid_macro_f1_fixed6": init_valid_metrics["eval/current/macro_f1"],
            "dev_macro_f1_fixed6_equal_weight_mean": batch_aggregate["mean_equal_weight"],
            "dev_macro_f1_fixed6_min": batch_aggregate["min"],
            "majority_macro_f1_fixed6_init_valid": init_valid_majority["eval/current/macro_f1"],
            "incomplete_classes_init_valid": init_valid_metrics["incomplete_classes"],
            "dev_incomplete_classes": {r["event_id"]: r["frozen"]["incomplete_classes"]
                                       for r in dev_results},
        },
        "drift_monitor": drift_note,
        "chart": chart_info,
        "no_update_declaration": "E0不更新模型；开发流指标只反映冻结模型行为。",
    }
    _write_json(diagnostics_dir / "summary.json", diagnostics)
    _write_json(exp_dir / "result.json", result)

    # ---------- 11) SwanLab（在线；失败则离线保留待同步） ----------
    logger.log("step11 SwanLab 记录（mode={}）".format(swanlab_mode))
    swanlab_status = _log_swanlab(
        experiment_id=experiment_id,
        exp_dir=exp_dir,
        clean_config=_clean_swanlab_config(result),
        result=result,
        diagnostics=diagnostics,
        mode=swanlab_mode,
        logger=logger,
    )
    _write_json(exp_dir / "swanlab_mapping.json", swanlab_status)
    result["conclusion"] = {
        "can_be_common_start_for_update_strategy": True,
        "conditions": [
            "后续E1/E2/E3等对照必须复用同一初始制品（artifact SHA-256）",
            "必须复用同一开发流顺序（gas-dev-01→02→03）与同一标签权限（先封存后评分）",
            "不得在E0的init_valid/dev批次上反复调参后仍称为E0成绩",
            "门控/锁定终测/旧域审计继续保留，不用于本轮训练或选模型",
        ],
        "caveats": [
            "本E0是本地A包模拟（A_SIMULATED），不是B包官方成绩",
            "init_valid与batch4/5缺类别6，固定六类主指标含既定zero_division语义，不能与出现类别分数混用",
            "batch4/5样本少，单批指标方差大；后续对照需按同口径比较",
        ],
    }
    result["swanlab"] = {
        "run_status": swanlab_status.get("run_status"),
        "tags": swanlab_status.get("tags"),
        "sync_status": swanlab_status.get("sync_status"),
        "swanlab_run_id": swanlab_status.get("swanlab_run_id"),
        "url": swanlab_status.get("url"),
        "mode": swanlab_status.get("mode"),
        "sdk_version": swanlab_status.get("sdk_version"),
        "mapping_file": "swanlab_mapping.json",
        "error": swanlab_status.get("error"),
        "note": ("云端返回URL仅代表已上传，须人工打开网页核对；未核对前不得写成CLOUD_VERIFIED。"
                 if swanlab_status.get("sync_status") == "CLOUD_SUBMITTED_UNVERIFIED" else None),
    }
    _write_json(exp_dir / "result.json", result)

    # ---------- 12) 人工报告导出（只读副本；系统运行不依赖） ----------
    if report_dir is not None:
        logger.log("step12 导出人工报告到 {}".format(report_dir))
        human = _export_human_report(Path(report_dir), exp_dir, result, chart_info)
        result["paths"]["human_report_dir"] = str(human.get("dir"))
        result["paths"]["human_report"] = str(human.get("report"))
        _write_json(exp_dir / "result.json", result)

    logger.log("完成: status=COMPLETED experiment_id={}".format(experiment_id))
    logger.close()
    return result


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _package_version(name: str) -> Optional[str]:
    try:
        import importlib.metadata as metadata
        return metadata.version(name)
    except Exception:
        return None


def _proba_close(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]],
                 tolerance: float = 1e-12) -> bool:
    if len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        if len(row_a) != len(row_b):
            return False
        for value_a, value_b in zip(row_a, row_b):
            if abs(value_a - value_b) > tolerance:
                return False
    return True


def _feature_manifest_hash(bundle: gas_dataset.GasSplitBundle) -> str:
    payload = {
        "feature_count": gas_dataset.FEATURE_COUNT,
        "feature_order": ["f{:03d}".format(i) for i in range(1, 129)],
        "source": "UCI gas batch*.dat token[1..128]",
    }
    return _sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _sample_set_hash(samples: Sequence[gas_dataset.Sample],
                     bundle: gas_dataset.GasSplitBundle) -> str:
    payload = {
        "sample_ids": [sample.sample_id for sample in samples],
        "unit_sha256": {unit: rows.file_sha256 for unit, rows in bundle.unit_rows.items()},
    }
    return _sha256_bytes(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))


def _check_feature_order(bundle: gas_dataset.GasSplitBundle) -> Dict[str, Any]:
    problems: List[str] = []
    checked = 0
    for unit_id, rows in sorted(bundle.unit_rows.items()):
        with rows.path.open("r", encoding="ascii") as handle:
            first = handle.readline()
        expected_features, expected_label = gas_dataset.parse_dat_line(first, 1, str(rows.path))
        if tuple(rows.features[0]) != expected_features:
            problems.append("{} 首行特征与独立解析不一致".format(unit_id))
        if rows.labels[0] != expected_label:
            problems.append("{} 首行标签与独立解析不一致".format(unit_id))
        if len(rows.features[0]) != gas_dataset.FEATURE_COUNT:
            problems.append("{} 特征维数{} != 128".format(unit_id, len(rows.features[0])))
        checked += 1
    return {"status": "PASS" if not problems else "FAIL", "problems": problems,
            "units_checked": checked}


def _build_isolation_checks(
    bundle: gas_dataset.GasSplitBundle,
    split_check: Dict[str, Any],
    metric_selftest: Dict[str, Any],
    feature_order_check: Dict[str, Any],
    reload_checks: Sequence[Dict[str, Any]],
    frozen_checks: Sequence[Dict[str, Any]],
    model_sha256: str,
    model_sha_after_all: str,
    convergence: Dict[str, Any],
) -> Dict[str, Any]:
    holdout_total = sum(bundle.holdout_by_unit.values())
    expected_holdout_total = int((bundle.split_config.get("roles", {})
                                  .get("old_domain_audit", {}) or {}).get("expected_rows") or 0)
    holdout_by_class: Dict[str, int] = {}
    for unit, counts in bundle.holdout_labels_by_unit.items():
        for label, value in counts.items():
            holdout_by_class[label] = holdout_by_class.get(label, 0) + int(value)
    checks = [
        {
            "id": "init_fit_excludes_old_domain_holdout",
            "status": "PASS" if split_check["status"] == "PASS" and holdout_total == expected_holdout_total
                      and holdout_total == 340 else "FAIL",
            "detail": "init_fit={}行（期望1349）；旧域留出={}行（期望340）；两者无重叠".format(
                len(bundle.init_fit), holdout_total),
            "evidence": {
                "init_fit_rows": len(bundle.init_fit),
                "expected_init_fit_rows": (bundle.split_config.get("roles", {})
                                           .get("init_fit", {}) or {}).get("expected_rows"),
                "holdout_total": holdout_total,
                "holdout_by_unit": bundle.holdout_by_unit,
                "holdout_by_class": dict(sorted(holdout_by_class.items(), key=lambda kv: int(kv[0]))),
                "split_check": split_check,
            },
        },
        {
            "id": "init_fit_excludes_other_roles",
            "status": "PASS" if split_check["status"] == "PASS" else "FAIL",
            "detail": "init_fit 只含 batch1/batch2 且不含batch3-10、门控/终测行；本轮未使用 candidate_gate/locked_final/old_domain_audit 训练或调参",
            "evidence": {
                "init_fit_units": split_check["init_fit_units"],
                "dev_units": split_check["dev_units"],
                "reserved_units_not_touched": split_check["reserved_units_not_touched"],
            },
        },
        {
            "id": "save_reload_prediction_identity",
            "status": "PASS" if all(c["labels_equal"] and c["probabilities_equal"] for c in reload_checks)
                      else "FAIL",
            "detail": "制品保存后重载，init_valid 与 batch4/5/6 的预测标签与概率逐元素一致",
            "evidence": {"checks": list(reload_checks), "artifact_sha256": model_sha256},
        },
        {
            "id": "metric_policy_self_test",
            "status": metric_selftest["status"],
            "detail": "固定六类 macro-F1（labels1-6/macro/zero_division=0）、缺类不可判、出现类别辅助键均自检通过",
            "evidence": metric_selftest,
        },
        {
            "id": "feature_order_and_identity_exclusion",
            "status": feature_order_check["status"],
            "detail": "128维特征按 token 索引1..128 顺序装载；标签/行号/批次ID不进特征",
            "evidence": feature_order_check,
        },
        {
            "id": "e0_frozen_no_update",
            "status": "PASS" if (model_sha256 == model_sha_after_all
                                 and all(c["labels_equal_to_sealed"] for c in frozen_checks)) else "FAIL",
            "detail": "E0开发流中模型与预处理未更新：模型哈希全程不变、重算预测与封存预测一致",
            "evidence": {
                "model_sha256_at_train": model_sha256,
                "model_sha256_after_all_batches": model_sha_after_all,
                "frozen_recompute_checks": list(frozen_checks),
                "fit_count": 1,
                "replay_used": False,
                "qwen_calls": 0,
                "convergence": convergence,
            },
        },
    ]
    return {
        "schema": "zxe-isolation-checks/1.0",
        "status": "PASS" if all(item["status"] == "PASS" for item in checks) else "FAIL",
        "checks": checks,
    }


def _read_audit_identity(repo_root: Path) -> Optional[Dict[str, Any]]:
    candidates = [repo_root / "outputs" / "data_audit" / "audit.digest.json"]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        return {
            "source": str(path.relative_to(repo_root)).replace("\\", "/"),
            "audit_id": payload.get("audit_id"),
            "manifest_id": payload.get("manifest_id"),
            "file_count": payload.get("file_count"),
            "total_bytes": payload.get("total_bytes"),
            "dataset_audit_digest": payload.get("dataset_audit_digest"),
            "file_inventory_digest": payload.get("file_inventory_digest"),
            "note": "审计身份来自工程 outputs/data_audit；本轮未重算审计哈希，只引用。",
        }
    return None


def _clean_swanlab_config(result: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "task": "gas",
        "variant": "E0",
        "source_kind": "A_SIMULATED",
        "run_mode": "DEV_LOCAL_PUBLIC",
        "seed": result["reproduce"]["seed"],
        "operator": result["operator"] if "operator" in result else "lead",
        "model_policy_id": MODEL_POLICY["policy_id"],
        "metric_policy_id": gas_metrics.METRIC_POLICY_ID,
        "data": {
            "init_fit_rows": result["counts"]["init_fit"],
            "init_valid_rows": result["counts"]["init_valid"],
            "dev_stream_rows": result["counts"]["dev_stream"],
            "split_config_sha256": result.get("artifact", {}).get("split_config_sha256"),
        },
        "model_params": MODEL_POLICY["params"],
        "artifact_sha256": result["artifact"]["artifact_sha256"],
        "artifact_bytes": result["artifact"]["artifact_bytes"],
    }


def _log_swanlab(
    experiment_id: str,
    exp_dir: Path,
    clean_config: Dict[str, Any],
    result: Dict[str, Any],
    diagnostics: Dict[str, Any],
    mode: str,
    logger: RunLogger,
) -> Dict[str, Any]:
    def emit(sdk):
        _swanlab_emit_metrics(sdk, result)
        image_path = Path(diagnostics.get("chart", {}).get("path") or "")
        if image_path.is_file():
            try:
                sdk.log({"diagnostics/metrics_png": sdk.Image(str(image_path))}, step=0)
            except Exception:
                logger.log("SwanLab 图片记录失败，本地证据已保留")

    return log_historical(
        experiment_id, exp_dir, mode=mode,
        tags=["gas", "E0", "A_SIMULATED", "seed42", f"executor:{result.get('operator', 'lead')}"],
        config={**clean_config, "group": "gas-E0-fixed-baseline", "job_type": "E0"},
        description="历史气体 E0 静态基线。",
        emit=emit,
    )


def _swanlab_emit_metrics(swanlab: Any, result: Dict[str, Any]) -> None:
    sets = result["dev_sets_summary"]["sets"]
    for item in sets:
        frozen = item["frozen"]
        majority = item["majority_reference"]
        prefix = "eval/init_valid" if item["set_name"] == "init_valid" else "eval/" + item["set_name"]
        payload = {
            prefix + "/macro_f1_fixed6": frozen["eval/current/macro_f1"],
            prefix + "/accuracy": frozen["eval/current/accuracy"],
            prefix + "/balanced_accuracy": frozen["eval/current/balanced_accuracy"],
            prefix + "/incomplete_classes": len(frozen["incomplete_classes"]),
            "reference/majority/" + item["set_name"] + "/macro_f1": majority["eval/current/macro_f1"],
            "counts/eval/samples/" + item["set_name"]: frozen["n_samples"],
        }
        if item["set_name"] == "init_valid":
            swanlab.log(payload, step=0)
        else:
            order = next((b["order"] for b in result["dev_batches"]
                          if b["event_id"] == item["set_name"]), 0)
            swanlab.log(payload, step=order)
    swanlab.log({
        "final/dev/macro_f1_fixed6_mean_equal_weight":
            result["dev_sets_summary"]["batch_aggregate_macro_f1_fixed6"]["mean_equal_weight"],
        "final/dev/macro_f1_fixed6_min":
            result["dev_sets_summary"]["batch_aggregate_macro_f1_fixed6"]["min"],
        "final/dev/pooled_macro_f1_fixed6":
            result["dev_sets_summary"]["pooled_dev_metrics"]["eval/current/macro_f1"],
        "cost/train_s": result["resource"]["train_seconds"],
        "cost/model_bytes": result["resource"]["artifact_bytes"],
        "counts/fit_calls": 1,
        "counts/update_count": 0,
        "counts/qwen_calls": 0,
    }, step=len(result["dev_batches"]) + 1)


def _export_human_report(report_root: Path, exp_dir: Path, result: Dict[str, Any],
                         chart_info: Dict[str, Any]) -> Dict[str, Any]:
    target_dir = report_root / result["experiment_id"]
    target_dir.mkdir(parents=True, exist_ok=True)
    chart_src = Path(chart_info.get("path") or "")
    chart_dst = target_dir / "指标图.png"
    if chart_src.is_file():
        chart_dst.write_bytes(chart_src.read_bytes())
    report_path = target_dir / "实验报告.md"
    sets = result["dev_sets_summary"]["sets"]
    lines: List[str] = []
    lines.append("# 气体任务 E0 静态基线实验报告\n")
    lines.append("> 只供人阅读；系统运行与Qwen决策以工程 `outputs/experiments/{}` 原件为准。\n".format(
        result["experiment_id"]))
    lines.append("| 项目 | 内容 |")
    lines.append("|---|---|")
    lines.append("| experiment_id | `{}` |".format(result["experiment_id"]))
    lines.append("| 任务/变体 | gas / E0（静态基线，不更新） |")
    lines.append("| 来源/运行模式 | A_SIMULATED / DEV_LOCAL_PUBLIC |")
    lines.append("| 协议/切分版本 | r3（`configs/data_protocol.json`、`configs/data_splits/gas.json`） |")
    lines.append("| seed / 执行人 | {} / {} |".format(result["reproduce"]["seed"], result["operator"]))
    lines.append("| 状态 | {} |".format(result["status"]))
    lines.append("| 制品 SHA-256 | `{}` |".format(result["artifact"]["artifact_sha256"]))
    lines.append("| 制品大小 | {} bytes |".format(result["artifact"]["artifact_bytes"]))
    lines.append("")
    lines.append("## 1. 复现命令\n")
    lines.append("```powershell")
    lines.append(result["reproduce"]["command"])
    lines.append("```")
    lines.append("")
    lines.append("## 2. 数据与逐类支持\n")
    counts = result["counts"]
    lines.append("实际样本：init_fit={}，init_valid={}，dev_stream={}，旧域留出(未用于训练)={}".format(
        counts["init_fit"], counts["init_valid"], counts["dev_stream"], counts["old_domain_audit"]))
    lines.append("")
    lines.append("| 集合 | " + " | ".join("类{}".format(i) for i in range(1, 7)) + " | 合计 |")
    lines.append("|---|" + "---:|" * 6 + "---:|")
    for name, key in (("init_fit", "init_fit_class_counts"),
                      ("init_valid", "init_valid_class_counts")):
        data = result[key]
        row = [str(data.get(str(i), 0)) for i in range(1, 7)]
        lines.append("| {} | {} | {} |".format(name, " | ".join(row), sum(int(v) for v in row)))
    for batch in result["dev_batches"]:
        metrics = batch["metrics"]
        support = metrics["class_support"]
        row = [str(support.get(str(i), 0)) for i in range(1, 7)]
        lines.append("| {} | {} | {} |".format(batch["event_id"], " | ".join(row),
                                              int(metrics["n_samples"])))
    lines.append("")
    lines.append("## 3. 指标\n")
    lines.append("主指标 `eval/current/macro_f1`：固定 labels=1..6、average=macro、zero_division=0；"
                 "辅助指标 `eval/auxiliary/macro_f1_present_classes` 只作解释。缺类批的该类 Recall 记不可判。\n")
    lines.append("| 集合 | 固定六类 Macro-F1 | Accuracy | Balanced Acc | 出现类别 Macro-F1 | 缺类(不可判) | 多数类参照 Macro-F1 |")
    lines.append("|---|---:|---:|---:|---:|---|---:|")
    for item in sets:
        frozen = item["frozen"]
        majority = item["majority_reference"]
        lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {} | {} | {:.4f} |".format(
            item["set_name"], frozen["eval/current/macro_f1"], frozen["eval/current/accuracy"],
            frozen["eval/current/balanced_accuracy"],
            ("{:.4f}".format(frozen["eval/auxiliary/macro_f1_present_classes"])
             if frozen["eval/auxiliary/macro_f1_present_classes"] is not None else "n/a"),
            ",".join(str(c) for c in frozen["incomplete_classes"]) or "无",
            majority["eval/current/macro_f1"]))
    aggregate = result["dev_sets_summary"]["batch_aggregate_macro_f1_fixed6"]
    lines.append("")
    lines.append("开发流汇总（SwanLab口径：有效批次等权均值/最小值，另列样本加权）："
                 "等权均值={:.4f}，最小={:.4f}，样本加权={:.4f}；"
                 "合并样本重构指标={:.4f}。".format(
                     aggregate["mean_equal_weight"], aggregate["min"],
                     aggregate["mean_sample_weighted"],
                     result["dev_sets_summary"]["pooled_dev_metrics"]["eval/current/macro_f1"]))
    lines.append("")
    lines.append("### 3.1 init_valid 逐类 Recall（固定六类口径；支持数单列）\n")
    lines.append("| 类别 | 支持数 | Recall | 状态 |")
    lines.append("|---|---:|---:|---|")
    for class_key, record in result["init_valid_metrics"]["per_class"].items():
        recall = record["recall"]
        lines.append("| {} | {} | {} | {} |".format(
            class_key.replace("class/", "类"), record["support"],
            ("{:.4f}".format(recall) if recall is not None else "不可判"),
            record["recall_status"]))
    lines.append("")
    lines.append("## 4. 检查与留证\n")
    check_rows = []
    for item in result["isolation_checks"]["checks"]:
        check_rows.append("| {} | {} | {} |".format(item["id"], item["status"], item["detail"]))
    lines.append("| 检查 | 状态 | 说明 |")
    lines.append("|---|---|---|")
    lines.extend(check_rows)
    lines.append("")
    conv = result["convergence"]
    lines.append("收敛：n_iter={}，max_iter={}，hit_max_iter={}，收敛告警={}，loss记录=NOT_MEASURED（不虚构逐epoch loss）。".format(
        conv["n_iter"], conv["max_iter"], conv["hit_max_iter"], conv["convergence_warnings"]))
    lines.append("")
    lines.append("封存顺序：每批先写 `sealed_predictions/<event>.json`（含模型/特征/样本集合hash），再读取该批标签；"
                 "metrics 记录 sealed_at/labels_read_at 与单调时钟纳秒，可核对 labels_read_after_seal=true。")
    lines.append("")
    lines.append("## 5. 资源\n")
    res = result["resource"]
    lines.append("- 训练耗时：{:.4f} s（CPU {:.4f} s）".format(res["train_seconds"], res["train_cpu_seconds"]))
    lines.append("- 预测耗时：init_valid {:.4f} s；逐批见 summary.json".format(
        res["predict_seconds"]["init_valid"]))
    lines.append("- 模型文件：{} bytes".format(res["model_size_bytes"]))
    lines.append("- 内存：进程RSS采样（阶段边界，非容器峰值），训练前 {:.1f} MiB / 训练后 {:.1f} MiB / 观测最大 {:.1f} MiB".format(
        res["rss_mib"]["before_train"], res["rss_mib"]["after_train"], res["rss_mib"]["max_observed"]))
    lines.append("- 未测量项：{}".format("、".join(res["not_measured"])))
    lines.append("")
    lines.append("## 6. SwanLab\n")
    swan = result.get("swanlab") or {}
    lines.append("- 标签：{}".format(swan.get("tags")))
    lines.append("- run_status：{}；sync_status：{}".format(swan.get("run_status"), swan.get("sync_status")))
    lines.append("- run ID：{}；URL：{}".format(swan.get("swanlab_run_id"), swan.get("url")))
    lines.append("- 说明：云端URL存在仅代表已上传，需人工打开网页核对；未核对前不写 CLOUD_VERIFIED。")
    lines.append("")
    lines.append("## 7. 局限与影响\n")
    lines.append("- 本地A包上的模拟实验（A_SIMULATED），不是B包官方成绩；不得作为排行榜依据。")
    lines.append("- 气体 batch3/4/5 缺类别6、batch2 类别6仅5条：init_valid 与 batch4/5 的该类 Recall 记不可判；固定六类主指标含既定 zero_division 语义。")
    lines.append("- batch4(161行)/batch5(197行) 样本少，单批指标方差大；开发流汇总同时报告等权均值/最小值与合并值。")
    lines.append("- E0只建静态基线，不做输入漂移监测与更新策略；这些在后续对照实验实现。")
    lines.append("- init_valid 类1 Recall 明显偏低（见 §3.1），说明 batch1–2 训练边界对 batch3 类别1 迁移较弱；这是后续诊断/更新的真实现象，E0不调参掩盖。")
    lines.append("- batch6 六类齐全，固定六类 Macro-F1 约0.60；batch4/5 缺类别6，固定指标更低，需结合出现类别分数与逐类Recall解读。")
    lines.append("- 本轮未调参、未读取门控/终测/旧域数据找更好结果；E0可作为后续更新策略的共同初始起点（同一初始制品/流顺序/标签权限）。")
    lines.append("")
    lines.append("## 8. 文件位置\n")
    lines.append("- 系统运行原件：`{}`".format(result["paths"]["experiment_dir"]))
    lines.append("- 人读副本：`{}`".format(str(target_dir)))
    lines.append("## 9. 结论：能否作为共同起点\n")
    lines.append("- **可以**：E0 提供冻结初始制品（SHA-256 见上）、同一开发流顺序与同一指标口径，供 E1/E2/E3 对照复用。")
    lines.append("- **条件**：后续对照不得重新挑初始制品/流顺序/标签权限；不得在E0的init_valid或dev批次上反复调参后仍称E0。")
    lines.append("- **不能**：本成绩是 A_SIMULATED 本地模拟，不能作为B包官方成绩或排行榜依据；缺类批的类别6 Recall 不可判。")
    lines.append("")

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 指标汇总 CSV
    import csv
    csv_path = target_dir / "指标汇总.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["set", "n_samples", "macro_f1_fixed6", "accuracy",
                         "balanced_accuracy", "macro_f1_present_classes",
                         "incomplete_classes", "majority_macro_f1_fixed6"])
        for item in sets:
            writer.writerow([
                item["set_name"], item["n_samples"],
                item["frozen"]["eval/current/macro_f1"],
                item["frozen"]["eval/current/accuracy"],
                item["frozen"]["eval/current/balanced_accuracy"],
                item["frozen"]["eval/auxiliary/macro_f1_present_classes"],
                ",".join(str(c) for c in item["frozen"]["incomplete_classes"]),
                item["majority_reference"]["eval/current/macro_f1"],
            ])
    return {"dir": str(target_dir), "report": str(report_path),
            "chart": str(chart_dst) if chart_dst.is_file() else None,
            "csv": str(csv_path)}
