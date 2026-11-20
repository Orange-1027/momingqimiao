"""气体 batch6「甲苯→乙醛」错分专项预注册对照（A_SIMULATED / DEV_REPLAY）。

同起点（r2 晋升冠军候选1）、同一拟合范围（init_fit + batch3–5）、同步数
（5 epoch、lr=0.003、bs=128），只改变拟合样本组成：
- control：全量均匀续训；
- targeted：甲苯 class6 ×4、乙醛 class4 ×2、乙醇 class1 降权的确定性重采样。

batch6（gas-mlp-dev-04）只做评估：先对 E0/冠军/两个候选**全部封存预测**，封存核验通过后
才读取 batch6 标签。batch9/10 永不打开；不调用真实 Qwen/网络；不写云端。

证据：outputs/experiments/d4-gas-batch6/<run-id>/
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
from typing import Any, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from zhixun_engine.harness import data_source as ds_mod  # noqa: E402
from zhixun_engine.harness.mlp_e0e2 import metric_view  # noqa: E402
from zhixun_engine.harness.mlp_e0e2_full import (  # noqa: E402
    train_full_layer_candidate,
)
from zhixun_engine.tasks.gas import metrics as gas_metrics  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402

PLAN = REPO_ROOT / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
PREREG = REPO_ROOT / "configs" / "data_splits" / "gas_batch6_acetald_r1.json"
R2_RUN = (REPO_ROOT / "outputs" / "experiments" / "d1-mlp-e0e2"
          / "gas-mlp-e0e2-full-20261111T202231Z-c9782883")
OUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "d4-gas-batch6"
FIT_EVENTS = ("gas-mlp-dev-01", "gas-mlp-dev-02", "gas-mlp-dev-03")
EVAL_EVENT = "gas-mlp-dev-04"
LOCKED = ("gas.batch9", "gas.batch10")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _run_id() -> str:
    return "gas-batch6-acetald-{}-{}".format(
        _stamp(), hashlib.sha256(str(time.time()).encode()).hexdigest()[:8])


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(payload: Any) -> str:
    return _sha256_bytes(json.dumps(payload, ensure_ascii=False,
                                    sort_keys=True).encode("utf-8"))


def _seal_predictions(*, out_dir: Path, model_id: str, model_sha: str,
                      event_id: str, sample_ids: Sequence[str],
                      feature_hash: str, prediction: Mapping[str, Any]
                      ) -> Dict[str, Any]:
    payload = {
        "schema": "zxe-batch6-prediction-seal/1.0",
        "seal_id": "seal-{}-{}".format(event_id, model_id),
        "event_id": event_id, "model_id": model_id, "model_sha256": model_sha,
        "sample_ids": [str(item) for item in sample_ids],
        "predicted_labels": [int(value) for value in prediction["predictions"]],
        "probabilities": [[round(float(v), 12) for v in row]
                          for row in prediction["probabilities"]],
        "classes": list(prediction.get("classes") or []),
        "feature_hash": feature_hash,
        "label_available": False,
        "sealed_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
    }
    path = out_dir / "seals" / "{}.json".format(model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    path.write_bytes(body + b"\n")
    return {"path": str(path), "file_sha256": _sha256_file(path),
            "content_sha256": _sha256_bytes(body), "payload": payload}


def _class_weights(labels: Sequence[int]) -> Dict[int, float]:
    return {1: 0.5, 2: 1.0, 3: 1.0, 4: 2.0, 5: 1.0, 6: 4.0}


def _weighted_selection(rows: Sequence[Mapping[str, Any]],
                        total: int) -> List[Dict[str, Any]]:
    """确定性类别加权重采样：保持总样本数不变（步数不变），只改变组成。"""

    weights = _class_weights([int(row["label"]) for row in rows])
    by_class: Dict[int, List[Dict[str, Any]]] = {}
    for row in rows:
        by_class.setdefault(int(row["label"]), []).append(dict(row))
    for label, items in by_class.items():
        items.sort(key=lambda item: hashlib.sha256(
            "batch6:{}".format(item["sample_id"]).encode()).hexdigest())
    effective = {label: len(items) * weights.get(label, 1.0)
                 for label, items in by_class.items()}
    scale = total / sum(effective.values())
    quotas = {label: int(round(value * scale))
              for label, value in effective.items()}
    diff = total - sum(quotas.values())
    order = sorted(quotas, key=lambda label: (abs(diff), label))
    index = 0
    while diff != 0 and order:
        label = order[index % len(order)]
        quotas[label] += 1 if diff > 0 else -1
        diff += -1 if diff > 0 else 1
        index += 1
        order = [item for item in order if quotas[item] > 0] or order
    selected: List[Dict[str, Any]] = []
    for label in sorted(quotas):
        items = by_class.get(label) or []
        need = quotas[label]
        if need <= 0 or not items:
            continue
        for offset in range(need):
            selected.append(items[offset % len(items)])
    selected = selected[:total]
    return selected


def _train_candidate(*, context: Mapping[str, Any], parent: Path,
                     selection: Mapping[str, Any], candidate_id: str,
                     work_dir: Path, worker_python: Path) -> Dict[str, Any]:
    # 用官方全层续训代码训练；样本集由调用方给定（同起点/同步数）
    import math as _math
    import numpy as np

    engine = context["engine"]
    package = context["package"]
    parent_handle = engine.load(parent)
    parent_summary = parent_handle["summary"]
    features = list(selection["selected_features"])
    labels = list(selection["selected_labels"])
    x = np.asarray([[float(v) for v in row] for row in features],
                   dtype=np.float64)
    y = np.asarray([int(v) - 1 for v in labels], dtype=np.int64)
    epochs, learning_rate, batch_size = 5, 0.003, 128
    expected_steps = int(parent_summary["steps"]) + epochs * int(
        _math.ceil(len(x) / batch_size))
    expected_epochs = int(parent_summary["epochs"]) + epochs
    parent_sha = _sha256_file(parent)
    work_dir.mkdir(parents=True, exist_ok=True)
    fit_x = work_dir / "fit_x.npy"
    fit_y = work_dir / "fit_y.npy"
    np.save(fit_x, x)
    np.save(fit_y, y)
    source_sha = mlp_head.official_source_sha256_from_m0(context["m0"], "A")
    output = work_dir / "candidate-worker.npz"
    job = mlp_head_strategy.full_layer_training_job(
        baseline_dir=engine.baseline_dir, source_sha256=source_sha,
        parent_checkpoint=parent, parent_sha256=parent_sha,
        fit_x_path=fit_x, fit_y_path=fit_y, epochs=epochs,
        learning_rate=learning_rate,
        expected_meta={
            "hidden": int(parent_summary["hidden"]),
            "seed": int(parent_summary["seed"]),
            "parameter_count": int(parent_summary["parameter_count"]),
            "batch_size": batch_size,
            "steps": int(parent_summary["steps"]),
            "epochs": int(parent_summary["epochs"]),
            "classes": list(context["classes"]),
            "feature_paths": list(context["feature_paths"])},
        output_checkpoint=output,
        report_path=work_dir / "worker_report.json")
    report = mlp_head_strategy.spawn_full_layer_worker(
        worker_python=worker_python, repo_root=REPO_ROOT, job=job,
        job_path=work_dir / "worker_job.json")
    raw = output.read_bytes()
    sha = _sha256_bytes(raw)
    if sha != report["checkpoint_sha256"]:
        raise RuntimeError("候选摘要与 worker 报告不一致")
    if int(report["steps_after"]) != expected_steps:
        raise RuntimeError("候选步数与同步数预算不一致")
    final = work_dir / "checkpoint.npz"
    final.write_bytes(raw)
    return {"candidate_id": candidate_id, "path": str(final), "sha256": sha,
            "steps_before": int(report["steps_before"]),
            "steps_after": int(report["steps_after"]),
            "epochs_after": int(report["epochs_after"]),
            "n_fit_samples": int(report["n_fit_samples"]),
            "n_classes": {str(label): int(count) for label, count in
                          zip(*np.unique(y, return_counts=True))},
            "worker": report, "training_seconds": None}


def _evaluate(*, context: Mapping[str, Any], checkpoint: Path,
              features: Sequence[Sequence[float]],
              labels: Sequence[int], set_name: str) -> Dict[str, Any]:
    engine = context["engine"]
    handle = engine.load(checkpoint)
    prediction = engine.predict(handle, features,
                                scratch_dir=checkpoint.parent / "predict")
    metrics = gas_metrics.compute_classification_metrics(
        list(labels), list(prediction["predictions"]), set_name)
    view = metric_view(metrics)
    c4 = view["classes"]["4"]
    c1 = view["classes"]["1"]
    c6 = view["classes"]["6"]
    n = int(view["n_samples"])
    support4 = int(c4["support"])
    support6 = int(c6["support"])
    cm = view["confusion_matrix"]
    c6_to_c4 = int(cm[5][3]) if len(cm) > 5 else 0
    c4_to_c1 = int(cm[3][0])
    return {
        "set_name": set_name,
        "checkpoint_sha256": _sha256_file(checkpoint),
        "n_samples": n,
        "macro_f1_fixed6": float(view["macro_f1_fixed6"]),
        "accuracy": float(view["accuracy"]),
        "class4_recall": c4["recall"],
        "class4_precision": float(c4["precision"]),
        "class4_false_alarm_rate": ((int(c4["predicted_support"]) -
                                     int(c4["true_positive"])) /
                                    (n - support4) if n > support4 else None),
        "class4_support": support4,
        "class6_support": support6,
        "class1_recall": c1["recall"],
        "class1_precision": float(c1["precision"]),
        "class6_to_class4": c6_to_c4,
        "class6_to_class4_rate": (c6_to_c4 / support6) if support6 else None,
        "class4_to_class1": c4_to_c1,
        "candidate_predictions": None,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--worker-python", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    args = parser.parse_args(argv)
    import os

    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    if not str(data_root):
        raise SystemExit("需要 --data-root / ZHIXUN_DATA_ROOT")
    worker_python = Path(args.worker_python or (
        REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe"))
    run_id = args.run_id or _run_id()
    out_dir = Path(args.out_root) / run_id
    if out_dir.exists():
        raise SystemExit("run 目录已存在: {}".format(out_dir))
    out_dir.mkdir(parents=True)
    for name in ("seals", "candidates", "work", "evidence"):
        (out_dir / name).mkdir()
    started = time.time()
    plan = _read_json(PLAN)
    prereg = _read_json(PREREG)
    prereg_sha = _sha256_file(PREREG)
    _write_json(out_dir / "preregistration.json",
                {"path": str(PREREG), "sha256": prereg_sha,
                 "payload": prereg})
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: Any = None) -> None:
        checks.append({"id": check_id, "ok": bool(ok), "detail": detail})

    context = mlp_head_strategy.build_official_context(
        REPO_ROOT, plan, worker_python, use_worker=True)
    engine = context["engine"]
    initial_path = Path(context["initial_path"])
    initial_sha = str(context["initial_sha"])
    champion_spec = prereg["start_artifact"]
    champion_path = REPO_ROOT / champion_spec["path"]
    champion_sha = _sha256_file(champion_path)
    add("champion_start_sha",
        champion_sha == champion_spec["sha256"], champion_sha)

    source = ds_mod.build_event_source(
        "real", plan, data_root, audit=ds_mod.FileAccessAudit())
    manifest = source.list_events()
    init_data = source.load_init_fit()
    add("startup_manifest_loaded", True, {"n_events": len(manifest)})
    fit_rows: List[Dict[str, Any]] = []
    for item in init_data["init_fit"]:
        fit_rows.append({"sample_id": str(item["sample_id"]),
                         "features": [float(v) for v in item["features"]],
                         "label": int(item["label"]),
                         "source_event_id": "init_fit"})
    fit_events: List[Dict[str, Any]] = []
    for event_id in FIT_EVENTS:
        begin = source.begin_event(event_id)
        feature_hash = ds_mod._feature_hash(list(begin["sample_ids"]),
                                            begin["features"])
        seal = {
            "seal_id": "fit-{}".format(event_id),
            "event_id": event_id, "model_sha256": initial_sha,
            "feature_hash": feature_hash,
            "n_samples": int(begin["n_samples"])}
        feedback = source.read_feedback(event_id, seal)
        for sample_id, features, label in zip(
                begin["sample_ids"], begin["features"], feedback["labels"]):
            fit_rows.append({"sample_id": str(sample_id),
                             "features": [float(v) for v in features],
                             "label": int(label),
                             "source_event_id": event_id})
        fit_events.append({"event_id": event_id,
                           "n_samples": int(begin["n_samples"]),
                           "label_sha256": feedback["label_sha256"]})
    add("fit_range_samples",
        len(fit_rows) == int(prereg["fit_range"]["n_samples"]),
        {"n": len(fit_rows), "events": fit_events})
    class_counts: Dict[str, int] = {}
    for row in fit_rows:
        class_counts[str(row["label"])] = class_counts.get(
            str(row["label"]), 0) + 1

    # -- 两个候选：同起点、同总数、同步数，只改样本组成 -----------------
    uniform_selection = {
        "selected_features": [row["features"] for row in fit_rows],
        "selected_labels": [row["label"] for row in fit_rows],
    }
    targeted_rows = _weighted_selection(fit_rows, len(fit_rows))
    targeted_selection = {
        "selected_features": [row["features"] for row in targeted_rows],
        "selected_labels": [row["label"] for row in targeted_rows],
    }
    targeted_counts: Dict[str, int] = {}
    for row in targeted_rows:
        targeted_counts[str(row["label"])] = targeted_counts.get(
            str(row["label"]), 0) + 1
    candidates: Dict[str, Any] = {}
    for spec, selection in (
            (prereg["candidates"][0], uniform_selection),
            (prereg["candidates"][1], targeted_selection)):
        candidate_id = spec["candidate_id"]
        candidate = _train_candidate(
            context=context, parent=champion_path, selection=selection,
            candidate_id=candidate_id,
            work_dir=out_dir / "candidates" / candidate_id,
            worker_python=worker_python)
        candidates[candidate_id] = candidate
    add("candidates_same_steps",
        len({item["steps_after"] for item in candidates.values()}) == 1,
        {key: item["steps_after"] for key, item in candidates.items()})
    add("candidates_same_sample_count",
        len({item["n_fit_samples"] for item in candidates.values()}) == 1,
        {key: item["n_fit_samples"] for key, item in candidates.items()})
    add("targeted_only_composition_changed",
        (targeted_counts != class_counts) and
        (candidates["control-uniform"]["sha256"] !=
         candidates["targeted-toluene-acetald"]["sha256"]),
        {"uniform": class_counts, "targeted": targeted_counts})

    # -- batch6：先封存全部模型预测，再读标签 ---------------------------
    eval_begin = source.begin_event(EVAL_EVENT)
    eval_features = [[float(v) for v in row] for row in eval_begin["features"]]
    eval_sample_ids = [str(item) for item in eval_begin["sample_ids"]]
    eval_feature_hash = ds_mod._feature_hash(eval_sample_ids, eval_features)
    models: Dict[str, Dict[str, Any]] = {}
    for model_id, checkpoint, sha in (
            ("E0-official", initial_path, initial_sha),
            ("r2-champion", champion_path, champion_sha),
            ("control-uniform", Path(candidates["control-uniform"]["path"]),
             candidates["control-uniform"]["sha256"]),
            ("targeted-toluene-acetald",
             Path(candidates["targeted-toluene-acetald"]["path"]),
             candidates["targeted-toluene-acetald"]["sha256"])):
        handle = engine.load(checkpoint)
        prediction = engine.predict(handle, eval_features,
                                    scratch_dir=out_dir / "work" / "predict"
                                    / model_id)
        seal = _seal_predictions(
            out_dir=out_dir, model_id=model_id, model_sha=sha,
            event_id=EVAL_EVENT, sample_ids=eval_sample_ids,
            feature_hash=eval_feature_hash, prediction=prediction)
        models[model_id] = {"checkpoint": str(checkpoint),
                            "sha256": sha, "seal": seal}
    add("all_model_seals_written", len(models) == 4,
        {key: value["seal"]["file_sha256"][:16]
         for key, value in models.items()})
    # 封存核验通过后才释放 batch6 标签
    e0_seal = models["E0-official"]["seal"]["payload"]
    verify_record = {
        "seal_id": e0_seal["seal_id"], "event_id": EVAL_EVENT,
        "model_sha256": e0_seal["model_sha256"],
        "feature_hash": e0_seal["feature_hash"],
        "seal_path": models["E0-official"]["seal"]["path"],
        "seal_file_sha256": models["E0-official"]["seal"]["file_sha256"],
        "n_samples": len(eval_sample_ids)}
    verified = ds_mod._verify_seal(EVAL_EVENT, {
        "sample_ids": eval_sample_ids, "features": eval_features},
        verify_record)
    feedback = source.read_feedback(EVAL_EVENT, verify_record)
    eval_labels = [int(value) for value in feedback["labels"]]
    add("label_released_after_seal", bool(verified.get("verified")),
        {"label_sha256": feedback["label_sha256"],
         "released_after_seal": feedback["released_after_seal"]})

    evaluation: Dict[str, Any] = {}
    for model_id, info in models.items():
        result = _evaluate(context=context,
                           checkpoint=Path(info["checkpoint"]),
                           features=eval_features, labels=eval_labels,
                           set_name=model_id)
        evaluation[model_id] = result
    control = evaluation["control-uniform"]
    targeted = evaluation["targeted-toluene-acetald"]
    champion = evaluation["r2-champion"]
    e0 = evaluation["E0-official"]
    rule = prereg["verdict_rule"]
    conditions: List[Dict[str, Any]] = []
    delta_rate = ((targeted["class6_to_class4_rate"] or 0.0) -
                  (control["class6_to_class4_rate"] or 0.0))
    conditions.append({
        "id": "class6_to_class4_rate_drop_0.10",
        "actual": delta_rate, "threshold": -0.10,
        "satisfied": delta_rate <= -0.10,
        "note": "甲苯→乙醛错分率必须绝对下降 ≥10pp"})
    conditions.append({
        "id": "class4_precision",
        "actual": targeted["class4_precision"],
        "threshold": max(0.25, float(control["class4_precision"]) + 0.05),
        "satisfied": targeted["class4_precision"] >= max(
            0.25, float(control["class4_precision"]) + 0.05)})
    conditions.append({
        "id": "class4_recall_not_worse",
        "actual": ((targeted["class4_recall"] or 0.0) -
                   (control["class4_recall"] or 0.0)),
        "threshold": -0.05,
        "satisfied": ((targeted["class4_recall"] or 0.0) -
                      (control["class4_recall"] or 0.0)) >= -0.05})
    conditions.append({
        "id": "class1_recall_not_worse",
        "actual": ((targeted["class1_recall"] or 0.0) -
                   (control["class1_recall"] or 0.0)),
        "threshold": -0.02,
        "satisfied": ((targeted["class1_recall"] or 0.0) -
                      (control["class1_recall"] or 0.0)) >= -0.02})
    conditions.append({
        "id": "macro_f1_not_worse",
        "actual": (targeted["macro_f1_fixed6"] -
                   control["macro_f1_fixed6"]),
        "threshold": -0.005,
        "satisfied": (targeted["macro_f1_fixed6"] -
                      control["macro_f1_fixed6"]) >= -0.005})
    verdict = "IMPROVE" if all(item["satisfied"] for item in conditions) \
        else "REJECT"
    add("verdict_recorded", True, {"verdict": verdict,
                                   "conditions": conditions})
    audit = source.audit()
    locked_opens = {unit: int((audit["per_unit"].get(unit) or {})
                              .get("opens_total", 0)) for unit in LOCKED}
    add("locked_batches_never_opened",
        all(value == 0 for value in locked_opens.values()), locked_opens)
    add("startup_zero_opens", audit["startup_opens_total"] == 0,
        {"startup_opens_total": audit["startup_opens_total"]})
    source.close()
    wall = time.time() - started
    result = {
        "schema": "zxe-gas-batch6-acetald/1.0",
        "run_id": run_id,
        "status": "COMPLETED" if all(item["ok"] for item in checks)
        else "FAILED_CHECKS",
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "preregistration": {"path": str(PREREG), "sha256": prereg_sha},
        "start_artifact": {"path": str(champion_path),
                           "sha256": champion_sha,
                           "parent_state": champion_spec["parent_state"]},
        "fit_range": {"events": fit_events, "n_samples": len(fit_rows),
                      "class_counts": class_counts},
        "candidates": candidates,
        "evaluation_event": {"event_id": EVAL_EVENT, "batch": "batch6",
                             "n_samples": len(eval_labels),
                             "label_sha256": feedback["label_sha256"],
                             "role": "DEV_REPLAY"},
        "evaluation": evaluation,
        "verdict": {"decision": verdict, "conditions": conditions,
                    "rule": rule},
        "checks": checks,
        "checks_summary": {"total": len(checks),
                           "passed": sum(1 for item in checks
                                         if item["ok"])},
        "audit": audit,
        "resources": {"wall_seconds": round(wall, 3),
                      "cloud_writes": 0, "real_llm_calls": 0,
                      "gpu_seconds": 0},
        "limitations": [
            "batch3–8 已被开发过程观察：本实验是 DEV_REPLAY，不是独立证据；",
            "batch6 仅一个开发评估批，改动只在样本组成（同起点/同步数）；",
            "不构成正式平台成绩或采纳结论；batch9/10 未读取。"],
    }
    _write_json(out_dir / "result.json", result)
    _write_json(out_dir / "checks.json", {
        "run_id": run_id, "status": "PASS" if all(
            item["ok"] for item in checks) else "FAIL", "checks": checks})
    _write_json(out_dir / "evidence" / "metrics.json", evaluation)
    table = _render_table(evaluation)
    (out_dir / "report.md").write_text(table + "\n", encoding="utf-8")
    print(json.dumps({
        "run_id": run_id, "status": result["status"], "verdict": verdict,
        "table": table, "checks": result["checks_summary"],
        "evaluation": {key: {name: value.get(name) for name in (
            "macro_f1_fixed6", "class4_recall", "class4_precision",
            "class4_false_alarm_rate", "class1_recall",
            "class6_to_class4_rate")} for key, value in evaluation.items()},
    }, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "COMPLETED" else 1


def _render_table(evaluation: Mapping[str, Mapping[str, Any]]) -> str:
    columns = [("model", "模型"), ("macro_f1_fixed6", "Macro-F1"),
               ("accuracy", "Accuracy"), ("class4_recall", "乙醛召回"),
               ("class4_precision", "乙醛精确率"),
               ("class4_false_alarm_rate", "乙醛误报率"),
               ("class1_recall", "乙醇召回"),
               ("class6_to_class4_rate", "甲苯→乙醛率"),
               ("class4_to_class1", "乙醛→乙醇数")]
    lines = ["| " + " | ".join(label for _key, label in columns) + " |",
             "|" + "|".join("---" for _ in columns) + "|"]
    for model_id, value in evaluation.items():
        cells = [model_id]
        for key, _label in columns[1:]:
            item = value.get(key)
            if item is None:
                cells.append("—")
            elif isinstance(item, float):
                cells.append("{:.6f}".format(item))
            else:
                cells.append(str(item))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
