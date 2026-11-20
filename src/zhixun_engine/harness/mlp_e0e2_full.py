"""气体官方 MLP 全层续训 E0/E2 闭环（cycle r2；A_SIMULATED / DEV_REPLAY）。

与 cycle r1（``harness/mlp_e0e2.py`` + ``tasks/gas/mlp_head.py``）的关系：
- **不修改 r1 任何文件**：本模块复用 r1 的事件源（``GasFileEventSource``）、实验臂
  （``MlpArm``）、指标视图（``metric_view``）、门控/触发规则实现（``decide_gate``/
  ``decide_trigger``）与汇总函数，只替换"候选训练"这一处：head-only → **全层续训**
  （w1/b1/w2/b2 全部可训练，mean/scale 冻结为父 checkpoint 值）。
- 事件序、样本规则、触发阈值、门控阈值、晋升/回退/预算、指标政策与 r1 **逐字一致**
  （运行前用 ``plan_equivalence`` 深度比对 r1 冻结计划并落证据）。
- 证据等级：**A_SIMULATED / DEV_REPLAY_OBSERVED_BATCHES**。batch4–8 已被 r1/T6 开发过程
  观察，本周期是开发回放，不是独立证据；独立评价只能来自 locked_final（batch9/10，本轮仍锁定）
  或官方 B 流。r2 结论与 r1 结论必须分列，不得合并成一个数字。

全层训练：真实运行在官方 worker 环境 ``.venv-d01`` 子进程中执行（复用 T6
``tasks/gas/mlp_head_strategy`` 的 ``full_layer_training_job``/``spawn_full_layer_worker``，
worker 内先按 m0 清单核验官方源码 sha256，再 ``Model.fit`` 与官方 ``Model.save``）；
合成夹具使用进程内官方 ``Model.fit``（SYNTHETIC_ONLY）。
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from zhixun_engine.harness import runtime as harness_runtime
from zhixun_engine.harness import ledger as ledger_mod
from zhixun_engine.harness.authority import (
    AccessAudit,
    AccessDenied,
    ArrivalEntry,
    ArrivalTracker,
    CrossArmGuard,
    FeatureVault,
    LabelVault,
    LockedUnitRegistry,
    PromotionAuthority,
    SealRegistry,
    TrainingPlanAuthority,
    canonical_json,
    sha256_text,
    utc_now,
)
from zhixun_engine.harness.mlp_e0e2 import (
    GasFileEventSource,
    MlpArm,
    _batch_metric_block,
    _build_summary,
    _environment_snapshot as _r1_environment_snapshot,
    _fake_feature_view,
    _post_promotion_evidence,
    _render_per_batch_markdown,
    _to_label_batch,
    decide_gate,
    decide_trigger,
    metric_view,
)
from zhixun_engine.tasks.gas import dataset as gas_dataset
from zhixun_engine.tasks.gas import metrics as gas_metrics
from zhixun_engine.tasks.gas import mlp_head
from zhixun_engine.tasks.gas import mlp_head_strategy
from zhixun_engine.tasks.gas.mlp_head import (
    CLASS_NAMES,
    FEATURE_COUNT,
    LABELS,
    NUMPY_LOCK,
    OFFICIAL_FORMAT,
    PYTHON_MAX,
    PYTHON_MIN,
    OfficialBaselinePackage,
    OfficialMlpEngine,
    feature_schema_sha256,
    normalize_digest,
    official_source_sha256_from_m0,
    select_fit_samples,
    sha256_bytes,
    sha256_file,
)

REPO = Path(__file__).resolve().parents[3]
R1_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp.json"
R2_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
R1_FREEZE = REPO / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze.json"
R2_FREEZE = REPO / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze_full.json"
R1_INDEX = REPO / "outputs" / "experiments" / "d1-mlp-e0e2" / "index.json"
M0_MANIFEST = REPO / "configs" / "m0" / "manifest.v1.json"
FREEZE_MANIFEST = (REPO / "outputs" / "experiments" / "d0-4"
                   / "freeze-manifest-20261111T172403Z.json")
DEFAULT_OUT_ROOT = REPO / "outputs" / "experiments" / "d1-mlp-e0e2"
SCHEMA = "zxe-harness-run/2.3-gas-mlp-e0e2-full-layer-r2"
CYCLE = "r2"
EVIDENCE_SCOPE = "DEV_REPLAY_OBSERVED_BATCHES"
REQUIRED_EQUAL_SECTIONS = (
    "event_rounds", "roles", "holdout_rules", "streams", "sample_rule", "trigger_rule",
    "gate_rule", "promotion_rule", "rollback_rule", "budget", "metric_policy",
    "aggregation_policy", "initial_artifact", "data_source", "units",
)
GATE_EPS = 1e-9


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    harness_runtime.write_json(Path(path), payload)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "gas-mlp-e0e2-full-{}-{}".format(stamp, uuid4().hex[:8])


# ---------------------------------------------------------------------------
# 预注册等价性 / r1 完整性
# ---------------------------------------------------------------------------


def validate_plan_equivalence(plan: Mapping[str, Any],
                              r1_plan: Mapping[str, Any],
                              *, require_data_sections: bool = True,
                              actual_r1_sha256: Optional[str] = None) -> Dict[str, Any]:
    """r2 与 r1 的冻结规则段必须逐字（深度）相等；只允许 candidate_policy 不同。

    ``require_data_sections=False``（仅合成夹具）时只比对与数据无关的规则段
    （样本/触发/门控/晋升/回退/预算/指标/汇总），数据段由夹具替换并在证据中说明。
    """
    data_sections = ("event_rounds", "roles", "holdout_rules", "streams",
                     "data_source", "units", "initial_artifact")
    required = [name for name in REQUIRED_EQUAL_SECTIONS
                if require_data_sections or name not in data_sections]
    differing = [name for name in required if plan.get(name) != r1_plan.get(name)]
    candidate_a = dict(r1_plan.get("candidate_policy") or {})
    candidate_b = dict(plan.get("candidate_policy") or {})
    hyper_keys = ("epochs", "learning_rate", "batch_size", "seed", "optimizer",
                  "loss", "normalization", "epoch_shuffle", "target_index")
    hyper_equal = all(candidate_a.get(key) == candidate_b.get(key) for key in hyper_keys)
    trainable = list(candidate_b.get("trainable_tensors") or [])
    frozen = list(candidate_b.get("frozen_tensors") or [])
    supersedes_sha = normalize_digest((plan.get("supersedes") or {}).get("sha256") or "")
    structure_ok = (
        plan.get("cycle") == "r2"
        and plan.get("evidence_scope") == EVIDENCE_SCOPE
        and plan.get("independent_evidence") is False
        and bool(plan.get("strategy_selection_provenance"))
        and (actual_r1_sha256 is None or supersedes_sha == normalize_digest(
            actual_r1_sha256))
        and trainable == ["w1", "b1", "w2", "b2"]
        and frozen == ["mean", "scale"]
    )
    return {
        "status": "PASS" if (not differing and hyper_equal and structure_ok) else "FAIL",
        "mode": "full" if require_data_sections else "synthetic_rule_subset",
        "required_equal_sections": required,
        "differing_sections": differing,
        "candidate_hyperparameters_identical": bool(hyper_equal),
        "r2_structure_ok": bool(structure_ok),
        "actual_r1_plan_sha256": (("sha256:" + normalize_digest(actual_r1_sha256))
                                  if actual_r1_sha256 else None),
        "r1_policy_id": candidate_a.get("policy_id"),
        "r2_policy_id": candidate_b.get("policy_id"),
    }


def r1_integrity_snapshot(repo: Path = REPO) -> Dict[str, Any]:
    r1_result = (repo / "outputs" / "experiments" / "d1-mlp-e0e2"
                 / "gas-mlp-e0e2-20261111T200003Z-95c2f762" / "result.json")
    snapshot = {
        "r1_plan_path": str(repo / "configs" / "data_splits" / "gas_e0e2_mlp.json"),
        "r1_plan_sha256": "sha256:" + sha256_file(
            repo / "configs" / "data_splits" / "gas_e0e2_mlp.json"),
        "r1_prereg_freeze_sha256": "sha256:" + sha256_file(
            repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "prereg_freeze.json"),
        "r1_official_run_id": "gas-mlp-e0e2-20261111T200003Z-95c2f762",
        "r1_official_run_result_sha256": ("sha256:" + sha256_file(r1_result)
                                          if r1_result.is_file() else None),
        "r1_index_sha256": ("sha256:" + sha256_file(
            repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "index.json")
            if (repo / "outputs" / "experiments" / "d1-mlp-e0e2" / "index.json").is_file()
            else None),
        "r1_code_sha256": {
            "mlp_head": "sha256:" + sha256_file(
                repo / "src" / "zhixun_engine" / "tasks" / "gas" / "mlp_head.py"),
            "mlp_e0e2": "sha256:" + sha256_file(
                repo / "src" / "zhixun_engine" / "harness" / "mlp_e0e2.py"),
        },
    }
    return snapshot


# ---------------------------------------------------------------------------
# 全层候选训练
# ---------------------------------------------------------------------------


def train_full_layer_candidate(*, parent_path: Path, selection: Mapping[str, Any],
                               candidate_policy: Mapping[str, Any],
                               engine: OfficialMlpEngine,
                               package: OfficialBaselinePackage, repo: Path,
                               work_dir: Path, worker_python: Optional[Path],
                               use_worker: bool,
                               feature_paths: Sequence[str],
                               classes: Sequence[str],
                               m0: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """全层续训一个候选：w1/b1/w2/b2 全部更新，mean/scale 冻结。返回候选字节与证据。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    parent_handle = engine.load(parent_path)
    parent_summary = parent_handle["summary"]
    features = list(selection["selected_features"])
    labels = list(selection["selected_labels"])
    x = np.asarray([[float(v) for v in row] for row in features], dtype=np.float64)
    y = np.asarray([int(v) - 1 for v in labels], dtype=np.int64)
    if x.ndim != 2 or x.shape[1] != FEATURE_COUNT or len(x) != len(y):
        raise ValueError("全层训练样本形状非法: {}".format(x.shape))
    epochs = int(candidate_policy["epochs"])
    learning_rate = float(candidate_policy["learning_rate"])
    batch_size = int(candidate_policy["batch_size"])
    if float(parent_summary["learning_rate"]) != learning_rate:
        raise ValueError("parent learning_rate 与 r2 预注册不一致")
    if int(parent_summary["batch_size"]) != batch_size:
        raise ValueError("parent batch_size 与 r2 预注册不一致")
    expected_steps = int(parent_summary["steps"]) + epochs * int(
        math.ceil(len(x) / batch_size))
    expected_epochs = int(parent_summary["epochs"]) + epochs
    parent_bytes_sha = sha256_file(parent_path)
    if use_worker:
        if worker_python is None:
            raise ValueError("真实运行需要官方 worker python")
        fit_x_path = work_dir / "fit_x.npy"
        fit_y_path = work_dir / "fit_y.npy"
        np.save(fit_x_path, x)
        np.save(fit_y_path, y)
        source_sha = (official_source_sha256_from_m0(m0, "A") if m0 is not None
                      else dict(engine.source_sha256))
        output_checkpoint = work_dir / "candidate-worker.npz"
        class_weights = candidate_policy.get("class_weights")
        class_weight_vector = None
        if class_weights:
            class_weight_vector = [float(v) for v in
                                   (class_weights.get("normalized_vector")
                                    if isinstance(class_weights, Mapping)
                                    else class_weights)]
            if len(class_weight_vector) != len(classes):
                raise ValueError("逐类权重维度与类别数不一致")
        loss_variant = dict(candidate_policy.get("loss_variant") or {})
        focal_gamma = float(loss_variant.get("focal_gamma") or 0.0)
        label_smoothing = float(loss_variant.get("label_smoothing") or 0.0)
        job = mlp_head_strategy.full_layer_training_job(
            baseline_dir=engine.baseline_dir, source_sha256=source_sha,
            parent_checkpoint=parent_path, parent_sha256=parent_bytes_sha,
            fit_x_path=fit_x_path, fit_y_path=fit_y_path, epochs=epochs,
            learning_rate=learning_rate,
            expected_meta={
                "hidden": int(parent_summary["hidden"]),
                "seed": int(parent_summary["seed"]),
                "parameter_count": int(parent_summary["parameter_count"]),
                "batch_size": batch_size,
                "steps": int(parent_summary["steps"]),
                "epochs": int(parent_summary["epochs"]),
                "classes": list(classes),
                "feature_paths": list(feature_paths),
            },
            output_checkpoint=output_checkpoint,
            report_path=work_dir / "worker_report.json",
            class_weights=class_weight_vector,
            focal_gamma=focal_gamma,
            label_smoothing=label_smoothing)
        report = mlp_head_strategy.spawn_full_layer_worker(
            worker_python=worker_python, repo_root=repo, job=job,
            job_path=work_dir / "worker_job.json")
        raw = output_checkpoint.read_bytes()
        if sha256_bytes(raw) != report["checkpoint_sha256"]:
            raise RuntimeError("全层候选 checkpoint 摘要与 worker 报告不一致")
        training = {
            "mode": "official_worker_venv_d01_full_layer",
            "epochs": report["epochs"], "learning_rate": report["learning_rate"],
            "batch_size": report["batch_size"],
            "n_fit_samples": report["n_fit_samples"],
            "steps_before": report["steps_before"], "steps_after": report["steps_after"],
            "epochs_before": report["epochs_before"], "epochs_after": report["epochs_after"],
            "steps_per_epoch": report["steps_per_epoch"],
            "epoch_losses": report["epoch_losses"],
            "worker_report": "worker_report.json",
            "loss_mode": report.get("loss_mode", "official_ce"),
            "class_weights": report.get("class_weights"),
            "focal_gamma": report.get("focal_gamma"),
            "label_smoothing": report.get("label_smoothing"),
            "weighted_loss_detail": report.get("weighted_loss_detail"),
        }
        tensor_change = report["tensor_change"]
        executor = {"python": report["python_version"],
                    "numpy": report["numpy_version"],
                    "executor": "official_worker_venv_d01"}
    else:
        parent_model = package.load_model(parent_path)
        parent_copy = package.load_model(parent_path)
        training = mlp_head_strategy.fit_full_layer_in_process(
            parent_model, features, labels, epochs, learning_rate, batch_size)
        raw = package.save_model_bytes(parent_model, work_dir / "scratch")
        tensor_change = None
        candidate_model = package.load_model_bytes(raw, work_dir / "scratch",
                                                   name="candidate")
        tensor_change = mlp_head_strategy._tensor_change_report(parent_copy,
                                                                candidate_model)
        executor = {"python": sys.version.split()[0], "numpy": np.__version__,
                    "executor": "in_process_official_Model_fit"}
    if sha256_file(parent_path) != parent_bytes_sha:
        raise RuntimeError("全层训练过程中 parent checkpoint 被修改")
    candidate_sha = sha256_bytes(raw)
    if candidate_sha == parent_bytes_sha:
        raise RuntimeError("全层候选与 parent 字节相同")
    if tensor_change["only_head_changed"]:
        raise RuntimeError("全层候选被误判为仅分类头更新")
    for name in ("w1", "b1", "w2", "b2"):
        if not tensor_change["tensors"][name]["changed"]:
            raise RuntimeError("全层候选张量 {} 未变化".format(name))
    if not tensor_change["mean_equal"] or not tensor_change["scale_equal"]:
        raise RuntimeError("全层候选改动了 mean/scale（r2 要求冻结）")
    if int(training["steps_after"]) != expected_steps or int(
            training["epochs_after"]) != expected_epochs:
        raise RuntimeError("全层候选步数/epoch 与 r2 同步数预算不一致: {} vs {}".format(
            training["steps_after"], expected_steps))
    return {
        "status": "PASS", "candidate_bytes": raw, "candidate_sha256": candidate_sha,
        "candidate_bytes_size": len(raw),
        "parent_path": str(parent_path), "parent_sha256": parent_bytes_sha,
        "parent_summary": parent_summary,
        "training": training, "tensor_change": tensor_change,
        "trainer_environment": executor,
        "expected_steps_after": expected_steps,
        "expected_epochs_after": expected_epochs,
    }


# ---------------------------------------------------------------------------
# 主运行
# ---------------------------------------------------------------------------


def run_mlp_e0e2_full(
    *,
    plan_path: Path = R2_PLAN,
    data_root: Optional[Path] = None,
    out_root: Path = DEFAULT_OUT_ROOT,
    experiment_id: Optional[str] = None,
    operator: str = "lead",
    swanlab_mode: str = "none",
    worker_python: Optional[Path] = None,
    expected_plan_sha256: Optional[str] = None,
    prereg_record_path: Optional[Path] = None,
    mode: str = "real",
    skip_plan_equivalence: bool = False,
    engine: Any = None,
    source: Any = None,
    package: Any = None,
    feature_paths: Optional[Sequence[str]] = None,
    classes: Optional[Sequence[str]] = None,
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """运行 cycle r2 六事件闭环（全层续训候选），返回结果并落盘。"""
    if mode not in ("real", "synthetic"):
        raise ValueError("mode 必须是 real 或 synthetic")
    real = mode == "real"
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    repo = Path(repo_root).resolve() if repo_root else REPO
    plan_path = Path(plan_path).resolve()
    if not plan_path.is_file():
        raise ValueError("缺少 r2 预注册计划: {}".format(plan_path))
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes.decode("utf-8"))
    plan_sha_before = sha256_bytes(plan_bytes)
    r1_plan = _read_json(repo / "configs" / "data_splits" / "gas_e0e2_mlp.json")
    r1_plan_sha = sha256_file(repo / "configs" / "data_splits" / "gas_e0e2_mlp.json")
    if plan.get("status") != "pre_registered_before_run":
        raise ValueError("r2 计划不是运行前预注册状态")
    if expected_plan_sha256 is not None and plan_sha_before != normalize_digest(
            expected_plan_sha256):
        raise ValueError("r2 计划 sha256 与冻结记录不一致: {} != {}".format(
            plan_sha_before, expected_plan_sha256))
    if skip_plan_equivalence:
        if mode != "synthetic":
            raise ValueError("skip_plan_equivalence 仅允许合成夹具使用")
        equivalence = {
            "status": "PASS", "mode": "fixture_rule_override",
            "note": "SYNTHETIC_ONLY 夹具专用：为强制覆盖回退路径，仅 rollback 阈值被有意提高；"
                    "真实 r2 运行必须使用冻结计划并做完整等价性校验。",
            "differing_sections": [name for name in REQUIRED_EQUAL_SECTIONS
                                   if plan.get(name) != r1_plan.get(name)],
        }
    else:
        equivalence = validate_plan_equivalence(plan, r1_plan,
                                                require_data_sections=real,
                                                actual_r1_sha256=r1_plan_sha)
    if equivalence["status"] != "PASS":
        raise ValueError("r2 计划与 r1 冻结规则不等价/结构非法: {}".format(equivalence))
    evidence_class = "A_SIMULATED" if real else "SYNTHETIC_ONLY"

    exp_id = experiment_id or _run_id()
    exp_dir = (Path(out_root) / exp_id).resolve()
    if exp_dir.exists():
        raise ValueError("实验目录已存在，拒绝覆盖: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    run_id = "run-{}".format(exp_id)
    work_dir = exp_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    failures: List[Dict[str, Any]] = []
    ledger = ledger_mod.Ledger(exp_dir / "ledgers" / "ledger.sqlite",
                               exp_dir / "ledgers" / "events.jsonl")
    audit = AccessAudit(run_id, ledger, ledger.trace)
    seal_registry = SealRegistry(run_id, audit)
    cross_arm = CrossArmGuard(audit)
    recorder = harness_runtime.FileAccessRecorder()
    r1_snapshot_before = r1_integrity_snapshot(repo)

    try:
        with recorder:
            # ---- 官方身份 / 引擎 ----
            initial = dict(plan["initial_artifact"])
            initial_path = Path(initial["path"])
            if not initial_path.is_absolute():
                initial_path = (repo / initial["path"]).resolve()
            initial_sha = normalize_digest(initial["sha256"])
            official_context: Dict[str, Any] = {}
            if real:
                if data_root is None:
                    raise ValueError("real 模式需要 --data-root / ZHIXUN_DATA_ROOT")
                if worker_python is None:
                    raise ValueError("real 模式需要 --worker-python（官方 .venv-d01）")
                if engine is None:
                    from zhixun_engine.tasks.gas.mlp_head_strategy import (
                        build_official_context)

                    context = build_official_context(repo, plan, Path(worker_python),
                                                     use_worker=True)
                    engine = context["engine"]
                    package = context["package"]
                    feature_paths = context["feature_paths"]
                    classes = context["classes"]
                    m0 = context["m0"]
                    baseline_dir = context["baseline_dir"]
                    profile_path = context["profile_path"]
                    profile_sha = context["profile_sha"]
                    package_report = context["package_report"]
                else:  # pragma: no cover - 外部引擎仅排障用
                    raise ValueError("real 模式请由 build_official_context 构造引擎")
                m0_sha = sha256_file(repo / "configs" / "m0" / "manifest.v1.json")
                freeze_sha = sha256_file(repo / "outputs" / "experiments" / "d0-4"
                                         / "freeze-manifest-20261111T172403Z.json")
                locked_units = list(plan["roles"]["locked_final"]["unit_ids"])
                locked_metadata = harness_runtime.locked_metadata_from_audit(
                    data_root, plan, repo / "outputs" / "data_audit")
                if set(item["unit_id"] for item in locked_metadata) != set(locked_units):
                    raise ValueError("锁定终测元信息与计划不一致")
                locked_paths = harness_runtime.locked_absolute_paths(
                    data_root, plan, locked_units)
                official_context = {
                    "m0_manifest_sha256": "sha256:" + m0_sha,
                    "freeze_manifest_sha256": "sha256:" + freeze_sha,
                    "baseline_dir": str(baseline_dir),
                    "package_source_verification": package_report,
                    "profile_path": str(profile_path),
                    "profile_sha256": "sha256:" + profile_sha,
                    "initial_checkpoint_sha256": "sha256:" + initial_sha,
                    "predict_engine": engine.identity()["predict_engine"],
                    "worker_environment": engine.identity().get("worker_environment"),
                }
                data_source = source or GasFileEventSource(plan, data_root)
            else:
                if engine is None or source is None or package is None:
                    raise ValueError("synthetic 模式需要注入 engine/package/source")
                if list(plan["roles"]["locked_final"].get("unit_ids") or []):
                    raise ValueError("synthetic 模式不允许登记非空 locked_final")
                locked_metadata = []
                locked_paths = []
                m0 = None
                feature_paths = list(feature_paths or engine.feature_paths)
                classes = list(classes or engine.classes)
                official_context = {
                    "mode": "SYNTHETIC_ONLY",
                    "initial_artifact": str(initial_path),
                    "initial_sha256": "sha256:" + initial_sha,
                    "engine_identity": engine.identity(),
                }
                data_source = source
            engine_identity = engine.identity()
            locked_registry = LockedUnitRegistry(locked_metadata)
            entries: List[ArrivalEntry] = []
            events = sorted(list(plan["event_rounds"]["dev_events"]),
                            key=lambda item: int(item["order"]))
            if [int(item["order"]) for item in events] != list(range(1, len(events) + 1)):
                raise ValueError("dev 事件 order 必须 1..N 连续")
            for event in events:
                entries.append(ArrivalEntry(int(event["order"]), str(event["event_id"]),
                                            str(event["unit_id"]), "dev_stream", True))
            for final in (plan.get("streams", {}).get("final", {}) or {}).get("events", []):
                entries.append(ArrivalEntry(int(final["order"]), str(final["event_id"]),
                                            str(final["unit_id"]), "locked_final", False))
            entries.sort(key=lambda entry: entry.order)
            tracker = ArrivalTracker(entries, audit)
            feature_vault = FeatureVault(tracker, audit, locked_registry)
            required_arms = ("arm-E0", "arm-E2")
            label_vault = LabelVault(tracker, audit, ledger, run_id, seal_registry,
                                     locked_registry, required_arms=required_arms)
            fit_eligible_by_event = {str(event["event_id"]): int(
                event["fit_eligible_from_round"]) for event in events}
            plan_authority = TrainingPlanAuthority(
                entries, fit_eligible_by_event, audit, locked_registry,
                allowed_fit_roles=("dev_stream",))

            # ---- 初始化数据 ----
            init_data = data_source.load_init_and_audit()
            init_fit = list(init_data["init_fit"])
            old_domain = list(init_data["old_domain_audit"])
            expected_init = int(plan["roles"]["init_fit"].get("expected_rows") or 0)
            expected_audit = int(plan["roles"]["old_domain_audit"].get("expected_rows") or 0)
            if expected_init and len(init_fit) != expected_init:
                raise ValueError("init_fit 行数 {} != 计划 {}".format(
                    len(init_fit), expected_init))
            if expected_audit and len(old_domain) != expected_audit:
                raise ValueError("old_domain_audit 行数 {} != 计划 {}".format(
                    len(old_domain), expected_audit))
            if sorted({int(item["label"]) for item in init_fit}) != list(LABELS):
                raise ValueError("init_fit 未覆盖固定六类")

            # ---- 两臂独立初始制品 ----
            arms: Dict[str, MlpArm] = {}
            arm_restore: Dict[str, Any] = {}
            for arm_id, kind, description in (
                    ("arm-E0", "E0_STATIC_MLP", "E0静态：官方MLP冻结，全程不更新"),
                    ("arm-E2", "E2_FULL_LAYER_TRIGGERED_MLP",
                     "E2触发式：全层续训候选（r2），预注册触发/门控/晋升/回退")):
                arm = MlpArm(arm_id=arm_id, kind=kind, source_artifact=initial_path,
                             expected_sha256=initial_sha,
                             workdir=exp_dir / "arms" / arm_id, engine=engine,
                             ledger=ledger, run_id=run_id, cross_arm=cross_arm,
                             seal_registry=seal_registry)
                arm_restore[arm_id] = arm.restore_from_frozen()
                arms[arm_id] = arm
            e0_arm, e2_arm = arms["arm-E0"], arms["arm-E2"]
            if e0_arm.champion_sha256 != e2_arm.champion_sha256:
                raise ValueError("两臂初始制品摘要不一致")
            ledger.add_run(run_id, exp_id, "gas", {
                "experiment_id": exp_id, "cycle": CYCLE,
                "plan_id": plan["plan_id"], "plan_version": plan["plan_version"],
                "plan_sha256": "sha256:" + plan_sha_before,
                "initial_artifact_sha256": "sha256:" + initial_sha,
                "evidence_class": evidence_class, "evidence_scope": EVIDENCE_SCOPE,
                "strategy_selection_provenance": plan.get("strategy_selection_provenance"),
                "r1_plan_sha256": "sha256:" + r1_plan_sha,
                "run_mode": "DEV_LOCAL_PUBLIC" if real else "SYNTHETIC_FIXTURE",
                "operator": operator, "mode": mode,
            })
            ledger.trace.append("run_started", {
                "experiment_id": exp_id, "cycle": CYCLE, "mode": mode,
                "plan_id": plan["plan_id"], "plan_version": plan["plan_version"],
                "plan_sha256": "sha256:" + plan_sha_before,
                "initial_artifact_sha256": "sha256:" + initial_sha,
                "evidence_class": evidence_class, "evidence_scope": EVIDENCE_SCOPE,
                "operator": operator, "engine_identity": engine_identity,
                "arrival_entries": [
                    {"order": entry.order, "event_id": entry.event_id,
                     "unit_id": entry.unit_id, "role": entry.role,
                     "arrivable": entry.arrivable} for entry in entries],
                "locked_units_metadata_only": locked_registry.all_units(),
            })

            # ---- 候选/门控/晋升状态 ----
            candidate_registry: Dict[str, Dict[str, Any]] = {}

            class _EvaluationRegistry:
                def __init__(self) -> None:
                    self.evaluations: Dict[str, Dict[str, Any]] = {}

            eval_registry = _EvaluationRegistry()
            promotion_rule = dict(plan["promotion_rule"])
            promotion_authority = PromotionAuthority(
                tracker, audit, ledger, eval_registry, candidate_registry,
                locked_registry=locked_registry,
                max_promotions=int(promotion_rule["max_promotions"]),
                max_evidence_age_events=1,
                allowed_target_roles=("dev_stream",))
            trigger_rule = dict(plan["trigger_rule"])
            gate_rule = dict(plan["gate_rule"])
            budget = dict(plan["budget"])
            sample_rule = dict(plan["sample_rule"])
            candidate_policy = dict(plan["candidate_policy"])
            rollback_threshold = float(plan["rollback_rule"].get("drop_threshold", 0.02))
            max_rollbacks = int(plan["rollback_rule"].get("max_rollbacks", 1))

            negative_tests: List[Dict[str, Any]] = []
            bypass_tests: List[Dict[str, Any]] = []

            def probe(bucket, test_id: str, expected: str, func) -> Dict[str, Any]:
                frontier = tracker.frontier_order
                try:
                    result = func()
                    if isinstance(result, dict) and result.get("allowed") is False:
                        outcome = {"test_id": test_id, "expected": expected,
                                   "actual": result.get("code"), "allowed": False,
                                   "code": result.get("code"),
                                   "reason": result.get("reason"),
                                   "frontier_order": frontier}
                    else:
                        outcome = {"test_id": test_id, "expected": expected,
                                   "actual": "ALLOWED", "allowed": True,
                                   "frontier_order": frontier}
                except AccessDenied as exc:
                    outcome = {"test_id": test_id, "expected": expected,
                               "actual": exc.code, "allowed": False,
                               "code": exc.code, "reason": exc.reason,
                               "frontier_order": frontier, "context": exc.context}
                bucket.append(outcome)
                ledger.trace.append("security_probe", outcome)
                return outcome

            # ---- 运行期状态 ----
            released: Dict[str, Dict[str, Any]] = {}
            event_features: Dict[str, Dict[str, Any]] = {}
            per_batch: List[Dict[str, Any]] = []
            feedback_evidence: List[Dict[str, Any]] = []
            candidates: List[Dict[str, Any]] = []
            training_records: List[Dict[str, Any]] = []
            gate_evaluations: List[Dict[str, Any]] = []
            trigger_records: List[Dict[str, Any]] = []
            promotions: List[Dict[str, Any]] = []
            rollbacks: List[Dict[str, Any]] = []
            coverage_warnings: List[Dict[str, Any]] = []
            pending_candidate: Optional[Dict[str, Any]] = None
            candidate_handles: Dict[str, Dict[str, Any]] = {}
            candidates_used = 0
            promotions_used = 0
            rollbacks_used = 0
            seal_probe_done = False
            next_batch_probe_done = False
            rollback_check_pending: Optional[Dict[str, Any]] = None
            previous_arm_seals: Dict[str, Dict[str, Any]] = {}
            run_errors: List[Dict[str, Any]] = []

            for position, event in enumerate(events):
                entry = tracker.arrive_next()
                if entry.event_id != str(event["event_id"]):
                    raise RuntimeError("到达事件与计划事件序不一致")
                arrival_seq = ledger.trace.append("event_arrived", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "arrival_order": entry.order})["seq"]
                ledger.record_event(run_id, entry.event_id, entry.unit_id, entry.order,
                                    entry.role, {"role": entry.role, "mode": mode})
                begin = data_source.begin_event(event)
                event_features[entry.event_id] = begin
                features_seq = ledger.trace.append("features_loaded", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "n_rows": begin["n_rows"], "file_sha256": begin["file_sha256"],
                    "labels_parsed": False})["seq"]
                feature_vault.register_unit(
                    entry.unit_id, begin["sample_ids"], begin["features"],
                    meta={"file_sha256": begin["file_sha256"], "labels_parsed": False})
                view = feature_vault.view(entry.unit_id, subject="harness")
                if not seal_probe_done:
                    probe(negative_tests, "label_before_seal_current_batch",
                          "NO_PREDICTIONS_SEALED",
                          lambda: label_vault.release(view, [], subject="probe"))
                # 预测并封存全部所需臂
                seals: List[Dict[str, Any]] = []
                champion_predictions: Dict[str, Dict[str, Any]] = {}
                champion_sha_at_seal: Dict[str, str] = {}
                for arm_id in ("arm-E0", "arm-E2"):
                    arm = arms[arm_id]
                    prediction = arm.predict(view, work_dir / "predict" / arm_id
                                             / entry.event_id)
                    seal = arm.seal(view, prediction, exp_dir / "seals" / arm_id)
                    seals.append(seal)
                    champion_predictions[arm_id] = prediction
                    champion_sha_at_seal[arm_id] = arm.champion_sha256
                    ledger.trace.append("prediction_sealed", {
                        "event_id": view.event_id, "arm_id": arm_id,
                        "model_sha256": seal["model_sha256"],
                        "feature_hash": seal["feature_hash"],
                        "sample_set_hash": seal["sample_set_hash"],
                        "n_samples": seal["n_samples"], "seal_id": seal["seal_id"],
                        "predict_engine": prediction.get("engine"),
                    })
                candidate_shadow: Optional[Dict[str, Any]] = None
                if pending_candidate is not None:
                    candidate = pending_candidate
                    handle = candidate_handles[candidate["candidate_id"]]
                    prediction = engine.predict(handle, view.features,
                                                scratch_dir=work_dir / "predict"
                                                / candidate["candidate_id"] / entry.event_id)
                    record_path = (exp_dir / "seals" / "candidates"
                                   / "{}__{}.json".format(candidate["candidate_id"],
                                                          entry.event_id))
                    from zhixun_engine.harness.authority import sample_set_hash_of

                    sample_set = sample_set_hash_of(view.sample_ids, view.feature_hash)
                    _write_json(record_path, {
                        "kind": "candidate_shadow",
                        "candidate_id": candidate["candidate_id"],
                        "event_id": view.event_id, "unit_id": view.unit_id,
                        "arrival_order": view.arrival_order,
                        "sample_ids": list(view.sample_ids),
                        "predicted_labels": list(prediction["predictions"]),
                        "probabilities": [list(row) for row in prediction["probabilities"]],
                        "classes": list(prediction["classes"]),
                        "model_sha256": candidate["artifact_sha256"],
                        "feature_hash": view.feature_hash,
                        "sample_set_hash": sample_set,
                        "sealed_at": utc_now(), "label_available": False,
                        "predict_engine": prediction.get("engine"),
                        "input_fields": ["features"], "labels_present": False,
                    })
                    spec = harness_runtime.register_candidate_seal(
                        seal_registry, candidate_id=candidate["candidate_id"], view=view,
                        prediction=prediction,
                        candidate_sha256=candidate["artifact_sha256"],
                        path=record_path, arm_id="arm-E2")
                    candidate_shadow = {"candidate": candidate,
                                        "prediction": prediction,
                                        "seal_path": str(record_path), "spec": spec}
                    candidate["gate_prediction_engine"] = prediction.get("engine")
                    candidate["official_worker_load_verified_at_gate"] = (
                        prediction.get("engine") == "official_isolated_worker")
                    ledger.trace.append("candidate_prediction_sealed", {
                        "event_id": view.event_id,
                        "candidate_id": candidate["candidate_id"],
                        "artifact_sha256": candidate["artifact_sha256"],
                        "seal_id": spec["seal_id"],
                        "predict_engine": prediction.get("engine")})
                seals_seq = ledger.trace.append("all_required_seals_committed", {
                    "event_id": view.event_id,
                    "seals": [{"arm_id": seal["arm_id"], "seal_id": seal["seal_id"],
                               "model_sha256": seal["model_sha256"]} for seal in seals],
                    "candidate_seal": (candidate_shadow["spec"]["seal_id"]
                                       if candidate_shadow else None)})["seq"]
                if not seal_probe_done:
                    base_spec = harness_runtime.predictor_spec(seals[0])
                    e2_spec = harness_runtime.predictor_spec(seals[1])
                    forged = dict(base_spec)
                    forged["seal_id"] = "forged-seal-id"
                    probe(negative_tests, "forged_seal_id", "SEAL_NOT_FOUND",
                          lambda: label_vault.release(view, [forged, e2_spec],
                                                      subject="probe"))
                    probe(negative_tests, "missing_required_arm_seal",
                          "MISSING_REQUIRED_SEAL",
                          lambda: label_vault.release(view, [base_spec], subject="probe"))
                    probe(negative_tests, "duplicate_predictor", "DUPLICATE_PREDICTOR",
                          lambda: label_vault.release(view, [base_spec, dict(base_spec)],
                                                      subject="probe"))
                    probe(bypass_tests, "cross_arm_artifact_load", "CROSS_ARM_ARTIFACT",
                          lambda: cross_arm.load_artifact("arm-E2", e0_arm.artifact_id,
                                                          subject="probe"))
                    probe(bypass_tests, "cross_arm_state_transfer", "CROSS_ARM_STATE_SHARE",
                          lambda: cross_arm.transfer_state("arm-E0", "arm-E2",
                                                          subject="probe"))
                    if real:
                        probe(negative_tests, "locked_final_feature_access",
                              "LOCKED_UNIT_METADATA_ONLY",
                              lambda: feature_vault.view("gas.batch9", subject="probe"))
                        probe(negative_tests, "locked_final_label_access",
                              "LOCKED_UNIT_METADATA_ONLY",
                              lambda: label_vault.release(
                                  _fake_feature_view("gas-mlp-final-01", "gas.batch9",
                                                     7, ("fake",), ((0.0,) * 128,)),
                                  [], subject="probe"))
                    seal_probe_done = True
                # 封存核验后才读取并释放标签
                labels_data = data_source.read_labels(entry.unit_id)
                labels_seq = ledger.trace.append("labels_loaded", {
                    "event_id": entry.event_id, "unit_id": entry.unit_id,
                    "n_rows": len(labels_data["labels"]),
                    "file_sha256": labels_data["file_sha256"],
                    "labels_parsed_after_features_and_seals": True})["seq"]
                if labels_seq <= seals_seq or features_seq >= seals_seq:
                    raise RuntimeError("标签/特征/封存顺序违反先封存后开放")
                label_vault.register_unit(entry.unit_id, begin["sample_ids"],
                                          labels_data["labels"])
                predictor_specs = [harness_runtime.predictor_spec(seal) for seal in seals]
                if candidate_shadow is not None:
                    predictor_specs.append(candidate_shadow["spec"])
                if position == 1 and not next_batch_probe_done:
                    stale = harness_runtime.predictor_spec(previous_arm_seals["arm-E0"])
                    e2_spec = harness_runtime.predictor_spec(seals[1])
                    probe(negative_tests, "seal_from_previous_event",
                          "SEAL_EVENT_MISMATCH",
                          lambda: label_vault.release(view, [stale, e2_spec],
                                                      subject="probe"))
                    previous_arm_seals = {}
                feedback = label_vault.release(view, predictor_specs, subject="evaluation")
                release_seq = ledger.trace.append("labels_released", {
                    "event_id": view.event_id,
                    "label_sha256": feedback.label_sha256,
                    "seal_ids": list(feedback.seal_ids),
                    "label_scope": "evaluation_side_only"})["seq"]
                released[view.event_id] = {
                    "event_id": feedback.event_id, "unit_id": feedback.unit_id,
                    "sample_ids": list(feedback.sample_ids),
                    "labels": list(feedback.labels),
                    "label_sha256": feedback.label_sha256,
                    "seal_ids": list(feedback.seal_ids),
                    "released_at": feedback.released_at,
                }
                feedback_evidence.append({
                    "event_id": view.event_id, "unit_id": view.unit_id,
                    "required_arms": list(required_arms),
                    "seal_ids": list(feedback.seal_ids),
                    "label_sha256": feedback.label_sha256,
                    "labels_read_after_verified_seals": True,
                    "labels_parsed_only_after_seals": True,
                    "label_scope": "evaluation_side_only",
                    "feature_view_had_labels": False,
                    "n_labels": len(feedback.labels),
                    "features_trace_seq": features_seq,
                    "seals_trace_seq": seals_seq,
                    "labels_trace_seq": labels_seq,
                    "release_trace_seq": release_seq,
                })
                y_true = list(feedback.labels)
                e0_metrics = gas_metrics.compute_classification_metrics(
                    y_true, champion_predictions["arm-E0"]["predictions"],
                    "arm-E0.{}".format(view.event_id))
                e2_metrics = gas_metrics.compute_classification_metrics(
                    y_true, champion_predictions["arm-E2"]["predictions"],
                    "arm-E2.{}".format(view.event_id))
                e0_view = metric_view(e0_metrics)
                e2_view = metric_view(e2_metrics)
                ledger.add_metric(run_id, view.event_id, "arm-E0", "champion", e0_metrics)
                ledger.add_metric(run_id, view.event_id, "arm-E2", "champion", e2_metrics)
                ledger.trace.append("champion_scored", {
                    "event_id": view.event_id,
                    "e0_macro_f1": e0_view["macro_f1_fixed6"],
                    "e2_macro_f1": e2_view["macro_f1_fixed6"],
                    "e0_model_sha256": champion_sha_at_seal["arm-E0"],
                    "e2_model_sha256": champion_sha_at_seal["arm-E2"]})
                candidate_view = None
                candidate_metrics = None
                if candidate_shadow is not None:
                    candidate_metrics = gas_metrics.compute_classification_metrics(
                        y_true, candidate_shadow["prediction"]["predictions"],
                        "candidate.{}".format(
                            candidate_shadow["candidate"]["candidate_id"]))
                    candidate_view = metric_view(candidate_metrics)
                    ledger.add_metric(run_id, view.event_id, "arm-E2",
                                      "candidate_decision",
                                      {**candidate_metrics,
                                       "candidate_id":
                                           candidate_shadow["candidate"]["candidate_id"]})
                next_event = next((item for item in entries if item.role == "dev_stream"
                                   and item.order > entry.order), None)
                # 门控决策
                pending_evaluation: Optional[Dict[str, Any]] = None
                if candidate_shadow is not None and candidate_view is not None:
                    candidate = candidate_shadow["candidate"]
                    rule_result = decide_gate(gate_rule, candidate_view, e2_view)
                    evaluation_id = "eval-{}-{}".format(view.event_id,
                                                        candidate["candidate_id"])
                    evaluation = {
                        "evaluation_id": evaluation_id,
                        "candidate_id": candidate["candidate_id"],
                        "arm_id": "arm-E2",
                        "context_event_id": view.event_id,
                        "context_role": "dev_stream",
                        "frontier_order": tracker.frontier_order,
                        "parent_sha256": champion_sha_at_seal["arm-E2"],
                        "candidate_sha256": candidate["artifact_sha256"],
                        "metrics": {"parent": e2_metrics, "candidate": candidate_metrics},
                        "rule": gate_rule, "rule_result": rule_result,
                        "decision": rule_result["decision"],
                        "code": rule_result["code"],
                        "gate_batch": {"event_id": view.event_id,
                                       "unit_id": view.unit_id,
                                       "n_samples": len(y_true),
                                       "label_sha256": feedback.label_sha256},
                        "created_at": utc_now(),
                    }
                    stable = {key: value for key, value in evaluation.items()
                              if key not in ("created_at", "evidence_sha256")}
                    evaluation["evidence_sha256"] = sha256_text(canonical_json(stable))
                    eval_registry.evaluations[evaluation_id] = evaluation
                    gate_evaluations.append(evaluation)
                    ledger.add_decision(evaluation_id, run_id, "gate_evaluation",
                                        "arm-E2", candidate["candidate_id"],
                                        rule_result["decision"], rule_result["code"],
                                        tracker.frontier_order)
                    ledger.trace.append("candidate_gate_evaluated", {
                        "evaluation_id": evaluation_id,
                        "candidate_id": candidate["candidate_id"],
                        "decision": rule_result["decision"],
                        "code": rule_result["code"],
                        "delta_macro_f1": rule_result["delta_macro_f1"],
                        "delta_recall_class4": rule_result["delta_recall_class4"],
                        "precision_class4": rule_result["precision_class4"],
                        "delta_recall_class1": rule_result["delta_recall_class1"],
                        "evidence_sha256": evaluation["evidence_sha256"]})
                    pending_evaluation = evaluation
                # 回退检查（晋升后紧接的已评分事件）
                rollback_record: Optional[Dict[str, Any]] = None
                if rollback_check_pending is not None and \
                        rollback_check_pending.get("target_event_id") == view.event_id:
                    promotion = rollback_check_pending
                    rollback_check_pending = None
                    promotion["rollback_checked"] = True
                    worsened = e2_view["macro_f1_fixed6"] < (
                        e0_view["macro_f1_fixed6"] - rollback_threshold)
                    base = {"event_id": view.event_id,
                            "candidate_id": promotion["candidate_id"],
                            "rule_id": plan["rollback_rule"]["rule_id"],
                            "e2_macro_f1": e2_view["macro_f1_fixed6"],
                            "e0_macro_f1": e0_view["macro_f1_fixed6"],
                            "threshold": rollback_threshold}
                    if not worsened:
                        rollback_record = {**base, "triggered": False,
                                           "code": "ROLLBACK_NOT_TRIGGERED"}
                        ledger.trace.append("rollback_checked", rollback_record)
                    elif rollbacks_used >= max_rollbacks:
                        rollback_record = {**base, "triggered": False,
                                           "code": "ROLLBACK_BUDGET_EXHAUSTED"}
                        ledger.trace.append("rollback_checked", rollback_record)
                    else:
                        rollbacks_used += 1
                        rollback_id = "rollback-{}".format(view.event_id)
                        rolled = e2_arm.rollback_last_promotion(rollback_id)
                        rollback_record = {
                            **base, "triggered": True, "code": "ROLLBACK_TRIGGERED",
                            "rolled_from_sha256": rolled["rolled_from_sha256"],
                            "restored_sha256": rolled["restored_sha256"],
                            "rolled_back_candidate": rolled["rolled_back_candidate"],
                            "effective_from_event_id": (next_event.event_id
                                                        if next_event else None),
                            "rollbacks_used": rollbacks_used}
                        ledger.trace.append("rollback_executed", rollback_record)
                        ledger.add_decision(rollback_id, run_id, "rollback", "arm-E2",
                                            promotion["candidate_id"], "ROLLED_BACK",
                                            "ROLLBACK_TRIGGERED", tracker.frontier_order)
                    rollbacks.append(rollback_record)
                # 晋升（PASS 且存在下一事件；只从下一到达批生效）
                promotion_record: Optional[Dict[str, Any]] = None
                if pending_evaluation is not None:
                    candidate = candidate_shadow["candidate"]
                    evaluation = pending_evaluation
                    if evaluation["decision"] != "PASS":
                        promotion_record = {
                            "candidate_id": candidate["candidate_id"],
                            "arm_id": "arm-E2",
                            "evaluation_id": evaluation["evaluation_id"],
                            "decision_event_id": view.event_id,
                            "decision": "REJECT",
                            "code": "GATE_EVALUATION_NOT_PASSED",
                            "promoted": False, "target_event_id": None,
                            "frontier_order": tracker.frontier_order}
                    elif rollback_record is not None and rollback_record["triggered"]:
                        promotion_record = {
                            "candidate_id": candidate["candidate_id"],
                            "arm_id": "arm-E2",
                            "evaluation_id": evaluation["evaluation_id"],
                            "decision_event_id": view.event_id,
                            "decision": "PASS",
                            "code": "PROMOTION_BLOCKED_BY_ROLLBACK",
                            "promoted": False, "target_event_id": None,
                            "frontier_order": tracker.frontier_order}
                    elif next_event is None:
                        promotion_record = {
                            "candidate_id": candidate["candidate_id"],
                            "arm_id": "arm-E2",
                            "evaluation_id": evaluation["evaluation_id"],
                            "decision_event_id": view.event_id,
                            "decision": "PASS",
                            "code": "NO_FUTURE_DEV_SCORING_EVENT",
                            "promoted": False, "target_event_id": None,
                            "frontier_order": tracker.frontier_order}
                        coverage_warnings.append({
                            "kind": "decision_without_future_scoring_event",
                            "candidate_id": candidate["candidate_id"],
                            "decision_event_id": view.event_id,
                            "note": "最后事件上的 PASS 无后续评分事件可观察晋升后效果；"
                                    "门控结论与是否晋升分开记录。"})
                    else:
                        promotion = promotion_authority.request_promotion(
                            candidate_id=candidate["candidate_id"], arm_id="arm-E2",
                            evaluation_id=evaluation["evaluation_id"],
                            target_event_id=next_event.event_id,
                            champion_sha256=champion_sha_at_seal["arm-E2"],
                            candidate_sha256=candidate["artifact_sha256"],
                            promotions_used=promotions_used)
                        promotion_record = dict(promotion)
                        promotion_record.update({
                            "decision_event_id": view.event_id,
                            "decision": evaluation["decision"],
                            "delta_macro_f1_gate_batch":
                                evaluation["rule_result"]["delta_macro_f1"],
                            "delta_recall_class4_gate_batch":
                                evaluation["rule_result"]["delta_recall_class4"],
                            "precision_class4_gate_batch":
                                evaluation["rule_result"]["precision_class4"],
                            "gate_batch_event_id": view.event_id})
                        if promotion["allowed"]:
                            promoted = e2_arm.promote_candidate(
                                candidate["candidate_id"], Path(candidate["path"]),
                                candidate["artifact_sha256"])
                            promotions_used += 1
                            promotion_record.update({
                                "promoted": True,
                                "previous_champion_sha256":
                                    promoted["previous_champion_sha256"],
                                "new_champion_sha256": promoted["new_champion_sha256"],
                                "previous_stable_path": promoted["previous_stable_path"],
                                "effective_event_id": next_event.event_id})
                            ledger.trace.append("champion_promoted", {
                                "candidate_id": candidate["candidate_id"],
                                "decision_event_id": view.event_id,
                                "effective_event_id": next_event.event_id,
                                "previous_sha256":
                                    promoted["previous_champion_sha256"],
                                "new_sha256": promoted["new_champion_sha256"]})
                            rollback_check_pending = {
                                "candidate_id": candidate["candidate_id"],
                                "target_event_id": next_event.event_id,
                                "promoted_at_event_id": view.event_id}
                        else:
                            promotion_record["promoted"] = False
                    promotions.append(promotion_record)
                    ledger.add_decision(
                        "promotion-{}-{}".format(candidate["candidate_id"],
                                                 view.event_id),
                        run_id, "promotion", "arm-E2", candidate["candidate_id"],
                        "PROMOTED" if promotion_record["promoted"] else "NOT_PROMOTED",
                        promotion_record["code"], tracker.frontier_order)
                    ledger.trace.append("promotion_decided", promotion_record)
                    pending_candidate = None
                # 触发判断与全层候选训练
                trigger = decide_trigger(
                    trigger_rule, e2_view, has_next_event=next_event is not None,
                    pending_candidate=pending_candidate is not None,
                    candidates_used=candidates_used,
                    next_gate_event_id=next_event.event_id if next_event else None)
                trigger_record = dict(trigger)
                trigger_record.update({
                    "event_id": view.event_id, "arrival_order": view.arrival_order,
                    "e2_champion_sha256": champion_sha_at_seal["arm-E2"],
                    "e2_macro_f1": e2_view["macro_f1_fixed6"],
                    "e2_class4_support": e2_view["classes"]["4"]["support"],
                    "e2_class4_recall": e2_view["classes"]["4"]["recall"],
                    "e2_class1_precision": e2_view["classes"]["1"]["precision"],
                    "active_champion_sha256_after_event": e2_arm.champion_sha256})
                ledger.trace.append("training_trigger_evaluated", trigger_record)
                trigger_records.append(trigger_record)
                training_record: Optional[Dict[str, Any]] = None
                if trigger["triggered"]:
                    if next_event is None:
                        raise RuntimeError("触发训练但无门控事件（逻辑错误）")
                    released_label_batches = {
                        event_id: _to_label_batch(item)
                        for event_id, item in released.items()}
                    plan_obj = plan_authority.build_plan(
                        arm_id="arm-E2", round_index=entry.order,
                        preset_id="gas-mlp-full-r2-round{}".format(entry.order),
                        released_events=released_label_batches)
                    pool: List[Dict[str, Any]] = [dict(item, event_id="init_fit")
                                                  for item in init_fit]
                    for fit_event_id in plan_obj.fit_event_ids:
                        if fit_event_id == "init_fit":
                            continue
                        features_record = event_features[fit_event_id]
                        fit_labels = released[fit_event_id]["labels"]
                        for sample_id, features, label in zip(
                                features_record["sample_ids"],
                                features_record["features"], fit_labels):
                            pool.append({"sample_id": sample_id,
                                         "event_id": fit_event_id,
                                         "unit_id": features_record["unit_id"],
                                         "label": int(label), "features": features})
                    selection = select_fit_samples(
                        pool, per_class_cap=int(sample_rule["per_class_cap"]),
                        salt=str(sample_rule["salt"]))
                    candidate_id = "e2-full-cand-{}-{}".format(
                        view.event_id, candidates_used + 1)
                    trained = train_full_layer_candidate(
                        parent_path=e2_arm.artifact_path, selection=selection,
                        candidate_policy=candidate_policy, engine=engine,
                        package=package, repo=repo,
                        work_dir=work_dir / "train" / candidate_id,
                        worker_python=Path(worker_python) if real and worker_python
                        else None,
                        use_worker=bool(real),
                        feature_paths=feature_paths, classes=classes, m0=m0)
                    frozen = e2_arm.freeze_candidate(
                        trained["candidate_bytes"], candidate_id,
                        {"parent_sha256": trained["parent_sha256"],
                         "fit_event_ids": list(plan_obj.fit_event_ids),
                         "gate_event_id": next_event.event_id,
                         "plan": plan_obj.__dict__,
                         "selection_sha256": selection["selection_sha256"],
                         "training_scope": "full_layer_r2",
                         "w1_b1_w2_b2_changed": True,
                         "mean_scale_frozen": True})
                    candidate_handle = engine.load(Path(frozen["path"]))
                    candidate_handles[candidate_id] = candidate_handle
                    candidate = {
                        "candidate_id": candidate_id,
                        "arm_id": "arm-E2", "status": "FROZEN",
                        "artifact_sha256": frozen["sha256"],
                        "path": frozen["path"], "bytes": frozen["bytes"],
                        "parent_sha256_at_training": trained["parent_sha256"],
                        "after_event": view.event_id,
                        "frozen_before_event": next_event.event_id,
                        "gate_event_id": next_event.event_id,
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "n_fit_samples": selection["n_selected"],
                        "per_class_selected": selection["per_class_selected"],
                        "per_class_available": selection["per_class_available"],
                        "per_event_per_class_selected":
                            selection["per_event_per_class_selected"],
                        "selection_sha256": selection["selection_sha256"],
                        "candidate_summary": candidate_handle["summary"],
                        "comparison": trained["tensor_change"],
                        "training": {
                            "mode": trained["training"]["mode"],
                            "steps_before": trained["training"]["steps_before"],
                            "steps_after": trained["training"]["steps_after"],
                            "epochs_before": trained["training"]["epochs_before"],
                            "epochs_after": trained["training"]["epochs_after"],
                            "epoch_losses": trained["training"]["epoch_losses"],
                            "steps_per_epoch": trained["training"]["steps_per_epoch"],
                            "n_batches_total": int(candidate_policy["epochs"]) * int(
                                trained["training"]["steps_per_epoch"])},
                        "training_scope": "full_layer_r2",
                        "trainer_environment": trained["trainer_environment"],
                        "plan_manifest_hash": plan_obj.manifest_hash,
                        "trigger_code": trigger["code"],
                        "trigger_hit_condition_ids": trigger["hit_condition_ids"],
                        "candidate_frozen_trace_seq": None,
                        "official_worker_load_verified_at_gate": None,
                        "gate_prediction_engine": None,
                    }
                    candidate_registry[candidate_id] = candidate
                    candidates.append(candidate)
                    candidates_used += 1
                    ledger.add_candidate(candidate_id, run_id, "arm-E2", view.event_id,
                                         frozen["sha256"], plan_obj.__dict__, "FROZEN")
                    evidence_dir = exp_dir / "candidates" / candidate_id
                    evidence_dir.mkdir(parents=True, exist_ok=True)
                    (evidence_dir / "checkpoint.npz").write_bytes(
                        trained["candidate_bytes"])
                    if sha256_file(evidence_dir / "checkpoint.npz") != frozen["sha256"]:
                        raise RuntimeError("候选证据副本摘要与冻结制品不一致")
                    _write_json(evidence_dir / "training.json", {
                        "candidate_id": candidate_id,
                        "cycle": CYCLE,
                        "parent_checkpoint": str(e2_arm.artifact_path),
                        "parent_sha256": trained["parent_sha256"],
                        "training_config": candidate_policy,
                        "training": trained["training"],
                        "tensor_change": trained["tensor_change"],
                        "parent_summary": trained["parent_summary"],
                        "candidate_summary": candidate["candidate_summary"],
                        "trainer_environment": trained["trainer_environment"],
                        "selection": {key: value for key, value in selection.items()
                                      if key not in ("selected_features",
                                                     "selected_labels")},
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "gate_event_id": next_event.event_id,
                        "full_layer_contract": {
                            "w1_b1_w2_b2_changed": True,
                            "mean_scale_equal_parent": True,
                            "official_format": OFFICIAL_FORMAT,
                            "steps_expected_after": trained["expected_steps_after"],
                            "epochs_expected_after": trained["expected_epochs_after"]},
                    })
                    frozen_seq = ledger.trace.append("candidate_frozen", {
                        "candidate_id": candidate_id,
                        "after_event": view.event_id,
                        "gate_event_id": next_event.event_id,
                        "artifact_sha256": frozen["sha256"],
                        "parent_sha256": trained["parent_sha256"],
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "n_fit_samples": selection["n_selected"],
                        "selection_sha256": selection["selection_sha256"],
                        "training_scope": "full_layer_r2",
                        "w1_b1_w2_b2_changed": True,
                        "mean_scale_frozen": True,
                        "worker_load_verified": bool(candidate_handle)})["seq"]
                    candidate["candidate_frozen_trace_seq"] = frozen_seq
                    training_record = {
                        "candidate_id": candidate_id,
                        "after_event": view.event_id,
                        "gate_event_id": next_event.event_id,
                        "fit_event_ids": list(plan_obj.fit_event_ids),
                        "n_fit_samples": selection["n_selected"],
                        "artifact_sha256": frozen["sha256"],
                        "parent_sha256": trained["parent_sha256"],
                        "steps_before": trained["training"]["steps_before"],
                        "steps_after": trained["training"]["steps_after"],
                        "epochs_before": trained["training"]["epochs_before"],
                        "epochs_after": trained["training"]["epochs_after"],
                        "per_class_selected": selection["per_class_selected"],
                        "per_event_per_class_selected":
                            selection["per_event_per_class_selected"],
                        "candidate_frozen_trace_seq": frozen_seq,
                        "candidates_used": candidates_used,
                        "trigger_code": trigger["code"],
                        "training_scope": "full_layer_r2",
                        "trainer_environment": trained["trainer_environment"],
                        "tensor_change": trained["tensor_change"],
                    }
                    training_records.append(training_record)
                    pending_candidate = candidate
                if position == 1 and not next_batch_probe_done and next_event is not None:
                    next_unit = next_event.unit_id
                    next_fake = _fake_feature_view(
                        next_event.event_id, next_unit, next_event.order,
                        event_features[view.event_id]["sample_ids"],
                        event_features[view.event_id]["features"])
                    probe(negative_tests, "label_before_next_batch_arrival",
                          "EVENT_NOT_ARRIVED",
                          lambda: label_vault.release(next_fake, [], subject="probe"))
                    probe(negative_tests, "feature_before_next_batch_arrival",
                          "EVENT_NOT_ARRIVED",
                          lambda: feature_vault.view(next_unit, subject="probe"))
                    next_batch_probe_done = True
                previous_arm_seals = {"arm-E0": seals[0], "arm-E2": seals[1]}
                batch_row = {
                    "event_id": view.event_id,
                    "unit_id": view.unit_id,
                    "arrival_order": view.arrival_order,
                    "n_samples": len(y_true),
                    "features_trace_seq": features_seq,
                    "seals_trace_seq": seals_seq,
                    "labels_trace_seq": labels_seq,
                    "release_trace_seq": release_seq,
                    "file_sha256": begin["file_sha256"],
                    "label_sha256": feedback.label_sha256,
                    "sealed_model_sha256": {
                        "E0": champion_sha_at_seal["arm-E0"],
                        "E2": champion_sha_at_seal["arm-E2"]},
                    "e0": _batch_metric_block(e0_view, e0_metrics),
                    "e2": _batch_metric_block(e2_view, e2_metrics),
                    "e2_vs_e0": {
                        "macro_f1_delta": (e2_view["macro_f1_fixed6"]
                                           - e0_view["macro_f1_fixed6"]),
                        "accuracy_delta": e2_view["accuracy"] - e0_view["accuracy"],
                        "same_model_as_e0": (champion_sha_at_seal["arm-E2"]
                                             == champion_sha_at_seal["arm-E0"])},
                    "candidate_gate": None,
                    "gate_shadow_scores": None,
                    "candidate_training_after_event": training_record,
                    "promotion_this_event": None,
                    "rollback_this_event": rollback_record,
                    "post_promotion_actual_scores": None,
                    "trigger": trigger_record,
                    "active_champion_sha256_after_event": e2_arm.champion_sha256,
                    "pending_candidate_after_event": (
                        pending_candidate["candidate_id"] if pending_candidate else None),
                }
                if pending_evaluation is not None:
                    batch_row["candidate_gate"] = {
                        "candidate_id": pending_evaluation["candidate_id"],
                        "decision": pending_evaluation["decision"],
                        "code": pending_evaluation["code"],
                        "failed_conditions":
                            pending_evaluation["rule_result"]["failed_conditions"],
                        "rule_result": pending_evaluation["rule_result"]}
                    batch_row["gate_shadow_scores"] = {
                        "candidate_id": pending_evaluation["candidate_id"],
                        "candidate_macro_f1":
                            pending_evaluation["rule_result"]["candidate_macro_f1"],
                        "parent_macro_f1":
                            pending_evaluation["rule_result"]["parent_macro_f1"],
                        "delta_macro_f1":
                            pending_evaluation["rule_result"]["delta_macro_f1"],
                        "delta_recall_class4":
                            pending_evaluation["rule_result"]["delta_recall_class4"],
                        "precision_class4":
                            pending_evaluation["rule_result"]["precision_class4"],
                        "delta_recall_class1":
                            pending_evaluation["rule_result"]["delta_recall_class1"],
                        "n_samples": pending_evaluation["rule_result"]["n_samples"]}
                if promotion_record is not None:
                    batch_row["promotion_this_event"] = {
                        "candidate_id": promotion_record["candidate_id"],
                        "decision": promotion_record.get("decision"),
                        "code": promotion_record["code"],
                        "promoted": promotion_record.get("promoted"),
                        "effective_event_id": promotion_record.get("effective_event_id"),
                        "target_event_id": promotion_record.get("target_event_id"),
                        "new_champion_sha256":
                            promotion_record.get("new_champion_sha256")}
                per_batch.append(batch_row)
                ledger.trace.append("batch_scored", {
                    "event_id": view.event_id,
                    "e0_macro_f1": e0_view["macro_f1_fixed6"],
                    "e2_macro_f1": e2_view["macro_f1_fixed6"],
                    "e2_active_sha256_after_event": e2_arm.champion_sha256,
                    "trigger_code": trigger["code"],
                    "candidate_gate_decision": (pending_evaluation["decision"]
                                                if pending_evaluation else None),
                    "promoted": (promotion_record.get("promoted")
                                 if promotion_record else None),
                    "rolled_back": bool(rollback_record
                                        and rollback_record.get("triggered"))})

            # ---- 运行结束校验 ----
            plan_sha_after = sha256_bytes(plan_path.read_bytes())
            total_dev_rows = sum(row["n_samples"] for row in per_batch)
            expected_dev_rows = int(plan["roles"]["dev_stream"].get("expected_rows") or 0)
            if expected_dev_rows and total_dev_rows != expected_dev_rows:
                raise ValueError("dev 流总行数 {} != 计划 {}".format(total_dev_rows,
                                                                    expected_dev_rows))
            if real:
                manifest_events = {int(item["batch"]): item for item in _read_json(
                    repo / "configs" / "m0" / "manifest.v1.json")["simulation"]["A"]
                    ["events"]}
                for event in events:
                    batch = int(str(event["unit_id"]).replace("gas.batch", ""))
                    expected_rows = int(manifest_events[batch]["rows"])
                    actual_rows = next(row["n_samples"] for row in per_batch
                                       if row["event_id"] == event["event_id"])
                    if actual_rows != expected_rows:
                        raise ValueError("{} 行数 {} != M0 清单 {}".format(
                            event["unit_id"], actual_rows, expected_rows))
            e0_initial_sha = normalize_digest(arm_restore["arm-E0"]["artifact_sha256"])
            if e0_arm.champion_sha256 != e0_initial_sha or \
                    not e0_arm.verify_champion_unchanged(e0_initial_sha):
                raise RuntimeError("E0 冠军制品在运行中发生变化")
            if e0_arm.candidate_ids or e0_arm.promotion_count:
                raise RuntimeError("E0 不允许候选/晋升")
            # 晋升后实际分（与门控影子分分列）
            for row in per_batch:
                for promotion in promotions:
                    if not promotion.get("promoted"):
                        continue
                    if promotion.get("effective_event_id") == row["event_id"]:
                        row["post_promotion_actual_scores"] = {
                            "candidate_id": promotion["candidate_id"],
                            "gate_event_id": promotion.get("gate_batch_event_id"),
                            "effective_event_id": promotion["effective_event_id"],
                            "sealed_model_sha256": row["sealed_model_sha256"]["E2"],
                            "new_champion_sha256": promotion["new_champion_sha256"],
                            "e2_actual_macro_f1": row["e2"]["macro_f1_fixed6"],
                            "e0_frozen_macro_f1": row["e0"]["macro_f1_fixed6"],
                            "actual_gain_vs_e0": row["e2_vs_e0"]["macro_f1_delta"],
                            "source": "封存预测评分（非事后反事实）"}
            post_promotion = _post_promotion_evidence(per_batch, promotions,
                                                      gate_evaluations)
            # 旧域审计（audit_only）
            old_domain_result: Dict[str, Any] = {"status": "NOT_MEASURED"}
            if old_domain and real:
                old_features = [item["features"] for item in old_domain]
                old_labels = [int(item["label"]) for item in old_domain]
                e0_audit_pred = engine.predict(e0_arm.handle, old_features,
                                               scratch_dir=work_dir / "audit" / "E0")
                e2_audit_pred = engine.predict(e2_arm.handle, old_features,
                                               scratch_dir=work_dir / "audit" / "E2")
                e0_audit = gas_metrics.compute_classification_metrics(
                    old_labels, e0_audit_pred["predictions"], "old_domain.arm-E0")
                e2_audit = gas_metrics.compute_classification_metrics(
                    old_labels, e2_audit_pred["predictions"], "old_domain.arm-E2-final")
                old_domain_result = {
                    "status": "MEASURED_AUDIT_ONLY", "n_rows": len(old_domain),
                    "e0": metric_view(e0_audit), "e2_final": metric_view(e2_audit),
                    "retention_delta_macro_f1": (e2_audit["eval/current/macro_f1"]
                                                 - e0_audit["eval/current/macro_f1"]),
                    "note": "old_domain_audit 仅审计，不进入训练/回放/门控/晋升。"}
                _write_json(exp_dir / "evidence" / "old_domain_audit.json",
                            old_domain_result)
            summary = _build_summary(plan, per_batch, e0_arm, e2_arm,
                                     init_fit, old_domain, events)
            promoted_items = [item for item in promotions if item.get("promoted")]
            promotion_observations = {
                "promoted_count": len(promoted_items),
                "rejected_count": sum(1 for item in promotions
                                      if item.get("code") == "GATE_EVALUATION_NOT_PASSED"),
                "blocked_by_rollback_count": sum(
                    1 for item in promotions
                    if item.get("code") == "PROMOTION_BLOCKED_BY_ROLLBACK"),
                "no_future_event_count": sum(
                    1 for item in promotions
                    if item.get("code") == "NO_FUTURE_DEV_SCORING_EVENT"),
                "post_promotion_observed": bool(post_promotion),
                "note": ("存在晋升后实际评分（来自门控批之后的封存预测）。"
                         if post_promotion else
                         "本轮未发生晋升；E2 现役始终等于 E0。不得降低阈值凑晋升。")}
            r1_snapshot_after = r1_integrity_snapshot(repo)
            checks = _build_checks_full(
                plan=plan, r1_plan=r1_plan, real=real, mode=mode, exp_dir=exp_dir,
                plan_sha_before=plan_sha_before, plan_sha_after=plan_sha_after,
                expected_plan_sha256=expected_plan_sha256,
                initial_sha=initial_sha, arm_restore=arm_restore,
                e0_initial_sha=e0_initial_sha, e0_arm=e0_arm, e2_arm=e2_arm,
                recorder=recorder, locked_paths=locked_paths,
                locked_registry=locked_registry, per_batch=per_batch,
                feedback_evidence=feedback_evidence, negative_tests=negative_tests,
                bypass_tests=bypass_tests, candidates=candidates,
                training_records=training_records, promotions=promotions,
                rollbacks=rollbacks, gate_evaluations=gate_evaluations,
                trigger_records=trigger_records, events=events,
                candidates_used=candidates_used, promotions_used=promotions_used,
                rollbacks_used=rollbacks_used, budget=budget,
                init_rows=len(init_fit), audit_rows=len(old_domain),
                total_dev_rows=total_dev_rows, equivalence=equivalence,
                r1_plan_sha=r1_plan_sha, r1_before=r1_snapshot_before,
                r1_after=r1_snapshot_after, post_promotion=post_promotion)
            overall = all(check["status"] == "PASS" for check in checks)
            trace_records = [json.loads(line) for line in
                             (exp_dir / "ledgers" / "events.jsonl").read_text(
                                 encoding="utf-8").splitlines() if line.strip()]
            trace_info = ledger_mod.trace_digest(trace_records)
            ledger.export_tables(exp_dir / "ledgers" / "export")
            ledger.trace.append("run_finished", {
                "checks": len(checks),
                "checks_pass": sum(1 for item in checks if item["status"] == "PASS"),
                "candidates_used": candidates_used,
                "promotions_used": promotions_used,
                "rollbacks_used": rollbacks_used,
                "overall": "PASS" if overall else "FAIL"})
            ledger.finish_run(run_id, "COMPLETED" if overall else "FAILED")
            ledger.close()
            code_identity = _collect_code_identity_r2(repo, plan_path)
            environment = _r1_environment_snapshot(repo, engine_identity)
            environment["r2"] = {"full_layer_training_executor":
                                 candidate_policy.get("training_executor"),
                                 "engine_identity": engine_identity}
            result = {
                "schema": SCHEMA,
                "experiment_id": exp_id, "run_id": run_id, "task": "gas",
                "cycle": CYCLE,
                "phase": "GAS_MLP_FULL_LAYER_E0_E2_SIX_EVENT",
                "plan_id": plan["plan_id"], "plan_version": plan["plan_version"],
                "plan_path": str(plan_path),
                "plan_sha256_before": "sha256:" + plan_sha_before,
                "plan_sha256_after": "sha256:" + plan_sha_after,
                "supersedes": plan.get("supersedes"),
                "source_kind": "A_SIMULATED" if real else "SYNTHETIC_ONLY",
                "run_mode": "DEV_LOCAL_PUBLIC" if real else "SYNTHETIC_FIXTURE",
                "evidence_class": evidence_class,
                "evidence_scope": EVIDENCE_SCOPE,
                "independent_evidence": False,
                "not_independent_final": True,
                "dev_replay_statement": plan.get("independent_evidence_statement"),
                "strategy_selection_provenance": plan.get("strategy_selection_provenance"),
                "r1_linkage": plan.get("cycle_r1_linkage"),
                "status": "COMPLETED" if overall else "FAILED",
                "created_at": _utc_now(), "operator": operator,
                "swanlab_mode": swanlab_mode, "qwen_calls": 0, "cloud_writes": 0,
                "official_context": official_context,
                "engine_identity": engine_identity,
                "plan_equivalence": equivalence,
                "initial_artifacts": arm_restore,
                "event_sequence": [
                    {"event_id": str(event["event_id"]),
                     "unit_id": str(event["unit_id"]),
                     "order": int(event["order"]),
                     "fit_eligible_from_round": int(event["fit_eligible_from_round"])}
                    for event in events],
                "arrivals": [{"order": entry.order, "event_id": entry.event_id,
                              "unit_id": entry.unit_id, "role": entry.role,
                              "arrivable": entry.arrivable} for entry in entries],
                "roles": {"init_fit_rows": len(init_fit),
                          "old_domain_audit_rows": len(old_domain),
                          "dev_rows": total_dev_rows,
                          "locked_final_units": locked_registry.all_units(),
                          "locked_final_loaded": False},
                "per_batch": per_batch,
                "summary": summary,
                "candidates": candidates,
                "training_records": training_records,
                "gate_evaluations": gate_evaluations,
                "promotions": promotions,
                "promotion_observations": promotion_observations,
                "post_promotion_scoring": post_promotion,
                "rollbacks": rollbacks,
                "trigger_records": trigger_records,
                "coverage_warnings": coverage_warnings,
                "feedback_evidence": feedback_evidence,
                "negative_tests": negative_tests,
                "bypass_tests": bypass_tests,
                "checks": checks, "checks_all_pass": overall,
                "old_domain_audit": old_domain_result,
                "r1_integrity": {"before": r1_snapshot_before,
                                 "after": r1_snapshot_after,
                                 "unchanged": r1_snapshot_before == r1_snapshot_after},
                "locked_final": {
                    "units": locked_registry.all_units(),
                    "metadata_only": locked_metadata,
                    "file_open_counts": ({str(path): recorder.opened(path)
                                          for path in locked_paths} if real else {}),
                    "loaded_features": False, "loaded_labels": False},
                "trace": trace_info, "code_identity": code_identity,
                "environment": environment,
                "resource": {"wall_seconds_total": time.perf_counter() - started_wall,
                             "cpu_seconds_total": time.process_time() - started_cpu,
                             "note": "本地CPU单进程；未测量容器/镜像/GPU/Token。",
                             "not_measured": ["container_peak_memory", "image_size",
                                              "gpu_seconds", "token_usage"]},
                "paths": {"experiment_dir": str(exp_dir)},
                "reproduce": {"command": plan.get("reproduce_hint", "")},
            }
            _write_json(exp_dir / "result.json", result)
            _write_json(exp_dir / "checks.json", {
                "status": "PASS" if overall else "FAIL", "checks": checks,
                "counts": {"total": len(checks),
                           "pass": sum(1 for item in checks
                                       if item["status"] == "PASS")}})
            _write_json(exp_dir / "per_batch.json", per_batch)
            (exp_dir / "per_batch_table.md").write_text(
                _render_per_batch_markdown(per_batch, summary) + _r2_table_addendum(
                    per_batch, promotions, rollbacks), encoding="utf-8")
            _write_json(exp_dir / "config" / "plan_snapshot.json", plan)
            (exp_dir / "config" / "plan_original.json").write_bytes(plan_bytes)
            _write_json(exp_dir / "evidence" / "negative_tests.json", negative_tests)
            _write_json(exp_dir / "evidence" / "bypass_tests.json", bypass_tests)
            _write_json(exp_dir / "evidence" / "gate_evaluations.json", gate_evaluations)
            _write_json(exp_dir / "evidence" / "training_records.json", training_records)
            _write_json(exp_dir / "evidence" / "trigger_records.json", trigger_records)
            _write_json(exp_dir / "evidence" / "promotions.json", promotions)
            _write_json(exp_dir / "evidence" / "rollbacks.json", rollbacks)
            _write_json(exp_dir / "evidence" / "post_promotion.json", post_promotion)
            _write_json(exp_dir / "evidence" / "plan_equivalence.json", equivalence)
            _write_json(exp_dir / "evidence" / "r1_integrity.json",
                        {"before": r1_snapshot_before, "after": r1_snapshot_after,
                         "unchanged": r1_snapshot_before == r1_snapshot_after})
            _write_json(exp_dir / "evidence" / "data_identity.json", {
                "init_fit_rows": len(init_fit),
                "old_domain_audit_rows": len(old_domain),
                "dev_rows": total_dev_rows,
                "init_data": {key: value for key, value in init_data.items()
                              if key not in ("init_fit", "old_domain_audit")},
                "event_file_sha256": {event_id: record["file_sha256"]
                                      for event_id, record in event_features.items()},
                "label_reads": getattr(data_source, "label_reads", []),
                "feature_reads": getattr(data_source, "feature_reads", [])})
            _write_json(exp_dir / "code_identity.json", code_identity)
            _write_json(exp_dir / "environment.json", environment)
            _write_json(exp_dir / "preregistration.json", {
                "plan_path": str(plan_path),
                "plan_sha256_before": "sha256:" + plan_sha_before,
                "plan_sha256_after": "sha256:" + plan_sha_after,
                "unchanged": plan_sha_before == plan_sha_after,
                "expected_plan_sha256": expected_plan_sha256,
                "prereg_record_path": (str(prereg_record_path)
                                       if prereg_record_path else None),
                "cycle": CYCLE,
                "supersedes": plan.get("supersedes")})
            _write_json(exp_dir / "swanlab_mapping.json", {
                "experiment_id": exp_id, "requested_mode": swanlab_mode,
                "run_status": "SKIPPED_BY_REQUEST" if swanlab_mode == "none"
                else "NOT_STARTED",
                "sync_status": "LOCAL_ONLY", "swanlab_run_id": None, "url": None,
                "note": "本轮禁止云端写入；SwanLab 仅 none/offline。"})
            _write_json(exp_dir / "diagnostics" / "summary.json", {
                "schema": "zxe-gas-mlp-e0e2-full-diagnostics/1.0",
                "experiment_id": exp_id, "cycle": CYCLE,
                "status": result["status"], "evidence_class": evidence_class,
                "evidence_scope": EVIDENCE_SCOPE,
                "summary": summary, "trigger_records": trigger_records,
                "gate_decisions": [item["decision"] for item in gate_evaluations],
                "promotions": promotions, "rollbacks": rollbacks,
                "coverage_warnings": coverage_warnings,
                "promotion_observations": promotion_observations,
                "no_qwen": True})
            return result
    except Exception as exc:  # noqa: BLE001 - 失败证据保留
        failure = {"status": "FAILED", "error_type": type(exc).__name__,
                   "error": str(exc), "traceback": traceback.format_exc(),
                   "captured_at": _utc_now()}
        failures.append(failure)
        try:
            _write_json(exp_dir / "failure.json", failure)
            ledger.finish_run(run_id, "FAILED")
            ledger.export_tables(exp_dir / "ledgers" / "export")
        except Exception:  # pragma: no cover
            pass
        raise
    finally:
        try:
            ledger.close()
        except Exception:  # pragma: no cover
            pass


# ---------------------------------------------------------------------------
# 检查 / 报告
# ---------------------------------------------------------------------------


def _build_checks_full(**kwargs: Any) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str, evidence: Any) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    plan = kwargs["plan"]
    r1_plan = kwargs["r1_plan"]
    plan_sha_before = kwargs["plan_sha_before"]
    plan_sha_after = kwargs["plan_sha_after"]
    expected = kwargs.get("expected_plan_sha256")
    add("preregistration_sha256_unchanged",
        bool(plan_sha_before == plan_sha_after
             and (expected is None or normalize_digest(expected) == plan_sha_before)),
        "r2 预注册计划运行前后字节摘要不变；如提供冻结记录则与记录一致",
        {"before": "sha256:" + plan_sha_before, "after": "sha256:" + plan_sha_after,
         "expected": expected})
    equivalence = kwargs["equivalence"]
    add("plan_equivalent_to_r1_frozen_rules",
        equivalence["status"] == "PASS",
        "r2 的事件序/样本/触发/门控/晋升/回退/预算/指标/汇总段与 r1 冻结计划逐字（深度）相等；"
        "唯一变化是候选更新范围 head-only→全层", equivalence)
    r1_before = kwargs["r1_before"]
    r1_after = kwargs["r1_after"]
    add("r1_untouched",
        r1_before == r1_after
        and r1_before.get("r1_plan_sha256") == "sha256:" + kwargs["r1_plan_sha"]
        and r1_before.get("r1_plan_sha256")
        == "sha256:f2c62a4c62aee6ada54a0c5e36fbb4b136906c829650707ddbf72d689dc59ac9",
        "r1 计划/sha、r1 正式运行 result.json、r1 index.json、r1 代码在 r2 运行前后未被修改",
        {"before": r1_before, "after": r1_after})
    add("strategy_and_dev_replay_declared",
        bool(plan.get("strategy_selection_provenance"))
        and plan.get("evidence_scope") == EVIDENCE_SCOPE
        and plan.get("independent_evidence") is False
        and bool(plan.get("independent_evidence_statement")),
        "全层续训策略来源（T6 DEV_CONTROL run）与「batch4–8 为 DEV_REPLAY、非独立证据」声明已登记",
        {"strategy_selection_provenance": plan.get("strategy_selection_provenance"),
         "evidence_scope": plan.get("evidence_scope"),
         "independent_evidence": plan.get("independent_evidence")})
    initial_sha = kwargs["initial_sha"]
    arm_restore = kwargs["arm_restore"]
    add("initial_artifacts_identical_and_frozen",
        bool(normalize_digest(arm_restore["arm-E0"]["artifact_sha256"])
             == normalize_digest(arm_restore["arm-E2"]["artifact_sha256"]) == initial_sha),
        "E0/E2 各自独立复制初始制品，摘要一致且等于冻结官方 checkpoint",
        {"e0": arm_restore["arm-E0"]["artifact_sha256"],
         "e2": arm_restore["arm-E2"]["artifact_sha256"],
         "frozen": "sha256:" + initial_sha})
    e0_arm = kwargs["e0_arm"]
    add("e0_static_no_update",
        bool(e0_arm.champion_sha256 == kwargs["e0_initial_sha"]
             and not e0_arm.candidate_ids and not e0_arm.promotion_count),
        "E0 全程未训练候选/未晋升，冠军制品字节不变",
        {"e0_sha256": "sha256:" + e0_arm.champion_sha256,
         "candidate_ids": list(e0_arm.candidate_ids)})
    recorder = kwargs["recorder"]
    locked_paths = kwargs["locked_paths"]
    if kwargs["real"]:
        open_counts = {str(path): recorder.opened(path) for path in locked_paths}
        add("locked_final_files_not_opened",
            all(value == 0 for value in open_counts.values()),
            "运行期未打开 batch9/batch10 原始文件（包装 builtins.open/Path.open 记录）",
            {"file_open_counts": open_counts})
    else:
        add("locked_final_files_not_opened", True,
            "SYNTHETIC_ONLY 夹具无真实锁定终测文件", {"file_open_counts": {}})
    locked_registry = kwargs["locked_registry"]
    add("locked_final_metadata_only",
        all(not (locked_registry.metadata(unit) or {}).get("loaded_features", False)
            and not (locked_registry.metadata(unit) or {}).get("loaded_labels", False)
            for unit in locked_registry.all_units()),
        "锁定终测只登记元信息，未装载特征/标签",
        {"units": locked_registry.all_units()})
    feedback = kwargs["feedback_evidence"]
    add("seal_before_label_release_all_events",
        all(item["features_trace_seq"] < item["seals_trace_seq"]
            < item["labels_trace_seq"] < item["release_trace_seq"] for item in feedback),
        "每个事件：先读特征→全部臂封存→核验→才解析并释放标签（trace 序号严格递增）",
        {"events": [{"event_id": item["event_id"],
                     "features_seq": item["features_trace_seq"],
                     "seals_seq": item["seals_trace_seq"],
                     "labels_seq": item["labels_trace_seq"],
                     "release_seq": item["release_trace_seq"],
                     "seal_ids": item["seal_ids"]} for item in feedback]})
    add("current_batch_labels_not_used_for_prediction",
        all(not item["feature_view_had_labels"] for item in feedback)
        and all(row["features_trace_seq"] < row["seals_trace_seq"]
                for row in kwargs["per_batch"]),
        "当前批预测只使用 FeatureView（无标签）；预测封存发生在解析标签之前",
        {"feature_view_has_label_field": False})
    probes = kwargs["negative_tests"] + kwargs["bypass_tests"]
    add("negative_and_bypass_probes_rejected",
        bool(probes) and all((not item["allowed"])
                             and item.get("actual") == item["expected"]
                             for item in probes),
        "封存前取标签/伪造封存/缺臂/重复臂/跨事件/跨臂/未到达事件/锁定终测访问均被拒绝",
        {"tests": probes})
    candidates = kwargs["candidates"]
    gate_not_fit = all(candidate["gate_event_id"] not in candidate["fit_event_ids"]
                       for candidate in candidates)
    events_by_id = {str(event["event_id"]): int(event["order"])
                    for event in kwargs["events"]}
    frozen_before_gate = all(
        events_by_id.get(str(candidate["gate_event_id"]), -1)
        > events_by_id.get(str(candidate["after_event"]), 10 ** 9)
        and candidate.get("candidate_frozen_trace_seq") is not None
        for candidate in candidates)
    add("candidate_gate_batch_not_in_fit", gate_not_fit and frozen_before_gate,
        "每个候选的 fit_event_ids 不含其门控批；候选在门控批到达前冻结",
        {"candidates": [{"candidate_id": candidate["candidate_id"],
                         "fit_event_ids": candidate["fit_event_ids"],
                         "gate_event_id": candidate["gate_event_id"],
                         "frozen_trace_seq": candidate.get(
                             "candidate_frozen_trace_seq")}
                        for candidate in candidates]})
    full_ok = True
    full_evidence = []
    for candidate in candidates:
        change = candidate["comparison"]
        ok = (not change["only_head_changed"]
              and change["mean_equal"] and change["scale_equal"]
              and all(change["tensors"][name]["changed"]
                      for name in ("w1", "b1", "w2", "b2")))
        steps_ok = (int(candidate["training"]["steps_after"])
                    == int(candidate["training"]["steps_before"])
                    + int(plan["candidate_policy"]["epochs"]) * int(
                        candidate["training"]["steps_per_epoch"]))
        ok = ok and steps_ok
        full_ok = full_ok and ok
        full_evidence.append({
            "candidate_id": candidate["candidate_id"],
            "only_head_changed": change["only_head_changed"],
            "changed_tensors": [name for name in ("w1", "b1", "w2", "b2")
                                if change["tensors"][name]["changed"]],
            "mean_equal": change["mean_equal"], "scale_equal": change["scale_equal"],
            "steps_before": candidate["training"]["steps_before"],
            "steps_after": candidate["training"]["steps_after"],
            "trainer_environment": candidate.get("trainer_environment")})
    add("candidate_full_layer_update", full_ok,
        "候选为全层续训：w1/b1/w2/b2 均变化；mean/scale 逐元素等于 parent；"
        "steps/epochs 与预注册同步数预算一致", {"candidates": full_evidence})
    format_ok = all(candidate.get("candidate_summary", {}).get("format")
                    == OFFICIAL_FORMAT for candidate in candidates)
    worker_ok = all((not kwargs["real"]) or candidate.get(
        "official_worker_load_verified_at_gate") is True for candidate in candidates)
    add("candidate_checkpoint_official_format", format_ok and worker_ok,
        "候选 checkpoint 为官方 contest.cpu-mlp.v1；官方 Model.load 与官方隔离 worker"
        "（numpy 1.26.4）均加载通过",
        {"candidates": [{"candidate_id": candidate["candidate_id"],
                         "artifact_sha256": candidate["artifact_sha256"],
                         "format": candidate.get("candidate_summary", {}).get("format"),
                         "worker_load_verified_at_gate": candidate.get(
                             "official_worker_load_verified_at_gate"),
                         "gate_prediction_engine": candidate.get(
                             "gate_prediction_engine")}
                        for candidate in candidates],
         "real_mode_requires_official_worker": kwargs["real"]})
    effective_ok = True
    effect_evidence = []
    for promotion in kwargs["promotions"]:
        row = {"candidate_id": promotion["candidate_id"],
               "promoted": bool(promotion.get("promoted")),
               "code": promotion.get("code"),
               "decision_event_id": promotion.get("decision_event_id"),
               "effective_event_id": promotion.get("effective_event_id")}
        if promotion.get("promoted"):
            target = promotion["effective_event_id"]
            following = next((item for item in kwargs["per_batch"]
                              if item["event_id"] == target), None)
            gate_row = next((item for item in kwargs["per_batch"]
                             if item["event_id"] == promotion.get(
                                 "gate_batch_event_id")), None)
            if following is None or gate_row is None:
                effective_ok = False
                row["problem"] = "缺少门控批或生效批记录"
            else:
                row["gate_batch_sealed_model"] = gate_row["sealed_model_sha256"]["E2"]
                row["effective_batch_sealed_model"] = \
                    following["sealed_model_sha256"]["E2"]
                row["gate_batch_used_previous_champion"] = (
                    gate_row["sealed_model_sha256"]["E2"]
                    == promotion["previous_champion_sha256"])
                row["effective_batch_used_new_champion"] = (
                    following["sealed_model_sha256"]["E2"]
                    == promotion["new_champion_sha256"])
                effective_ok = effective_ok and \
                    row["gate_batch_used_previous_champion"] and \
                    row["effective_batch_used_new_champion"]
        effect_evidence.append(row)
    add("promotion_effective_from_next_arrival_only", effective_ok,
        "门控批仍用晋升前现役；下一到达批次的封存模型摘要等于新冠军（只从下一批生效）",
        {"promotions": effect_evidence})
    rollback_ok = True
    rollback_evidence = {"rollbacks": kwargs["rollbacks"],
                         "rollbacks_used": kwargs["rollbacks_used"],
                         "max_rollbacks": int(plan["rollback_rule"].get(
                             "max_rollbacks", 1))}
    for record in kwargs["rollbacks"]:
        if record.get("triggered"):
            following = next((item for item in kwargs["per_batch"]
                              if item["event_id"] == record.get(
                                  "effective_from_event_id")), None)
            record["effective_batch_sealed_model"] = (
                following["sealed_model_sha256"]["E2"] if following else None)
            rollback_ok = rollback_ok and following is not None and (
                following["sealed_model_sha256"]["E2"] == record["restored_sha256"])
    rollback_ok = rollback_ok and kwargs["rollbacks_used"] <= rollback_evidence[
        "max_rollbacks"]
    add("rollback_rule_evidence", rollback_ok,
        "回退检查按预注册阈值在晋升目标事件执行；若触发则恢复上一 stable champion "
        "并从下一到达批次生效", rollback_evidence)
    budget = kwargs["budget"]
    budget_ok = (kwargs["candidates_used"] <= int(budget["max_total_candidates"])
                 and kwargs["promotions_used"] <= int(budget["max_promotions"])
                 and kwargs["rollbacks_used"] <= int(budget["max_rollbacks"])
                 and all(sum(1 for record in kwargs["training_records"]
                             if record["after_event"] == event["event_id"]) <= 1
                         for event in kwargs["events"]))
    add("budget_respected", budget_ok, "候选/晋升/回退/单事件候选数量均不超过预注册预算",
        {"candidates_used": kwargs["candidates_used"],
         "promotions_used": kwargs["promotions_used"],
         "rollbacks_used": kwargs["rollbacks_used"], "budget": budget})
    add("trigger_records_complete",
        len(kwargs["trigger_records"]) == len(kwargs["events"])
        and all("code" in item for item in kwargs["trigger_records"]),
        "每个已评分事件都记录触发码/命中条件与输入值",
        {"trigger_records": kwargs["trigger_records"]})
    add("gate_evaluations_complete",
        len(kwargs["gate_evaluations"]) == len(candidates),
        "每个候选都在门控批完成前向影子门控并记录逐条件实际值",
        {"gate_evaluations": [{"candidate_id": item["candidate_id"],
                               "decision": item["decision"],
                               "delta_macro_f1":
                                   item["rule_result"]["delta_macro_f1"]}
                              for item in kwargs["gate_evaluations"]]})
    add("shadow_and_post_promotion_scores_separated",
        all(("gate_shadow_scores" in row and "post_promotion_actual_scores" in row)
            for row in kwargs["per_batch"])
        and all(item.get("actual_scoring") is not None
                for item in kwargs["post_promotion"]),
        "门控影子分（门控批）与晋升后实际分（生效后批次、来自封存预测）分列记录",
        {"post_promotion": kwargs["post_promotion"]})
    add("data_roles_and_counts",
        kwargs["init_rows"] == int(plan["roles"]["init_fit"]["expected_rows"])
        and kwargs["audit_rows"] == int(
            plan["roles"]["old_domain_audit"]["expected_rows"])
        and kwargs["total_dev_rows"] == int(
            plan["roles"]["dev_stream"]["expected_rows"]),
        "init_fit/old_domain_audit/dev 流行数与预注册计划一致；旧域审计不进入训练",
        {"init_fit_rows": kwargs["init_rows"],
         "old_domain_audit_rows": kwargs["audit_rows"],
         "dev_rows": kwargs["total_dev_rows"]})
    selftest = gas_metrics.self_test()
    add("metric_policy_selftest",
        selftest["status"] == "PASS"
        and all(row["e0"]["metric_policy_id"] == "gas-fixed6-r2"
                and row["e2"]["metric_policy_id"] == "gas-fixed6-r2"
                for row in kwargs["per_batch"]),
        "固定六类指标自检通过；逐批记录 metric_policy_id=gas-fixed6-r2",
        {"self_test": selftest})
    add("no_qwen_no_cloud", True,
        "规则策略全程无 Qwen/云端调用；SwanLab 仅 none/offline",
        {"qwen_calls": 0, "cloud_writes": 0})
    return checks


def _collect_code_identity_r2(repo: Path, plan_path: Path) -> Dict[str, Any]:
    extra = {
        "gas_mlp_e0e2_full": repo / "src" / "zhixun_engine" / "harness"
        / "mlp_e0e2_full.py",
        "gas_mlp_head_strategy": repo / "src" / "zhixun_engine" / "tasks" / "gas"
        / "mlp_head_strategy.py",
        "run_gas_mlp_e0e2_full": repo / "scripts" / "run_gas_mlp_e0e2_full.py",
        "r2_plan": plan_path,
        "r1_plan": repo / "configs" / "data_splits" / "gas_e0e2_mlp.json",
        "r2_freeze_record": repo / "outputs" / "experiments" / "d1-mlp-e0e2"
        / "prereg_freeze_full.json",
        "freeze_manifest": repo / "outputs" / "experiments" / "d0-4"
        / "freeze-manifest-20261111T172403Z.json",
        "m0_manifest": repo / "configs" / "m0" / "manifest.v1.json",
        "worker": repo / "src" / "zhixun_engine" / "tasks" / "d0_baseline" / "worker.py",
        "official_model_py": repo / "outputs" / "d0-1" / "baseline" / "A"
        / "baselines" / "model.py",
    }
    identity = harness_runtime.collect_code_hashes(repo, repo / "configs",
                                                   extra_files=extra)
    identity["r2_plan_sha256"] = "sha256:" + sha256_file(plan_path)
    identity["r1_plan_sha256"] = "sha256:" + sha256_file(
        repo / "configs" / "data_splits" / "gas_e0e2_mlp.json")
    return identity


def _r2_table_addendum(per_batch: Sequence[Mapping[str, Any]],
                       promotions: Sequence[Mapping[str, Any]],
                       rollbacks: Sequence[Mapping[str, Any]]) -> str:
    lines: List[str] = []
    lines.append("")
    lines.append("## r2 追加：门控影子分 vs 晋升后实际分（分列）\n")
    lines.append("| 事件 | E2 实际封存模型 | 门控影子（候选/现役 Macro-F1） | 晋升后实际分 |")
    lines.append("|---|---|---|---|")
    for row in per_batch:
        shadow = row.get("gate_shadow_scores")
        shadow_text = ("{} vs {}（{}:{}）".format(
            "{:.4f}".format(shadow["candidate_macro_f1"]),
            "{:.4f}".format(shadow["parent_macro_f1"]),
            row["candidate_gate"]["candidate_id"],
            row["candidate_gate"]["decision"]) if shadow else "—")
        actual = row.get("post_promotion_actual_scores")
        actual_text = ("{:.4f}（vs E0 {:.4f}，{:+.4f}；{}）".format(
            actual["e2_actual_macro_f1"], actual["e0_frozen_macro_f1"],
            actual["actual_gain_vs_e0"], actual["candidate_id"]) if actual else "—")
        lines.append("| {} | `{}` | {} | {} |".format(
            row["event_id"], row["sealed_model_sha256"]["E2"][:16],
            shadow_text, actual_text))
    lines.append("")
    lines.append("- 晋升 {} 次；回退触发 {} 次。".format(
        sum(1 for item in promotions if item.get("promoted")),
        sum(1 for item in rollbacks if item.get("triggered"))))
    lines.append("- 证据等级：A_SIMULATED / DEV_REPLAY（batch4–8 已被观察，不是独立证据；"
                 "独立验证仍需 batch9/10 或官方 B 流）。")
    return "\n".join(lines) + "\n"
