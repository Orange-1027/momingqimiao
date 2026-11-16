# -*- coding: utf-8 -*-
"""气体逐批漂移归因诊断：计算**事实**，不做门控决策（T8）。

职责边界
--------
- 通用统计量（等频分箱、JS/PSI、冻结参照、零假设阈值校准、稳定证据 ID）在
  ``zhixun_engine.learning.reference`` / ``zhixun_engine.learning.drift``；
- 本模块只做气体专用编排：原始 .dat 的两阶段读取（先特征、后受控标签）、
  质量通道、输入通道、性能通道、类别构成与错分来源、物理解释假设、`diagnosis.json` /
  `evidence_registry` / `drift_evidence` 契约组装与自检；
- **不修改门控实现、不训练、不晋升**：手册 STAGE/REJECT/DEFER 与现行气体门控
  PASS/REJECT 语义不同，诊断只给事实与 ``trigger_hint`` 建议（docs/gas-diagnostics.md 注明）。

三通道分离（手册 7.1）
----------------------
- 质量通道（``quality``）：字段/单位/缺失/异常/重复；失败只进异常处置并标记，
  **不触发训练**；
- 输入通道（``input``）：冻结参照分箱下的 JS（默认）/ PSI（对照），与性能通道分开记录；
- 性能通道（``performance``）：仅在封存核验通过、标签获准释放后计算；缺标签时
  记不可判（``None`` + ``LABEL_UNAVAILABLE``），**不得按 0/1 补齐**。

指标命名（Lead 冻结，避免把占比当精确率）
------------------------------------------
- ``support_share_c4`` = 乙醛(class4) 真值支持占比 = support_c4 / n
- ``precision_c4``       = CM[4][4] / Σ_i CM[i][4]
- ``false_alarm_rate_c4`` = (true≠4 且 pred=4) / (n - support_c4)

验收锚点（A_SIMULATED，r2 已封存预测 + 原始标签复算，必须逐位一致）：
batch5: n=197, support_share_c4=46/197=0.233502538071066, precision_c4=42/44=0.9545454545454546,
false_alarm_rate_c4=2/151=0.013245033112582781;
batch6: n=2300, support_share_c4=29/2300=0.012608695652173912, precision_c4=24/429=0.055944055944055944,
false_alarm_rate_c4=405/2271=0.1783355350074857（405 = 399 条真值 class6 + 6 条真值 class5）。

证据类别：A_SIMULATED（真实 r2 封存证据 + 原始标签只读复算）。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from zhixun_engine.learning.drift import (
    ORIGINAL_INPUT_STATUS_MAP,
    analyze_input_drift,
    build_drift_evidence,
    class_conditional_profile_drift,
    closest_reference_class_profile,
    evidence_id_for,
    js_divergence,
    make_registry_entry,
    probability_distribution_by_true_class,
    psi_divergence,
)
from zhixun_engine.learning.reference import (
    FrozenReference,
    ReferenceError,
    assign_bins,
    bin_counts,
    canonical_json,
    feature_names,
    sha256_file,
    sha256_json,
    sha256_text,
    smoothed_probabilities,
    to_jsonable,
)
from zhixun_engine.tasks.gas.metrics import compute_classification_metrics

SCHEMA = "zxe-gas-diagnosis/1.0"
RUN_SCHEMA = "zxe-gas-diagnosis-run/1.0"
FEATURE_COUNT = 128
LABELS: Tuple[int, ...] = (1, 2, 3, 4, 5, 6)
CLASS_NAMES: Dict[int, str] = {1: "Ethanol", 2: "Ethylene", 3: "Ammonia",
                               4: "Acetaldehyde", 5: "Acetone", 6: "Toluene"}
METRIC_POLICY_ID = "gas-fixed6-r2"
EVIDENCE_CLASS = "A_SIMULATED"
CLASS4_INDEX = 3  # classes 顺序 [1,2,3,4,5,6] 中 Acetaldehyde 的列下标

FLAG_LABEL_UNAVAILABLE = "LABEL_UNAVAILABLE"
FLAG_INSUFFICIENT_SUPPORT = "INSUFFICIENT_SUPPORT"
FLAG_INCOMPLETE_CLASS_SUPPORT = "INCOMPLETE_CLASS_SUPPORT"
FLAG_QUALITY_WARN = "QUALITY_WARN"
FLAG_QUALITY_FAILED = "DATA_QUALITY_FAILED"
FLAG_SCORE_ONLY = "SCORE_ONLY"
FLAG_PSI_ONLY = "DRIFT_BY_PSI_CROSSCHECK_ONLY"
FLAG_REFERENCE_UNAVAILABLE = "REFERENCE_UNAVAILABLE"

# 质量通道预注册规则（随 ref_id 冻结；只标记，不触发训练）
GAS_QUALITY_RULES: Dict[str, Any] = {
    "feature_count": FEATURE_COUNT,
    "min_rows": 100,
    "missing_rate_warn": 0.0,
    "missing_rate_fail": 0.001,
    "duplicate_row_rate_warn": 0.0,
    "duplicate_row_rate_fail": 0.01,
    "constant_column_warn": 1,
    "outlier_method": "within_batch_far_out_fence",
    "outlier_fence_multiplier": 12.0,
    "outlier_row_rate_warn": 0.02,
    "outlier_row_rate_fail": 0.10,
    "clipped_rate_role": "reported_only_drift_signal_not_quality_failure",
    "note": ("质量通道为预注册硬检查；FAIL/WARN 只进入异常处置与标记，不触发训练（手册 7.1）。"
             "气体特征是多类别混合分布，类间差异远大于 IQR，故极值检查用"
             "批内 Q1-12*IQR / Q3+12*IQR 的远外栅栏（far-out），避免把类别构成当成质量问题；"
             "参照范围外比例(clipped_rate)是漂移信号，只记录不判质量失败。"),
}

# 性能通道预注册规则（本轮任务书 T13 监测阈值的预注册副本；诊断仅给建议，不改门控）
GAS_PERFORMANCE_RULES: Dict[str, Any] = {
    "metric_name": "eval/current/macro_f1",
    "metric_policy_id": METRIC_POLICY_ID,
    "min_samples": 100,
    "min_class4_support": 20,
    "min_non4_support": 100,
    "degraded_if": {
        "precision_c4_below": 0.25,
        "false_alarm_rate_c4_above": 0.10,
        "class1_recall_below": 0.90,
        "macro_f1_below": 0.60,
    },
    "hint_rule_id": "gas-diagnosis-monitor-hint-r1",
    "hint_if": {
        "precision_c4_below": 0.25,
        "false_alarm_rate_c4_above": 0.10,
        "delta_class1_recall_vs_e0_below": -0.10,
        "delta_macro_f1_vs_e0_below": -0.02,
    },
    "provenance": ("本轮任务书 T13 监测告警阈值的预注册副本（class4 精确率<0.25 或误报率>0.10 "
                   "或 class1 召回下降>0.10 或 Macro-F1<E0-0.02）；诊断只给 trigger_hint，"
                   "门控仍由既有 PASS/REJECT 实现判定。"),
    "status_basis": "绝对水平判定；E0 同批封存对照单列为 perf/e0_comparison 事实，不参与 status 判定。",
}

GAS_KS_NOTE = ("KS 只在可比工况内解释；本任务原始 .dat 无工况/温湿度列，无法构造可比工况，"
               "本轮不做 KS，仅在 docs 记录该限制。")
GAS_MISSING_RULE = ("非有限值记为该特征缺失：含缺失的行不进入分箱统计（不插补、不伪造）；"
                    "缺失率同时进入质量通道。参照集要求全有限，构建时强校验。")
GAS_PHYSICAL_NOTE = "原始数据无温湿度/浓度/设备维护元数据，物理解释只能标 UNVERIFIED_NO_DATA。"


class GasDiagnosticError(RuntimeError):
    """气体诊断输入/契约不合法时抛出（禁止静默降级）。"""


# ---------------------------------------------------------------------------
# 文件访问审计（startup / load / recovery 三阶段；本任务只有 diagnostics 读取）
# ---------------------------------------------------------------------------


@dataclass
class FileAccessAudit:
    run_id: str
    entries: List[Dict[str, Any]] = field(default_factory=list)
    READ_PHASES: Tuple[str, ...] = ("reference_build", "load_label_free", "label_release_read")

    def record(self, *, phase: str, unit_id: str, path: Any, actor: str,
               parsed_labels: bool, rows: int, sha256: Optional[str] = None) -> None:
        self.entries.append({
            "phase": str(phase),
            "unit_id": str(unit_id),
            "path": str(path),
            "actor": str(actor),
            "parsed_labels": bool(parsed_labels),
            "rows": int(rows),
            "sha256": sha256,
            "reads_file": str(phase) in self.READ_PHASES,
        })

    def read_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.entries:
            if entry["reads_file"]:
                counts[entry["unit_id"]] = counts.get(entry["unit_id"], 0) + 1
        return dict(sorted(counts.items()))

    def decision_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.entries:
            if not entry["reads_file"]:
                counts[entry["unit_id"]] = counts.get(entry["unit_id"], 0) + 1
        return dict(sorted(counts.items()))

    def open_counts(self) -> Dict[str, int]:
        """兼容旧名：返回真实读取文件的次数（不含封存核验等决策记录）。"""
        return self.read_counts()

    def label_open_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for entry in self.entries:
            if entry["parsed_labels"]:
                counts[entry["unit_id"]] = counts.get(entry["unit_id"], 0) + 1
        return dict(sorted(counts.items()))

    def summary(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "policy": ("仅初始化拟合参照（batch1/2）与两批验收数据（batch5/6）被读取；"
                       "标签解析只发生在封存核验通过之后；batch9/batch10 锁定终测不得打开。"),
            "read_counts_by_unit": self.read_counts(),
            "decision_counts_by_unit": self.decision_counts(),
            "open_counts_by_unit": self.read_counts(),
            "label_parse_counts_by_unit": self.label_open_counts(),
            "n_entries_total": len(self.entries),
            "entries": list(self.entries),
        }


# ---------------------------------------------------------------------------
# 气体 .dat 两阶段读取
# ---------------------------------------------------------------------------


def _unit_batch_number(unit_id: str) -> int:
    if not str(unit_id).startswith("gas.batch"):
        raise GasDiagnosticError("非法气体 unit_id: {!r}".format(unit_id))
    try:
        return int(str(unit_id)[len("gas.batch"):])
    except ValueError as exc:
        raise GasDiagnosticError("非法气体 unit_id: {!r}".format(unit_id)) from exc


def gas_unit_path(data_root: Path, source_subdir: str, unit_id: str) -> Path:
    return Path(data_root) / source_subdir / "batch{}.dat".format(_unit_batch_number(unit_id))


@dataclass
class GasFeatureView:
    unit_id: str
    path: Path
    file_sha256: str
    sample_ids: List[str]
    features: np.ndarray
    schema_violations: List[str] = field(default_factory=list)

    @property
    def n_rows(self) -> int:
        return int(self.features.shape[0])

    def feature_hash(self) -> str:
        """与 harness.authority.feature_hash_of 完全相同的规范化 hash。"""
        payload = {"sample_ids": list(self.sample_ids),
                   "features": [[float(value) for value in row] for row in self.features]}
        return sha256_text(canonical_json(payload))


def read_gas_features(
    *,
    data_root: Path,
    source_subdir: str,
    unit_id: str,
    audit: Optional[FileAccessAudit] = None,
    phase: str = "load_label_free",
    actor: str = "gas-diagnostics",
) -> GasFeatureView:
    """只解析 token[1..128]（特征），**完全不解释 token[0]（标签）**。

    用于无标签阶段的漂移/质量诊断与封存特征一致性核验；任何标签读取必须走
    :class:`LabelReleaseGate`。
    """
    path = gas_unit_path(data_root, source_subdir, unit_id)
    if not path.is_file():
        raise GasDiagnosticError("缺少气体数据文件: {}".format(path))
    features: List[List[float]] = []
    sample_ids: List[str] = []
    violations: List[str] = []
    with path.open("r", encoding="ascii") as handle:
        for line_no, line in enumerate(handle, start=1):
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) != FEATURE_COUNT + 1:
                violations.append("line{}: token数={} 期望{}".format(
                    line_no, len(tokens), FEATURE_COUNT + 1))
                continue
            row: List[float] = []
            for offset, token in enumerate(tokens[1:]):
                if ":" not in token:
                    violations.append("line{}: 特征token缺少冒号".format(line_no))
                    break
                index_text, value_text = token.split(":", 1)
                if int(index_text) != offset + 1:
                    violations.append("line{}: 特征索引乱序 {}!={}".format(
                        line_no, index_text, offset + 1))
                    break
                value = float(value_text)
                row.append(value)
            else:
                features.append(row)
                sample_ids.append("{}#row{:05d}".format(unit_id, len(sample_ids)))
    matrix = np.asarray(features, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] != FEATURE_COUNT:
        raise GasDiagnosticError("{} 特征矩阵形状非法: {}".format(unit_id, matrix.shape))
    view = GasFeatureView(unit_id=unit_id, path=path, file_sha256=sha256_file(path),
                          sample_ids=sample_ids, features=matrix,
                          schema_violations=violations)
    if audit is not None:
        audit.record(phase=phase, unit_id=unit_id, path=path, actor=actor,
                     parsed_labels=False, rows=view.n_rows, sha256=view.file_sha256)
    return view


class LabelReleaseGate:
    """封存核验通过后才允许解析该批标签（先封存后标签）。"""

    def __init__(self, audit: FileAccessAudit) -> None:
        self.audit = audit
        self._permits: Dict[str, Dict[str, Any]] = {}

    def unlock(self, *, view: GasFeatureView, seal: Mapping[str, Any],
               audit_phase: str = "label_release", actor: str = "gas-diagnostics") -> Dict[str, Any]:
        problems: List[str] = []
        if str(seal.get("unit_id")) != view.unit_id:
            problems.append("封存 unit_id={!r} 与读取 {!r} 不一致".format(seal.get("unit_id"), view.unit_id))
        sample_ids = list(seal.get("sample_ids") or [])
        if len(sample_ids) != view.n_rows:
            problems.append("封存样本数 {} != 文件行数 {}".format(len(sample_ids), view.n_rows))
        elif list(sample_ids) != list(view.sample_ids):
            problems.append("封存 sample_ids 与文件行身份不一致")
        feature_hash = view.feature_hash()
        if str(seal.get("feature_hash")) != feature_hash:
            problems.append("封存 feature_hash 与当前特征复算不一致（特征被改动或错批）")
        expected_sample_set = sha256_text(canonical_json(
            {"sample_ids": list(view.sample_ids), "feature_hash": feature_hash}))
        if str(seal.get("sample_set_hash")) != expected_sample_set:
            problems.append("封存 sample_set_hash 与复算不一致")
        if seal.get("label_available") is not False:
            problems.append("封存记录未声明 label_available=false，疑似标签先于封存")
        if seal.get("labels_present") is not False:
            problems.append("封存记录未声明 labels_present=false，疑似封存内含标签")
        if problems:
            raise GasDiagnosticError("封存核验失败，拒绝释放标签: {}".format("; ".join(problems)))
        permit = {
            "unit_id": view.unit_id,
            "event_id": seal.get("event_id"),
            "seal_id": seal.get("seal_id"),
            "model_sha256": seal.get("model_sha256"),
            "feature_hash": feature_hash,
            "sample_set_hash": expected_sample_set,
            "verified": True,
        }
        self._permits[view.unit_id] = permit
        self.audit.record(phase="seal_verify_no_read", unit_id=view.unit_id, path=view.path,
                          actor=actor, parsed_labels=False, rows=view.n_rows,
                          sha256=view.file_sha256)
        return permit

    def require_permit(self, unit_id: str) -> Dict[str, Any]:
        permit = self._permits.get(str(unit_id))
        if permit is None:
            raise GasDiagnosticError("标签未授权释放：{} 未通过封存核验".format(unit_id))
        return permit

    def read_labels(self, *, data_root: Path, source_subdir: str, view: GasFeatureView) -> np.ndarray:
        """仅在 permit 存在后解析 token[0]；行数/身份必须与特征视图一致。"""
        permit = self.require_permit(view.unit_id)
        path = view.path
        labels: List[int] = []
        with path.open("r", encoding="ascii") as handle:
            for line_no, line in enumerate(handle, start=1):
                tokens = line.split()
                if not tokens:
                    continue
                token = tokens[0]
                try:
                    label = int(token)
                except ValueError as exc:
                    raise GasDiagnosticError("line{} 标签非法: {!r}".format(line_no, token)) from exc
                if label not in LABELS:
                    raise GasDiagnosticError("line{} 标签越界: {}".format(line_no, label))
                labels.append(label)
        if len(labels) != view.n_rows:
            raise GasDiagnosticError("标签行数 {} != 特征行数 {}".format(len(labels), view.n_rows))
        self.audit.record(phase="label_release_read", unit_id=view.unit_id, path=path,
                          actor="gas-diagnostics", parsed_labels=True, rows=len(labels),
                          sha256=view.file_sha256)
        return np.asarray(labels, dtype=np.int64)


# ---------------------------------------------------------------------------
# 封存预测加载
# ---------------------------------------------------------------------------


def load_seal(path: Any) -> Dict[str, Any]:
    seal_path = Path(path)
    if not seal_path.is_file():
        raise GasDiagnosticError("缺少封存文件: {}".format(seal_path))
    return json.loads(seal_path.read_text(encoding="utf-8"))


def seal_predictions(seal: Mapping[str, Any]) -> Tuple[np.ndarray, Optional[np.ndarray], List[str]]:
    predicted = np.asarray([int(value) for value in (seal.get("predicted_labels") or [])],
                           dtype=np.int64)
    probabilities = seal.get("probabilities")
    prob_array = None if probabilities is None else np.asarray(probabilities, dtype=np.float64)
    classes = [str(name) for name in (seal.get("classes") or [])]
    if predicted.size == 0:
        raise GasDiagnosticError("封存预测为空: {}".format(seal.get("seal_id")))
    return predicted, prob_array, classes


# ---------------------------------------------------------------------------
# 初始化拟合参照（init_fit = batch1+batch2 去 old_domain 留出）
# ---------------------------------------------------------------------------


def load_gas_reference_inputs(
    *,
    data_root: Path,
    split_config_path: Path,
    audit: Optional[FileAccessAudit] = None,
    units: Sequence[str] = ("gas.batch1", "gas.batch2"),
) -> Dict[str, Any]:
    """按 configs/data_splits/gas.json 的 holdout_rules 复算 init_fit（1349 行）。

    只读；不修改任何切分或数据。校验行数与逐类支持，防止参照被悄悄换掉。
    """
    from zhixun_engine.tasks.gas import dataset as gas_dataset

    config_path = Path(split_config_path)
    if not config_path.is_file():
        raise GasDiagnosticError("缺少切分配置: {}".format(config_path))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("task") != "gas":
        raise GasDiagnosticError("切分配置 task 不是 gas")
    data_source = config.get("data_source") or {}
    source_subdir = str(data_source.get("source_subdir") or "")
    if not source_subdir:
        raise GasDiagnosticError("切分配置缺少 data_source.source_subdir")
    holdout_rules = config.get("holdout_rules") or []
    if len(holdout_rules) != 1:
        raise GasDiagnosticError("gas 期望恰好 1 条 holdout_rules，实际 {}".format(len(holdout_rules)))
    rule = holdout_rules[0]

    rows_by_unit = {}
    for unit_id in units:
        rows_by_unit[unit_id] = gas_dataset.load_unit(Path(data_root), source_subdir, unit_id)
        if audit is not None:
            audit.record(phase="reference_build", unit_id=unit_id,
                         path=rows_by_unit[unit_id].path, actor="gas-diagnostics-reference",
                         parsed_labels=True, rows=rows_by_unit[unit_id].n_rows,
                         sha256=rows_by_unit[unit_id].file_sha256)
    holdout = gas_dataset.compute_holdout([rows_by_unit[unit] for unit in units], rule)
    holdout_pairs = {(unit, index) for unit, indices in holdout.items() for index in indices}

    matrix_rows: List[Tuple[float, ...]] = []
    labels: List[int] = []
    for unit_id in units:
        rows = rows_by_unit[unit_id]
        for row_index in range(rows.n_rows):
            if (unit_id, row_index) in holdout_pairs:
                continue
            matrix_rows.append(rows.features[row_index])
            labels.append(int(rows.labels[row_index]))
    matrix = np.asarray(matrix_rows, dtype=np.float64)

    roles = config.get("roles") or {}
    expected_init_fit = int((roles.get("init_fit") or {}).get("expected_rows") or 0)
    expected_old_domain = int((roles.get("old_domain_audit") or {}).get("expected_rows") or 0)
    if expected_init_fit and matrix.shape[0] != expected_init_fit:
        raise GasDiagnosticError("init_fit 行数 {} != expected_rows {}".format(
            matrix.shape[0], expected_init_fit))
    if expected_old_domain and len(holdout_pairs) != expected_old_domain:
        raise GasDiagnosticError("old_domain 留出行数 {} != expected_rows {}".format(
            len(holdout_pairs), expected_old_domain))
    label_array = np.asarray(labels, dtype=np.int64)
    class_counts = {str(label): int((label_array == label).sum()) for label in LABELS}
    if int(class_counts.get("6", 0)) <= 0:
        raise GasDiagnosticError("init_fit 缺少类别 6，参照类条件剖面不可用")
    return {
        "matrix": matrix,
        "labels": label_array,
        "units": list(units),
        "source_subdir": source_subdir,
        "split_config_sha256": sha256_file(config_path),
        "projection_sha256": sha256_file(config_path),
        "row_selection": {
            "mode": "init_fit_excluding_old_domain_holdout",
            "split_config": str(config_path),
            "split_config_sha256": sha256_file(config_path),
            "holdout_rule_id": rule.get("id"),
            "holdout_salt": rule.get("salt"),
            "holdout_fraction": rule.get("fraction"),
            "holdout_rows": len(holdout_pairs),
            "holdout_by_unit": {unit: len(indices) for unit, indices in holdout.items()},
            "init_fit_rows": int(matrix.shape[0]),
        },
        "class_counts": class_counts,
        "file_sha256": {unit: rows_by_unit[unit].file_sha256 for unit in units},
    }


def build_gas_reference(
    *,
    data_root: Path,
    split_config_path: Path,
    audit: Optional[FileAccessAudit],
    ref_id: str,
    frozen_at: str,
    superseded_ref_id: Optional[str] = None,
    calibration_replicas: int = 2000,
    calibration_n_grid: Sequence[int] = (100, 197, 500, 1000, 2300),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """构建气体冻结参照 payload（含 ref_hash / sha256 / 零假设校准阈值）。"""
    from zhixun_engine.learning.reference import (
        DEFAULT_ALPHA_FAMILY,
        DEFAULT_ALPHA_FEATURE,
        DEFAULT_CALIBRATION_SEED,
        DEFAULT_QUANTILES,
        DEFAULT_SMOOTHING,
        build_reference,
    )

    inputs = load_gas_reference_inputs(data_root=data_root, split_config_path=split_config_path,
                                       audit=audit)
    payload = build_reference(
        task="gas",
        ref_id=ref_id,
        reference_matrix=inputs["matrix"],
        reference_labels=inputs["labels"],
        reference_units=list(inputs["units"]),
        reference_roles=["init_fit"],
        reference_row_selection=inputs["row_selection"],
        frozen_at=frozen_at,
        class_ids=LABELS,
        n_bins=10,
        quantiles=DEFAULT_QUANTILES,
        smoothing=DEFAULT_SMOOTHING,
        method="JS",
        cross_check="PSI",
        ks_note=GAS_KS_NOTE,
        missing_rule=GAS_MISSING_RULE,
        min_samples=100,
        alpha_feature=DEFAULT_ALPHA_FEATURE,
        alpha_family=DEFAULT_ALPHA_FAMILY,
        calibration_n_grid=calibration_n_grid,
        calibration_replicas=calibration_replicas,
        calibration_seed=DEFAULT_CALIBRATION_SEED,
        quality_rules=GAS_QUALITY_RULES,
        performance_rules=GAS_PERFORMANCE_RULES,
        notes=[
            "参照=训练侧 init_fit（batch1+batch2 去 old_domain 340 行留出），1349 行，六类均非空（class6=63）。",
            "old_domain_audit 行按协议 F02 不得进入诊断参照，已排除。",
            "阈值由参照分箱概率上的多项分布零假设校准得到，不使用 0.1/0.2 通用经验阈值。",
            "参照变更必须新建 ref_id 并写 superseded_ref_id；告警后静默重置参照视为违规。",
            GAS_PHYSICAL_NOTE,
        ],
        superseded_ref_id=superseded_ref_id,
    )
    payload["reference_class_counts"] = dict(sorted(inputs["class_counts"].items()))
    payload["ref_hash"] = sha256_json({key: payload[key] for key in payload if key in (
        "schema", "ref_id", "task", "reference_units", "reference_roles", "reference_row_selection",
        "n_bins", "quantile_rule", "quantiles", "smoothing", "log_base", "method", "cross_check",
        "missing_rule", "min_samples", "alpha_feature", "alpha_family", "calibration_seed",
        "calibration_replicas", "calibration_n_grid", "bins", "reference_bin_counts",
        "reference_feature_stats", "reference_class_bin_counts", "reference_class_counts",
        "quality_rules", "performance_rules")})
    payload["sha256"] = sha256_json({key: value for key, value in payload.items() if key != "sha256"})
    return payload, inputs


# ---------------------------------------------------------------------------
# 质量通道
# ---------------------------------------------------------------------------


def _check(check_id: str, name: str, status: str, value: Any,
           threshold: Any = None, detail: str = "") -> Dict[str, Any]:
    return {"id": check_id, "name": name, "status": status, "value": to_jsonable(value),
            "threshold": to_jsonable(threshold), "detail": detail}


def _robust_z(matrix: np.ndarray) -> np.ndarray:
    median = np.median(matrix, axis=0)
    mad = np.median(np.abs(matrix - median[None, :]), axis=0)
    scale = 1.4826 * mad
    scale = np.where(scale > 0, scale, np.nan)
    with np.errstate(invalid="ignore"):
        return np.abs(matrix - median[None, :]) / scale[None, :]


def assess_data_quality(
    *,
    features: np.ndarray,
    sample_ids: Sequence[str],
    reference: FrozenReference,
    schema_violations: Sequence[str] = (),
) -> Dict[str, Any]:
    """质量通道：字段/单位/缺失/异常/重复/键检查。只标记，不触发训练。"""
    rules = dict(GAS_QUALITY_RULES)
    rules.update(reference.quality_rules or {})
    data = np.asarray(features, dtype=np.float64)
    n_rows, n_features = data.shape
    checks: List[Dict[str, Any]] = []

    schema_status = "PASS" if not schema_violations else "FAIL"
    checks.append(_check("q01_schema", "行/特征数/索引语法", schema_status,
                         {"violations": list(schema_violations)[:20],
                          "violation_count": len(schema_violations)},
                         {"tokens_per_row": FEATURE_COUNT + 1},
                         "每行 129 token：token[0]=标签、token[1..128]=i:value；特征索引必须 1..128 顺序。"))

    expected_features = int(rules.get("feature_count") or reference.feature_count)
    feature_status = "PASS" if n_features == expected_features else "FAIL"
    checks.append(_check("q02_feature_count", "特征维数与顺序", feature_status,
                         {"n_features": int(n_features)}, expected_features,
                         "特征固定 128 维、顺序 f001..f128。"))

    finite = np.isfinite(data)
    missing_rate = float(1.0 - finite.mean()) if data.size else 1.0
    if missing_rate > float(rules.get("missing_rate_fail", 0.001)):
        missing_status = "FAIL"
    elif missing_rate > float(rules.get("missing_rate_warn", 0.0)):
        missing_status = "WARN"
    else:
        missing_status = "PASS"
    checks.append(_check("q03_missing", "缺失/非有限值", missing_status, missing_rate,
                         {"warn_above": rules.get("missing_rate_warn"),
                          "fail_above": rules.get("missing_rate_fail")},
                         "非有限值记为缺失，不插补；缺失行不进漂移分箱统计。"))

    finite_rows = finite.all(axis=1)
    if finite_rows.any():
        finite_data = data[finite_rows]
        byte_matrix = np.ascontiguousarray(finite_data).tobytes()
        row_bytes = [byte_matrix[index * finite_data.shape[1] * 8:
                                 (index + 1) * finite_data.shape[1] * 8]
                     for index in range(finite_data.shape[0])]
        hashes = [hashlib.sha256(chunk).hexdigest() for chunk in row_bytes]
        duplicate_rows = int(len(hashes) - len(set(hashes)))
    else:
        duplicate_rows = 0
    duplicate_rate = duplicate_rows / float(n_rows) if n_rows else 0.0
    if duplicate_rate > float(rules.get("duplicate_row_rate_fail", 0.01)):
        duplicate_status = "FAIL"
    elif duplicate_rate > float(rules.get("duplicate_row_rate_warn", 0.0)):
        duplicate_status = "WARN"
    else:
        duplicate_status = "PASS"
    checks.append(_check("q04_duplicate_rows", "重复特征向量", duplicate_status,
                         {"duplicate_rows": duplicate_rows, "duplicate_rate": duplicate_rate},
                         {"warn_above": rules.get("duplicate_row_rate_warn"),
                          "fail_above": rules.get("duplicate_row_rate_fail")},
                         "完全相同 128 维特征向量视为重复行（只报告，不改数据）。"))

    unique_ids = len(set(str(value) for value in sample_ids))
    key_violations: List[str] = []
    if unique_ids != n_rows:
        key_violations.append("duplicate_sample_ids: {}+".format(n_rows - unique_ids))
    checks.append(_check("q05_row_identity", "行身份键", "PASS" if not key_violations else "FAIL",
                         {"n_rows": int(n_rows), "unique_sample_ids": int(unique_ids),
                          "key_violations": key_violations},
                         "sample_id = <unit>#rowNNNNN，必须唯一。",
                         "原始 .dat 无行级时间/设备键；行身份由文件批次 + 行号确定。"))

    if finite_rows.any():
        within_std = np.nanstd(finite_data, axis=0)
        constant_columns = int((within_std == 0).sum())
    else:
        constant_columns = 0
    constant_status = "WARN" if constant_columns > int(rules.get("constant_column_warn", 1)) else "PASS"
    checks.append(_check("q06_constant_columns", "常数列", constant_status,
                         {"constant_columns": constant_columns},
                         {"warn_above": rules.get("constant_column_warn")},
                         "批内标准差为 0 的特征列数。"))

    outlier_multiplier = float(rules.get("outlier_fence_multiplier", 12.0))
    if finite_rows.any():
        q1 = np.percentile(finite_data, 25, axis=0)
        q3 = np.percentile(finite_data, 75, axis=0)
        iqr = q3 - q1
        with np.errstate(invalid="ignore", divide="ignore"):
            extremeness = np.abs(finite_data - np.median(finite_data, axis=0)) / np.where(
                iqr > 0, iqr, np.nan)
        outlier_mask = np.nan_to_num(extremeness, nan=0.0) > outlier_multiplier
        outlier_count = int(outlier_mask.sum())
        outlier_row_mask = outlier_mask.any(axis=1)
        outlier_row_count = int(outlier_row_mask.sum())
        by_feature = outlier_mask.sum(axis=0)
        top_outlier_features = [
            {"feature_index": int(index + 1),
             "name": str((reference.payload.get("feature_names") or
                          feature_names(n_features))[index]),
             "count": int(by_feature[index])}
            for index in sorted(range(n_features), key=lambda i: (-int(by_feature[i]), i))[:10]
            if by_feature[index] > 0
        ]
    else:
        outlier_count = 0
        outlier_row_count = 0
        top_outlier_features = []
    outlier_row_rate = outlier_row_count / float(n_rows) if n_rows else 0.0
    min_rows_for_outliers = int(rules.get("min_rows", 100))
    if n_rows < min_rows_for_outliers:
        outlier_status = "INFO"
        outlier_note = ("样本量 {} < {}：批内 IQR 栅栏统计不可判，"
                        "只记录计数不判质量失败".format(n_rows, min_rows_for_outliers))
    elif outlier_row_rate > float(rules.get("outlier_row_rate_fail", 0.10)):
        outlier_status = "FAIL"
        outlier_note = "远外点行比例超过 FAIL 阈值，进入异常处置（不自动触发训练）"
    elif outlier_row_rate > float(rules.get("outlier_row_rate_warn", 0.02)):
        outlier_status = "WARN"
        outlier_note = "远外点行比例超过 WARN 阈值，只标记"
    else:
        outlier_status = "PASS"
        outlier_note = "批内 Q1-12*IQR / Q3+12*IQR 远外栅栏：只发现坏读数，不把类别构成或漂移当质量故障。"
    checks.append(_check("q07_outliers", "批内远外点(far-out fence)", outlier_status,
                         {"method": rules.get("outlier_method"),
                          "fence_multiplier_iqr": outlier_multiplier,
                          "outlier_values": outlier_count,
                          "outlier_rows": outlier_row_count,
                          "outlier_row_rate": outlier_row_rate,
                          "top_features": top_outlier_features},
                         {"warn_above": rules.get("outlier_row_rate_warn"),
                          "fail_above": rules.get("outlier_row_rate_fail")},
                         outlier_note))

    stats = reference.feature_stats()
    if finite_rows.any():
        clipped = ((finite_data < stats["min"][None, :]) |
                   (finite_data > stats["max"][None, :]))
        clipped_rate = float(clipped.mean())
    else:
        clipped_rate = 0.0
    checks.append(_check("q08_clipped_rate", "参照范围外比例", "INFO", clipped_rate,
                         None,
                         "参照 min/max 之外的比例属于漂移信号，只记录，不判质量失败。"))

    min_rows = int(rules.get("min_rows", 100))
    rows_status = "PASS" if n_rows >= min_rows else "WARN"
    checks.append(_check("q09_min_rows", "样本量下限", rows_status, int(n_rows), min_rows,
                         "样本量不足会让漂移/性能统计不可判（由各通道单独记 INSUFFICIENT）。"))

    units_ok = str(n_rows) == str(len(sample_ids))
    checks.append(_check("q10_units", "单位/批次身份", "PASS" if units_ok else "FAIL",
                         {"units_ok": bool(units_ok), "unit_level": "batch"},
                         None,
                         "原始格式无单位列：单位由批次文件身份确定，行级无独立单位键；"
                         "不推断设备/温湿度元数据。"))

    reference_ok = reference.feature_count == n_features and bool(reference.ref_hash)
    checks.append(_check("q11_reference", "冻结参照可用", "PASS" if reference_ok else "FAIL",
                         {"ref_id": reference.ref_id, "ref_hash": reference.ref_hash,
                          "reference_n": reference.reference_n}, None,
                         "参照必须在运行前冻结且 ref_hash 校验通过。"))

    failed = [item for item in checks if item["status"] == "FAIL"]
    warned = [item for item in checks if item["status"] == "WARN"]
    status = "FAIL" if failed else ("WARN" if warned else "PASS")
    notes = ["质量通道失败/告警只进入异常处置与标记，不触发训练（手册 7.1）。"]
    if status == "FAIL":
        notes.append("质量 FAIL 项: {}".format([item["id"] for item in failed]))
    if status == "WARN":
        notes.append("质量 WARN 项: {}".format([item["id"] for item in warned]))
    return {
        "status": status,
        "checks": checks,
        "missing_rate": missing_rate,
        "duplicate_rows": duplicate_rows,
        "outliers": {
            "method": rules.get("outlier_method"),
            "fence_multiplier_iqr": outlier_multiplier,
            "values": outlier_count,
            "rows": outlier_row_count,
            "row_rate": outlier_row_rate,
            "by_feature_top": top_outlier_features,
        },
        "schema_ok": schema_status == "PASS",
        "units_ok": bool(units_ok),
        "clipped_rate": clipped_rate,
        "duplicate_rate": duplicate_rate,
        "key_violations": key_violations,
        "n_rows": int(n_rows),
        "n_groups": 1,
        "n_features": int(n_features),
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# 性能通道
# ---------------------------------------------------------------------------


def _share(counts: Mapping[int, int], total: int) -> Dict[str, float]:
    if total <= 0:
        return {str(label): 0.0 for label in LABELS}
    return {str(label): float(counts.get(label, 0)) / float(total) for label in LABELS}


def compute_performance(
    *,
    unit_id: str,
    labels: Sequence[int],
    predictions: Sequence[int],
    probabilities: Optional[np.ndarray] = None,
    e0_predictions: Optional[Sequence[int]] = None,
    reference: Optional[FrozenReference] = None,
) -> Dict[str, Any]:
    """性能通道：固定六类指标 + 类别构成 + 错分来源 + class4/class1 指标。"""
    rules = dict(GAS_PERFORMANCE_RULES)
    if reference is not None:
        rules.update(reference.performance_rules or {})
    y_true = [int(value) for value in labels]
    y_pred = [int(value) for value in predictions]
    if len(y_true) != len(y_pred):
        raise GasDiagnosticError("标签/预测长度不一致")
    n = len(y_true)
    metric = compute_classification_metrics(y_true, y_pred, str(unit_id))
    matrix = np.asarray(metric["confusion_matrix"]["matrix"], dtype=np.int64)
    true_counts = {int(label): int(matrix[index, :].sum()) for index, label in enumerate(LABELS)}
    pred_counts = {int(label): int(matrix[:, index].sum()) for index, label in enumerate(LABELS)}
    support_c4 = true_counts[4]
    predicted_c4 = pred_counts[4]
    tp_c4 = int(matrix[3, 3])
    support_c1 = true_counts[1]
    tp_c1 = int(matrix[0, 0])
    non_c4 = n - support_c4
    precision_c4 = float(tp_c4) / float(predicted_c4) if predicted_c4 > 0 else None
    recall_c4 = float(tp_c4) / float(support_c4) if support_c4 > 0 else None
    false_alarm_c4 = float(predicted_c4 - tp_c4) / float(non_c4) if non_c4 > 0 else None
    recall_c1 = float(tp_c1) / float(support_c1) if support_c1 > 0 else None
    support_share_c4 = float(support_c4) / float(n) if n > 0 else None

    misclassification: List[Dict[str, Any]] = []
    for true_index, true_label in enumerate(LABELS):
        for pred_index, pred_label in enumerate(LABELS):
            if true_label == pred_label:
                continue
            count = int(matrix[true_index, pred_index])
            if count == 0:
                continue
            misclassification.append({
                "true_class": int(true_label),
                "pred_class": int(pred_label),
                "count": count,
                "rate": float(count) / float(true_counts[true_label]) if true_counts[true_label] else None,
            })
    misclassification.sort(key=lambda item: (-item["count"], item["true_class"], item["pred_class"]))
    total_errors = int(sum(item["count"] for item in misclassification))

    per_class: Dict[str, Any] = {}
    for index, label in enumerate(LABELS):
        support = int(true_counts[label])
        predicted = int(pred_counts[label])
        true_positive = int(matrix[index, index])
        per_class[str(label)] = {
            "support": support,
            "predicted_support": predicted,
            "recall": float(true_positive) / float(support) if support > 0 else None,
            "precision": float(true_positive) / float(predicted) if predicted > 0 else None,
            "recall_status": "judgeable" if support > 0 else "unjudgeable",
        }

    e0_comparison: Optional[Dict[str, Any]] = None
    delta = None
    delta_class1 = None
    if e0_predictions is not None:
        e0_metric = compute_classification_metrics(y_true, [int(v) for v in e0_predictions],
                                                   "{}::e0".format(unit_id))
        e0_matrix = np.asarray(e0_metric["confusion_matrix"]["matrix"], dtype=np.int64)
        e0_pred_c4 = int(e0_matrix[:, 3].sum())
        e0_tp_c4 = int(e0_matrix[3, 3])
        e0_true_c1 = int(e0_matrix[0, :].sum())
        e0_recall_c1 = float(e0_matrix[0, 0]) / float(e0_true_c1) if e0_true_c1 > 0 else None
        e0_precision_c4 = float(e0_tp_c4) / float(e0_pred_c4) if e0_pred_c4 > 0 else None
        e0_false_alarm_c4 = float(e0_pred_c4 - e0_tp_c4) / float(non_c4) if non_c4 > 0 else None
        e0_comparison = {
            "basis": "E0 静态臂同批封存预测（allowlisted sealed predictions + labels）",
            "macro_f1": float(e0_metric["eval/current/macro_f1"]),
            "accuracy": float(e0_metric["eval/current/accuracy"]),
            "class4_precision": e0_precision_c4,
            "class4_recall": (float(e0_tp_c4) / float(support_c4)) if support_c4 > 0 else None,
            "class4_false_alarm_rate": e0_false_alarm_c4,
            "class1_recall": e0_recall_c1,
            "delta_macro_f1": float(metric["eval/current/macro_f1"]) - float(
                e0_metric["eval/current/macro_f1"]),
            "delta_class1_recall": (None if (e0_recall_c1 is None or recall_c1 is None)
                                    else float(recall_c1) - float(e0_recall_c1)),
        }
        delta = e0_comparison["delta_macro_f1"]
        delta_class1 = e0_comparison["delta_class1_recall"]

    min_samples = int(rules.get("min_samples", 100))
    min_class4_support = int(rules.get("min_class4_support", 20))
    min_non4_support = int(rules.get("min_non4_support", 100))
    insufficient_reasons: List[str] = []
    if n < min_samples:
        insufficient_reasons.append("n={} < min_samples {}".format(n, min_samples))
    if support_c4 < min_class4_support:
        insufficient_reasons.append("class4 support={} < {}".format(support_c4, min_class4_support))
    if non_c4 < min_non4_support:
        insufficient_reasons.append("non-class4 support={} < {}".format(non_c4, min_non4_support))

    degraded_if = dict(rules.get("degraded_if") or {})
    degraded_conditions: List[str] = []
    if precision_c4 is not None and "precision_c4_below" in degraded_if:
        if precision_c4 < float(degraded_if["precision_c4_below"]):
            degraded_conditions.append("precision_c4_below")
    if false_alarm_c4 is not None and "false_alarm_rate_c4_above" in degraded_if:
        if false_alarm_c4 > float(degraded_if["false_alarm_rate_c4_above"]):
            degraded_conditions.append("false_alarm_rate_c4_above")
    if recall_c1 is not None and "class1_recall_below" in degraded_if:
        if recall_c1 < float(degraded_if["class1_recall_below"]):
            degraded_conditions.append("class1_recall_below")
    macro_f1 = float(metric["eval/current/macro_f1"])
    if "macro_f1_below" in degraded_if and macro_f1 < float(degraded_if["macro_f1_below"]):
        degraded_conditions.append("macro_f1_below")

    if insufficient_reasons:
        status = "INSUFFICIENT"
    elif degraded_conditions:
        status = "DEGRADED"
    else:
        status = "STABLE"

    support_share_denominator_note = "support_share_c4 = support_c4 / n"
    return {
        "status": status,
        "scored": True,
        "metric_name": "eval/current/macro_f1",
        "metric_policy_id": METRIC_POLICY_ID,
        "value": macro_f1,
        "delta": delta,
        "delta_basis": "E0 同批封存预测（仅当提供 E0 预测）" if e0_predictions is not None else None,
        "metrics": {
            "macro_f1": macro_f1,
            "macro_f1_present_classes": metric["eval/auxiliary/macro_f1_present_classes"],
            "accuracy": metric["eval/current/accuracy"],
            "balanced_accuracy": metric["eval/current/balanced_accuracy"],
            "labels_fixed": list(LABELS),
            "average": "macro",
            "zero_division": 0,
            "n_samples": int(n),
            "incomplete_classes": list(metric["incomplete_classes"]),
            "balanced_accuracy_warnings": list(metric["balanced_accuracy_warnings"]),
            "confusion_matrix": metric["confusion_matrix"],
        },
        "class_mixture": {
            "true_share": _share(true_counts, n),
            "pred_share": _share(pred_counts, n),
        },
        "misclassification": misclassification,
        "class4_precision": precision_c4,
        "class4_recall": recall_c4,
        "class4_false_alarm_rate": false_alarm_c4,
        "class1_recall": recall_c1,
        "macro_f1": macro_f1,
        "support": int(n),
        "support_share_c4": support_share_c4,
        "support_share_c4_definition": support_share_denominator_note,
        "precision_c4": precision_c4,
        "precision_c4_definition": "CM[4][4] / Σ_i CM[i][4]",
        "false_alarm_rate_c4": false_alarm_c4,
        "false_alarm_rate_c4_definition": "(true≠4 且 pred=4) / (n - support_c4)",
        "per_class": per_class,
        "support_total": int(n),
        "support_c4": int(support_c4),
        "predicted_c4": int(predicted_c4),
        "tp_c4": int(tp_c4),
        "support_c1": int(support_c1),
        "tp_c1": int(tp_c1),
        "n_errors": total_errors,
        "incomplete_support_reasons": insufficient_reasons,
        "degraded_conditions_hit": degraded_conditions,
        "e0_comparison": e0_comparison,
        "thresholds": {
            "degraded_if": degraded_if,
            "min_samples": min_samples,
            "min_class4_support": min_class4_support,
            "min_non4_support": min_non4_support,
            "provenance": rules.get("provenance"),
        },
        "note": ("输入通道与性能通道分开记录：本块只反映获准反馈评分结果，"
                 "不因输入漂移自动判定退化，也不因性能退化倒推原因。"),
    }


def empty_performance(reason: str) -> Dict[str, Any]:
    """缺标签/未评分：全部指标显式不可判（None），不得按 0/1 补齐（协议 F09）。"""
    return {
        "status": "INSUFFICIENT",
        "scored": False,
        "metric_name": "eval/current/macro_f1",
        "metric_policy_id": METRIC_POLICY_ID,
        "value": None,
        "delta": None,
        "delta_basis": None,
        "metrics": {},
        "class_mixture": {"true_share": None, "pred_share": None},
        "misclassification": [],
        "class4_precision": None,
        "class4_recall": None,
        "class4_false_alarm_rate": None,
        "class1_recall": None,
        "macro_f1": None,
        "support": None,
        "support_share_c4": None,
        "support_share_c4_definition": "support_c4 / n（标签未释放则不可判）",
        "precision_c4": None,
        "precision_c4_definition": "CM[4][4] / Σ_i CM[i][4]",
        "false_alarm_rate_c4": None,
        "false_alarm_rate_c4_definition": "(true≠4 且 pred=4) / (n - support_c4)",
        "per_class": {},
        "support_total": None,
        "support_c4": None,
        "predicted_c4": None,
        "tp_c4": None,
        "support_c1": None,
        "tp_c1": None,
        "n_errors": None,
        "incomplete_support_reasons": [str(reason)],
        "degraded_conditions_hit": [],
        "e0_comparison": None,
        "thresholds": {},
        "note": "标签未释放或仅有不可用反馈：性能通道记不可判，不伪造 0/1 指标。",
    }


# ---------------------------------------------------------------------------
# 触发提示（只给建议，不改门控）
# ---------------------------------------------------------------------------


def build_trigger_hint(performance: Mapping[str, Any],
                       rules: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    merged = dict(GAS_PERFORMANCE_RULES)
    if rules:
        merged.update(dict(rules))
    hint_rules = dict(merged.get("hint_if") or {})
    conditions: List[str] = []
    code = "NO_HINT"
    note = "trigger_hint 只供监测排查排序，不直接改变门控/训练/晋升；门控仍由既有 PASS/REJECT 实现判定。"
    if not performance.get("scored"):
        return {"rule_id": merged.get("hint_rule_id"), "conditions_hit": [],
                "code": "INSUFFICIENT", "note": "无获准反馈，不产生触发建议。"}
    if performance.get("status") == "INSUFFICIENT":
        return {"rule_id": merged.get("hint_rule_id"), "conditions_hit": [],
                "code": "INSUFFICIENT", "note": "支持数不足，不产生触发建议。"}
    precision_c4 = performance.get("precision_c4")
    false_alarm = performance.get("false_alarm_rate_c4")
    recall_c1 = performance.get("class1_recall")
    macro_f1 = performance.get("macro_f1")
    e0 = performance.get("e0_comparison") or {}
    if precision_c4 is not None and "precision_c4_below" in hint_rules:
        if precision_c4 < float(hint_rules["precision_c4_below"]):
            conditions.append("precision_c4_below")
    if false_alarm is not None and "false_alarm_rate_c4_above" in hint_rules:
        if false_alarm > float(hint_rules["false_alarm_rate_c4_above"]):
            conditions.append("false_alarm_rate_c4_above")
    if recall_c1 is not None and "class1_recall_below" in hint_rules:
        if recall_c1 < float(hint_rules["class1_recall_below"]):
            conditions.append("class1_recall_below")
    delta_class1 = e0.get("delta_class1_recall")
    if delta_class1 is not None and "delta_class1_recall_vs_e0_below" in hint_rules:
        if delta_class1 < float(hint_rules["delta_class1_recall_vs_e0_below"]):
            conditions.append("delta_class1_recall_vs_e0_below")
    delta_macro = e0.get("delta_macro_f1")
    if delta_macro is not None and "delta_macro_f1_vs_e0_below" in hint_rules:
        if delta_macro < float(hint_rules["delta_macro_f1_vs_e0_below"]):
            conditions.append("delta_macro_f1_vs_e0_below")
    if conditions:
        code = "MONITOR_ALERT"
    return {"rule_id": merged.get("hint_rule_id"), "conditions_hit": conditions,
            "code": code, "note": note}


# ---------------------------------------------------------------------------
# 归因事实（batch 内 / 跨批）
# ---------------------------------------------------------------------------


def class4_error_facts(
    *,
    labels: Sequence[int],
    predictions: Sequence[int],
    probabilities: Optional[np.ndarray],
    unit_id: str,
) -> Dict[str, Any]:
    """乙醛(class4) 识别错误的置信度事实（用于区分"错分来源"与"类别占比"）。"""
    y_true = np.asarray([int(value) for value in labels], dtype=np.int64)
    y_pred = np.asarray([int(value) for value in predictions], dtype=np.int64)
    mask_c4 = y_true == 4
    mask_pred_c4 = y_pred == 4
    correct = mask_c4 & mask_pred_c4
    missed = mask_c4 & ~mask_pred_c4
    false_alarm = (~mask_c4) & mask_pred_c4
    facts: Dict[str, Any] = {
        "unit_id": unit_id,
        "support_c4": int(mask_c4.sum()),
        "correct_c4": int(correct.sum()),
        "missed_c4": int(missed.sum()),
        "false_alarm_c4": int(false_alarm.sum()),
        "false_alarm_true_class_counts": {
            str(int(label)): int(((y_true == int(label)) & mask_pred_c4).sum())
            for label in sorted(set(int(value) for value in y_true.tolist()))
            if int(label) != 4 and int(((y_true == int(label)) & mask_pred_c4).sum()) > 0
        },
    }
    if probabilities is not None and probabilities.ndim == 2 and probabilities.shape[1] == len(LABELS):
        column = probabilities[:, CLASS4_INDEX]
        facts["probability_c4"] = {
            "correct_mean": float(column[correct].mean()) if correct.any() else None,
            "missed_mean": float(column[missed].mean()) if missed.any() else None,
            "missed_min": float(column[missed].min()) if missed.any() else None,
            "missed_max": float(column[missed].max()) if missed.any() else None,
            "false_alarm_mean": float(column[false_alarm].mean()) if false_alarm.any() else None,
            "false_alarm_median": (float(np.median(column[false_alarm]))
                                   if false_alarm.any() else None),
        }
    return facts


def batch_attribution_facts(
    *,
    reference: FrozenReference,
    features: np.ndarray,
    labels: Optional[Sequence[int]],
    predictions: Optional[Sequence[int]],
    probabilities: Optional[np.ndarray],
    previous: Optional[Mapping[str, Any]] = None,
    top_k: int = 10,
) -> Dict[str, Any]:
    """批内 + （可选）相邻批比较 + 甲苯/乙醛类条件事实。全部只输出聚合量。"""
    data = np.asarray(features, dtype=np.float64)
    facts: Dict[str, Any] = {"n_rows": int(data.shape[0]), "top_k": int(top_k)}
    if labels is None or predictions is None:
        facts["status"] = "LABEL_UNAVAILABLE"
        return facts

    label_array = np.asarray([int(value) for value in labels], dtype=np.int64)
    pred_array = np.asarray([int(value) for value in predictions], dtype=np.int64)
    facts["class4_errors"] = class4_error_facts(labels=label_array, predictions=pred_array,
                                                probabilities=probabilities,
                                                unit_id="gas.batch")
    if probabilities is not None and probabilities.ndim == 2:
        facts["score_distribution"] = {
            "target_class": 4,
            "target_class_name": CLASS_NAMES[4],
            "by_true_class": probability_distribution_by_true_class(
                probabilities, label_array, target_probability_index=CLASS4_INDEX),
        }
    class_conditional = class_conditional_profile_drift(
        reference, data, label_array, class_ids=LABELS, min_support=10)
    facts["class_conditional_profile_js_vs_reference_same_class"] = class_conditional

    toluene = closest_reference_class_profile(
        reference, data, label_array, source_class_id=6,
        candidate_class_ids=LABELS, min_support=10)
    facts["toluene_profile_vs_reference_classes"] = toluene
    if toluene.get("status") == "COMPUTED":
        profile_toluene = reference.class_profile_probabilities(6)
        profile_acetaldehyde = reference.class_profile_probabilities(4)
        if profile_toluene is not None and profile_acetaldehyde is not None:
            bins = assign_bins(data[label_array == 6], reference.interior_edges())
            probs = smoothed_probabilities(bin_counts(bins, reference.n_bins),
                                           reference.smoothing)
            js_toluene = js_divergence(probs, profile_toluene)
            js_acetaldehyde = js_divergence(probs, profile_acetaldehyde)
            order = sorted(range(reference.feature_count),
                           key=lambda index: (-float(js_toluene[index] - js_acetaldehyde[index]),
                                              index))
            names = (reference.payload.get("feature_names") or
                     feature_names(reference.feature_count))
            facts["toluene_profile_shift_features"] = [
                {"feature_index": int(index + 1),
                 "name": str(names[index]),
                 "js_vs_reference_toluene": float(js_toluene[index]),
                 "js_vs_reference_acetaldehyde": float(js_acetaldehyde[index]),
                 "delta": float(js_toluene[index] - js_acetaldehyde[index])}
                for index in order[:top_k]
            ]
            facts["toluene_to_acetaldehyde_false_alarms"] = int(
                ((label_array == 6) & (pred_array == 4)).sum())
            facts["toluene_correct"] = int(((label_array == 6) & (pred_array == 6)).sum())

    if previous is not None:
        prev_features = np.asarray(previous["features"], dtype=np.float64)
        prev_unit = str(previous["unit_id"])
        prev_bins = assign_bins(prev_features, reference.interior_edges())
        prev_probs = smoothed_probabilities(bin_counts(prev_bins, reference.n_bins),
                                            reference.smoothing)
        cur_bins = assign_bins(data, reference.interior_edges())
        cur_probs = smoothed_probabilities(bin_counts(cur_bins, reference.n_bins),
                                           reference.smoothing)
        js_pair = js_divergence(cur_probs, prev_probs)
        psi_pair = psi_divergence(cur_probs, prev_probs)
        stats = reference.feature_stats()
        prev_mean = prev_features.mean(axis=0)
        cur_mean = data.mean(axis=0)
        names = (reference.payload.get("feature_names") or
                 feature_names(reference.feature_count))
        order = sorted(range(reference.feature_count),
                       key=lambda index: (-float(js_pair[index]), index))
        facts["pairwise_vs_previous"] = {
            "previous_unit": prev_unit,
            "method": "JS (same frozen bins); PSI as cross-check",
            "js_median": float(np.median(js_pair)),
            "js_max": float(np.max(js_pair)),
            "psi_median": float(np.median(psi_pair)),
            "mean_shift_iqr_median": float(np.nanmedian(
                np.where(stats["iqr"] > 0, np.abs(cur_mean - prev_mean) / stats["iqr"], np.nan))),
            "top_features": [
                {"feature_index": int(index + 1),
                 "name": str(names[index]),
                 "js": float(js_pair[index]),
                 "psi": float(psi_pair[index]),
                 "mean_previous": float(prev_mean[index]),
                 "mean_current": float(cur_mean[index]),
                 "direction": ("increase" if cur_mean[index] > prev_mean[index] else "decrease"),
                 "shift_iqr": (None if stats["iqr"][index] <= 0 else float(
                     (cur_mean[index] - prev_mean[index]) / stats["iqr"][index]))}
                for index in order[:top_k]
            ],
        }
    facts["status"] = "COMPUTED"
    return facts


# ---------------------------------------------------------------------------
# 物理解释假设（无对应数据时标 UNVERIFIED_NO_DATA）
# ---------------------------------------------------------------------------


def build_physical_hypotheses(*, attribution: Mapping[str, Any]) -> List[Dict[str, str]]:
    toluene = attribution.get("toluene_profile_vs_reference_classes") or {}
    hypotheses: List[Dict[str, str]] = [
        {"text": "传感器阵列老化/污染或批次间传感器更换导致响应基线整体漂移",
         "status": "UNVERIFIED_NO_DATA"},
        {"text": "环境温湿度或采样条件变化导致特征整体偏移",
         "status": "UNVERIFIED_NO_DATA"},
        {"text": "气体浓度/配比构成随批次变化导致类条件特征分布偏移（构成可测；物理原因无原始配比记录）",
         "status": "UNVERIFIED_NO_DATA"},
    ]
    if toluene.get("status") == "COMPUTED" and str(toluene.get("closest")) == "4":
        hypotheses.append({
            "text": ("甲苯(class6)样本的冻结参照分箱类条件剖面相对参照甲苯剖面偏移更大，"
                     "且更接近参照乙醛(class4)剖面（统计事实，非物理机制）"),
            "status": "SUPPORTED",
        })
    return hypotheses


# ---------------------------------------------------------------------------
# 证据注册表
# ---------------------------------------------------------------------------


def _quality_flags(quality: Mapping[str, Any]) -> List[str]:
    status = str(quality.get("status"))
    if status == "FAIL":
        return [FLAG_QUALITY_FAILED]
    if status == "WARN":
        return [FLAG_QUALITY_WARN]
    return []


def build_batch_evidence(
    *,
    unit_id: str,
    reference: FrozenReference,
    quality: Mapping[str, Any],
    input_block: Mapping[str, Any],
    performance: Mapping[str, Any],
    attribution: Mapping[str, Any],
) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str]]:
    """生成该批的证据注册表（id -> entry）与 kind -> id 索引。"""
    registry: Dict[str, Dict[str, Any]] = {}
    kind_index: Dict[str, str] = {}

    def add(kind: str, value: Any, support: Optional[int],
            flags: Optional[Sequence[str]] = None) -> str:
        evidence_id, entry = make_registry_entry(
            batch_id=unit_id, kind=kind, value=value, support=support,
            reference_version=reference.ref_id,
            flags=flags)
        registry[evidence_id] = entry
        kind_index[kind] = evidence_id
        return evidence_id

    add("quality/data_quality", {
        "status": quality.get("status"),
        "checks": [{"id": item["id"], "status": item["status"], "value": item["value"]}
                   for item in quality.get("checks", [])],
        "missing_rate": quality.get("missing_rate"),
        "duplicate_rows": quality.get("duplicate_rows"),
        "duplicate_rate": quality.get("duplicate_rate"),
        "outlier_row_rate": (quality.get("outliers") or {}).get("row_rate"),
        "n_rows": quality.get("n_rows"),
        "n_groups": quality.get("n_groups"),
        "note": "质量通道只标记，不触发训练。",
    }, quality.get("n_rows"), _quality_flags(quality))
    add("quality/schema_units", {
        "schema_ok": quality.get("schema_ok"),
        "units_ok": quality.get("units_ok"),
        "key_violations": quality.get("key_violations"),
        "clipped_rate": quality.get("clipped_rate"),
        "n_features": quality.get("n_features"),
    }, quality.get("n_rows"), _quality_flags(quality))

    aggregate = dict(input_block.get("aggregate") or {})
    drift_flags: List[str] = []
    if input_block.get("status") == "NOT_COMPUTABLE":
        drift_flags.append(FLAG_INSUFFICIENT_SUPPORT)
    if (input_block.get("original_status") != "DRIFT"
            and aggregate.get("cross_check_score") is not None
            and int(aggregate.get("cross_check_score") or 0) >= int(aggregate.get("cross_check_k") or 1)):
        drift_flags.append(FLAG_PSI_ONLY)
    add("drift_input/js", {
        "status": input_block.get("status"),
        "original_status": input_block.get("original_status"),
        "method": input_block.get("method"),
        "aggregate": aggregate,
        "top_features": input_block.get("top_features"),
        "n_current": input_block.get("n_current"),
        "n_valid_rows": input_block.get("n_valid_rows"),
        "n_reference": input_block.get("n_reference"),
        "missing_rate": input_block.get("missing_rate"),
    }, input_block.get("n_valid_rows"), drift_flags)
    add("drift_input/psi_crosscheck", {
        "status": aggregate.get("cross_check_agrees"),
        "score": aggregate.get("cross_check_score"),
        "k": aggregate.get("cross_check_k"),
        "agrees_with_js": aggregate.get("cross_check_agrees"),
        "psi_median": aggregate.get("psi_median"),
        "psi_max": aggregate.get("psi_max"),
        "role": "PSI 仅作对照，不改变主判定的方法口径",
    }, input_block.get("n_valid_rows"), drift_flags)
    add("drift_input/top_features", {
        "top_features": input_block.get("top_features"),
        "rule": aggregate.get("rule"),
        "threshold_source": aggregate.get("threshold_source"),
    }, input_block.get("n_valid_rows"), drift_flags)

    if performance.get("scored"):
        incomplete = list((performance.get("metrics") or {}).get("incomplete_classes") or [])
        perf_flags = [FLAG_INCOMPLETE_CLASS_SUPPORT] if incomplete else []
        if performance.get("status") == "INSUFFICIENT":
            perf_flags.append(FLAG_INSUFFICIENT_SUPPORT)
        add("perf/macro_f1", {
            "macro_f1": performance.get("macro_f1"),
            "accuracy": (performance.get("metrics") or {}).get("accuracy"),
            "balanced_accuracy": (performance.get("metrics") or {}).get("balanced_accuracy"),
            "metric_policy_id": performance.get("metric_policy_id"),
            "incomplete_classes": incomplete,
            "support": performance.get("support"),
            "status": performance.get("status"),
        }, performance.get("support"), perf_flags)
        class4_flags = list(perf_flags)
        if performance.get("support_c4") is not None and reference.performance_rules:
            if int(performance["support_c4"]) < int(
                    reference.performance_rules.get("min_class4_support", 20)):
                class4_flags.append(FLAG_INSUFFICIENT_SUPPORT)
        add("perf/class4_metrics", {
            "support_c4": performance.get("support_c4"),
            "support_share_c4": performance.get("support_share_c4"),
            "support_share_c4_definition": performance.get("support_share_c4_definition"),
            "predicted_c4": performance.get("predicted_c4"),
            "tp_c4": performance.get("tp_c4"),
            "precision_c4": performance.get("precision_c4"),
            "precision_c4_definition": performance.get("precision_c4_definition"),
            "recall_c4": performance.get("class4_recall"),
            "false_alarm_rate_c4": performance.get("false_alarm_rate_c4"),
            "false_alarm_rate_c4_definition": performance.get("false_alarm_rate_c4_definition"),
            "false_alarm_true_class_counts": (attribution.get("class4_errors") or {}).get(
                "false_alarm_true_class_counts"),
        }, performance.get("support_c4"), class4_flags)
        add("perf/class1_metrics", {
            "support_c1": performance.get("support_c1"),
            "tp_c1": performance.get("tp_c1"),
            "recall_c1": performance.get("class1_recall"),
            "per_class": (performance.get("per_class") or {}).get("1"),
        }, performance.get("support_c1"), perf_flags)
        add("perf/class_mixture", {
            "true_share": performance.get("class_mixture", {}).get("true_share"),
            "pred_share": performance.get("class_mixture", {}).get("pred_share"),
        }, performance.get("support"), perf_flags)
        add("perf/misclassification", {
            "pairs": list(performance.get("misclassification") or [])[:20],
            "total_errors": performance.get("n_errors"),
            "rate_definition": "count / true_support(true_class)",
        }, performance.get("support"), perf_flags)
        if performance.get("e0_comparison"):
            add("perf/e0_comparison", performance.get("e0_comparison", {}),
                performance.get("support"), perf_flags)
        if attribution.get("class4_errors"):
            add("perf/class4_error_confidence", attribution.get("class4_errors"),
                performance.get("support_c4"), class4_flags)
        if attribution.get("score_distribution"):
            add("perf/score_distribution", attribution.get("score_distribution"),
                performance.get("support"), perf_flags)
    else:
        add("perf/unavailable", {
            "scored": False,
            "reason": (performance.get("incomplete_support_reasons") or ["LABEL_UNAVAILABLE"])[0],
            "fabricated_metrics": False,
        }, None, [FLAG_LABEL_UNAVAILABLE])

    if attribution.get("status") == "COMPUTED":
        class_conditional = attribution.get("class_conditional_profile_js_vs_reference_same_class")
        if class_conditional:
            add("attribution/class_conditional_js", class_conditional,
                performance.get("support"), [])
        if attribution.get("toluene_profile_vs_reference_classes"):
            add("attribution/toluene_profile_shift", {
                "profile_vs_reference_classes": attribution.get(
                    "toluene_profile_vs_reference_classes"),
                "top_shift_features": attribution.get("toluene_profile_shift_features"),
                "toluene_to_acetaldehyde_false_alarms": attribution.get(
                    "toluene_to_acetaldehyde_false_alarms"),
                "toluene_correct": attribution.get("toluene_correct"),
            }, performance.get("support"), [])
        if attribution.get("pairwise_vs_previous"):
            add("attribution/pairwise_vs_previous", attribution.get("pairwise_vs_previous"),
                performance.get("support"), [])
    return registry, kind_index


# ---------------------------------------------------------------------------
# diagnosis.json 组装与自检
# ---------------------------------------------------------------------------


REQUIRED_BATCH_FIELDS = ("event_id", "unit_id", "arrival_order", "model_sha256",
                         "reference_version", "evidence_class")
REQUIRED_TOP_FEATURES = ("feature_index", "metric", "value", "support", "direction")


def build_gas_diagnosis(
    *,
    batch_meta: Mapping[str, Any],
    reference: FrozenReference,
    features: np.ndarray,
    sample_ids: Sequence[str],
    schema_violations: Sequence[str] = (),
    labels: Optional[Sequence[int]] = None,
    predictions: Optional[Sequence[int]] = None,
    probabilities: Optional[np.ndarray] = None,
    e0_predictions: Optional[Sequence[int]] = None,
    previous: Optional[Mapping[str, Any]] = None,
    top_k: int = 5,
    computed_at: Optional[str] = None,
) -> Dict[str, Any]:
    """计算单批 diagnosis（事实）+ evidence_registry + drift_evidence。

    labels=None 时只做无标签诊断：performance 全部 None、flags=[LABEL_UNAVAILABLE]，
    不得出现任何伪造的 0/1 指标。
    """
    unit_id = str(batch_meta["unit_id"])
    quality = assess_data_quality(features=features, sample_ids=sample_ids,
                                  reference=reference, schema_violations=schema_violations)
    input_block = analyze_input_drift(reference, features, top_k=top_k)
    if labels is not None and predictions is not None:
        performance = compute_performance(
            unit_id=unit_id, labels=labels, predictions=predictions,
            probabilities=probabilities, e0_predictions=e0_predictions, reference=reference)
    else:
        reason = "LABEL_UNAVAILABLE：本批标签未获准释放或未封存评分"
        performance = empty_performance(reason)

    attribution = batch_attribution_facts(
        reference=reference, features=features, labels=labels, predictions=predictions,
        probabilities=probabilities, previous=previous, top_k=max(top_k, 8))

    flags: List[str] = []
    if labels is None or predictions is None:
        flags.append(FLAG_LABEL_UNAVAILABLE)
    if quality.get("status") == "FAIL":
        flags.append(FLAG_QUALITY_FAILED)
    elif quality.get("status") == "WARN":
        flags.append(FLAG_QUALITY_WARN)
    if input_block.get("status") == "NOT_COMPUTABLE":
        flags.append(FLAG_INSUFFICIENT_SUPPORT)
    if performance.get("status") == "INSUFFICIENT" and performance.get("scored"):
        flags.append(FLAG_INSUFFICIENT_SUPPORT)
    incomplete = list((performance.get("metrics") or {}).get("incomplete_classes") or [])
    if incomplete:
        flags.append(FLAG_INCOMPLETE_CLASS_SUPPORT)
    aggregate = dict(input_block.get("aggregate") or {})
    if (input_block.get("original_status") != "DRIFT"
            and int(aggregate.get("cross_check_score") or 0) >= int(aggregate.get("cross_check_k") or 1)
            and aggregate.get("cross_check_score") is not None):
        flags.append(FLAG_PSI_ONLY)
    flags = sorted(dict.fromkeys(flags))

    trigger_hint = build_trigger_hint(performance, reference.performance_rules)
    registry, kind_index = build_batch_evidence(
        unit_id=unit_id, reference=reference, quality=quality, input_block=input_block,
        performance=performance, attribution=attribution)

    reference_block = reference.reference_block()
    support_block = {
        "n_current": int(np.asarray(features).shape[0]),
        "class_mix": (performance.get("class_mixture", {}).get("true_share")
                      if performance.get("scored") else None),
        "condition_mix": {},
        "condition_mix_note": "原始 .dat 无工况/温湿度/浓度列，condition_mix 不可构造。",
    }
    diagnosis = {
        "schema": SCHEMA,
        "batch": {
            "event_id": batch_meta.get("event_id"),
            "unit_id": unit_id,
            "arrival_order": batch_meta.get("arrival_order"),
            "model_sha256": batch_meta.get("model_sha256"),
            "reference_version": reference.ref_id,
            "evidence_class": batch_meta.get("evidence_class", EVIDENCE_CLASS),
            "seal_id": batch_meta.get("seal_id"),
            "feedback_status": ("LABEL_AVAILABLE_AFTER_SEAL_VERIFIED" if labels is not None
                                else "LABEL_UNAVAILABLE"),
        },
        "evidence_class": batch_meta.get("evidence_class", EVIDENCE_CLASS),
        # ---- 原始 diagnosis 契约键 ----
        "data_quality": quality,
        "input_drift": {
            "status": input_block.get("original_status"),
            "status_detail": input_block.get("status"),
            "method": input_block.get("method"),
            "reference_version": input_block.get("reference_version"),
            "ref_hash": input_block.get("ref_hash"),
            "top_features": input_block.get("top_features"),
            "aggregate": aggregate,
            "n_current": input_block.get("n_current"),
            "n_valid_rows": input_block.get("n_valid_rows"),
            "n_reference": input_block.get("n_reference"),
            "missing_rate": input_block.get("missing_rate"),
            "cross_check": {"method": reference.cross_check,
                            "score": aggregate.get("cross_check_score"),
                            "k": aggregate.get("cross_check_k"),
                            "agrees_with_primary": aggregate.get("cross_check_agrees")},
            "ks_note": input_block.get("ks_note"),
            "detail_ref": "input",
        },
        "performance": performance,
        "evidence_registry": registry,
        "flags": flags,
        "physical_hypotheses": build_physical_hypotheses(attribution=attribution),
        # ---- Lead message-3 字段契约键 ----
        "quality": quality,
        "reference": reference_block,
        "input": {
            "method": input_block.get("method"),
            "cross_check": reference.cross_check,
            "status": input_block.get("status"),
            "original_status": input_block.get("original_status"),
            "per_feature": input_block.get("per_feature"),
            "aggregate": aggregate,
            "top_features": input_block.get("top_features"),
            "ks_note": input_block.get("ks_note"),
        },
        "support": support_block,
        "trigger_hint": trigger_hint,
        "computed_at": computed_at,
    }
    diagnosis["contract_problems"] = validate_diagnosis(diagnosis)
    drift_evidence = build_drift_evidence(
        task="gas",
        batch_id=unit_id,
        event_id=batch_meta.get("event_id"),
        quality=quality,
        reference=reference_block,
        input_block=diagnosis["input"],
        performance=performance,
        support=support_block,
        trigger_hint=trigger_hint,
        computed_at=computed_at,
    )
    return {
        "diagnosis": diagnosis,
        "evidence_registry": registry,
        "kind_index": kind_index,
        "drift_evidence": drift_evidence,
        "attribution": attribution,
        "quality": quality,
        "input": input_block,
        "performance": performance,
    }


def validate_diagnosis(diagnosis: Mapping[str, Any]) -> List[str]:
    """自检 diagnosis.json 是否满足冻结契约（原始契约 + Lead message-3 字段）。"""
    problems: List[str] = []
    if diagnosis.get("schema") != SCHEMA:
        problems.append("schema 不是 {}".format(SCHEMA))
    batch = diagnosis.get("batch") or {}
    for key in REQUIRED_BATCH_FIELDS:
        if batch.get(key) in (None, ""):
            problems.append("batch.{} 缺失".format(key))
    if diagnosis.get("evidence_class") not in (None, ""):
        if batch.get("evidence_class") != diagnosis.get("evidence_class"):
            problems.append("batch.evidence_class 与顶层 evidence_class 不一致")

    quality = diagnosis.get("data_quality") or {}
    for key in ("status", "checks", "missing_rate", "duplicate_rows", "outliers"):
        if key not in quality:
            problems.append("data_quality.{} 缺失".format(key))
    if not isinstance(quality.get("checks"), list) or len(quality.get("checks") or []) < 6:
        problems.append("data_quality.checks 少于 6 项")
    for key in ("schema_ok", "units_ok", "clipped_rate", "duplicate_rate",
                "key_violations", "n_rows", "n_groups"):
        if key not in quality:
            problems.append("quality.{} 缺失".format(key))

    input_drift = diagnosis.get("input_drift") or {}
    if input_drift.get("status") not in ("DRIFT", "STABLE", "INSUFFICIENT"):
        problems.append("input_drift.status 不在 DRIFT/STABLE/INSUFFICIENT")
    for key in ("method", "reference_version", "top_features"):
        if key not in input_drift:
            problems.append("input_drift.{} 缺失".format(key))
    for item in input_drift.get("top_features") or []:
        for key in REQUIRED_TOP_FEATURES:
            if key not in item:
                problems.append("input_drift.top_features 缺少 {}".format(key))
                break
    input_block = diagnosis.get("input") or {}
    if input_block.get("status") not in ("NO_DRIFT", "WATCH", "DRIFT", "NOT_COMPUTABLE"):
        problems.append("input.status 不在 NO_DRIFT/WATCH/DRIFT/NOT_COMPUTABLE")
    for key in ("per_feature", "aggregate"):
        if key not in input_block:
            problems.append("input.{} 缺失".format(key))

    performance = diagnosis.get("performance") or {}
    for key in ("status", "metrics", "class_mixture", "misclassification",
                "class4_precision", "class4_recall", "class4_false_alarm_rate",
                "class1_recall", "macro_f1", "support",
                "support_share_c4", "precision_c4", "false_alarm_rate_c4",
                "per_class", "support_total"):
        if key not in performance:
            problems.append("performance.{} 缺失".format(key))
    if performance.get("status") not in ("DEGRADED", "STABLE", "INSUFFICIENT"):
        problems.append("performance.status 不在 DEGRADED/STABLE/INSUFFICIENT")
    mixture = performance.get("class_mixture") or {}
    for key in ("true_share", "pred_share"):
        if key not in mixture:
            problems.append("performance.class_mixture.{} 缺失".format(key))
    for item in performance.get("misclassification") or []:
        for key in ("true_class", "pred_class", "count", "rate"):
            if key not in item:
                problems.append("performance.misclassification 缺少 {}".format(key))
                break
    if performance.get("scored") is False:
        for key in ("class4_precision", "class4_recall", "class4_false_alarm_rate",
                    "class1_recall", "macro_f1", "support_share_c4", "precision_c4",
                    "false_alarm_rate_c4"):
            if performance.get(key) is not None:
                problems.append("未评分批次 performance.{} 必须是 None（不得伪造）".format(key))
        if performance.get("class_mixture", {}).get("true_share") is not None:
            problems.append("未评分批次 class_mixture.true_share 必须是 None")

    reference_block = diagnosis.get("reference") or {}
    for key in ("ref_id", "ref_hash", "ref_frozen_at", "ref_roles", "ref_batches",
                "ref_n", "bin_edges_sha256", "method_params_sha256"):
        if key not in reference_block:
            problems.append("reference.{} 缺失".format(key))

    registry = diagnosis.get("evidence_registry") or {}
    if not isinstance(registry, dict) or not registry:
        problems.append("evidence_registry 为空或不是对象")
    for evidence_id, entry in registry.items():
        if not str(evidence_id).startswith("ev-{}".format(batch.get("unit_id") or "")):
            problems.append("证据 ID 前缀不符合 ev-<unit>-...: {}".format(evidence_id))
        for key in ("kind", "batch", "support", "value", "reference_version", "flags"):
            if key not in entry:
                problems.append("evidence_registry[{}] 缺少 {}".format(evidence_id, key))
                break
        if entry.get("batch") != batch.get("unit_id"):
            problems.append("evidence_registry[{}].batch 与批不一致".format(evidence_id))

    support = diagnosis.get("support") or {}
    for key in ("n_current", "class_mix", "condition_mix"):
        if key not in support:
            problems.append("support.{} 缺失".format(key))
    trigger_hint = diagnosis.get("trigger_hint") or {}
    for key in ("rule_id", "conditions_hit", "code"):
        if key not in trigger_hint:
            problems.append("trigger_hint.{} 缺失".format(key))
    if not isinstance(diagnosis.get("flags"), list):
        problems.append("flags 必须是数组")
    hypotheses = diagnosis.get("physical_hypotheses")
    if not isinstance(hypotheses, list) or not hypotheses:
        problems.append("physical_hypotheses 为空或不是数组")
    for item in hypotheses or []:
        if set(item.keys()) != {"text", "status"}:
            problems.append("physical_hypotheses 条目的键必须恰好是 text/status")
            break
        if item.get("status") not in ("UNVERIFIED_NO_DATA", "SUPPORTED"):
            problems.append("physical_hypotheses.status 非法: {}".format(item.get("status")))
            break
    return problems
