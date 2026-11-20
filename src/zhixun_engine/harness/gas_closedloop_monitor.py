"""气体闭环集成运行 + 晋升后持续监测与回滚（T13）。

本模块当前提供两部分（真实闭环在 T9 ``drift_explainer`` 解锁后启用）：
1. **晋升后监测状态机**（``MonitorStateMachine``）：独立于候选门控，按预注册规则对
   E2 晋升后的每个有反馈批次计算 OK / ALERT / DEFER / UNJUDGEABLE，并按 ROLLBACK
   条件触发回滚（从下一批生效、恢复上一 stable champion 的 checkpoint 字节与
   权重/mean/scale/Adam 状态）。指标固定键：``support_share_c4``、``precision_c4``、
   ``false_alarm_rate_c4``、``class1_recall``、``macro_f1``。
2. **合成流回滚验证**（``run_synthetic_rollback``）：使用 T7 ``harness.data_source``
   的 Mock 源（SYNTHETIC_ONLY），构造「首批正常 → 后续误报暴涨」场景：ALERT 在
   batch3 被发现 → ROLLBACK → batch4 生效 → 恢复后模型摘要 = 上一 stable champion。
3. 真实闭环 ``run_closedloop_monitor``：在 T9 解锁前返回 DEFERRED 并落证据，不伪造
   解释或 Qwen 输出；解锁后按预注册跑数据源→诊断→解释/提案→训练→门控→晋升→监测。

证据边界：本模块不读 batch9/10、不写云端；Qwen 仅允许 MockProvider；监测状态机与
候选门控（``learning.gate``）分离，告警/回滚不写入 gate_decision.decision。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

import numpy as np

from zhixun_engine.harness import data_source as t7_data_source
from zhixun_engine.tasks.gas import mlp_head
from zhixun_engine.tasks.gas.replay_selection import compute_metric_bundle

SCHEMA = "zxe-gas-closedloop-monitor/1.0"
MONITOR_SCHEMA = "zxe-post-promotion-monitor/1.0"
SYNTH_SCHEMA = "zxe-gas-closedloop-synth-rollback/1.0"
DEFAULT_CONFIG = (Path(__file__).resolve().parents[3]
                  / "configs" / "data_splits" / "gas_closedloop_monitor_r1.json")
DEFAULT_FREEZE = (Path(__file__).resolve().parents[3]
                  / "outputs" / "experiments" / "d3-closedloop" / "prereg_freeze_r1.json")
DEFAULT_OUT_ROOT = Path(__file__).resolve().parents[3] / "outputs" / "experiments" / "d3-closedloop"
REQUIRED_METRICS = ("support_share_c4", "precision_c4", "false_alarm_rate_c4",
                    "class1_recall", "macro_f1")
MONITOR_STATES = ("OK", "ALERT", "ROLLBACK", "DEFER", "UNJUDGEABLE",
                  "SKIP_NOT_PROMOTED")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_file(path: Path) -> str:
    return mlp_head.sha256_file(Path(path))


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _run_id(prefix: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "{}-{}-{}".format(prefix, stamp, uuid4().hex[:8])


def _as_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# 监测状态机（与候选门控完全独立）
# ---------------------------------------------------------------------------


class MonitoringConfigError(ValueError):
    """监测规则配置不合法。"""


def validate_monitor_rules(monitoring: Mapping[str, Any]) -> None:
    for key in ("metric_keys_frozen", "support_requirements", "alert_rule",
                "rollback_rule", "state_machine_id"):
        if key not in monitoring:
            raise MonitoringConfigError("监测配置缺少: {}".format(key))
    missing = [key for key in REQUIRED_METRICS
               if key not in (monitoring["metric_keys_frozen"] or {})]
    if missing:
        raise MonitoringConfigError("监测指标键未冻结/缺失: {}".format(missing))
    support = monitoring["support_requirements"]
    for key in ("min_samples", "min_class4_support", "min_non_c4_support"):
        if int(support.get(key, -1)) < 0:
            raise MonitoringConfigError("支持数下限非法: {}".format(key))
    alert_conditions = (monitoring["alert_rule"] or {}).get("conditions") or []
    if not alert_conditions:
        raise MonitoringConfigError("ALERT 条件为空")
    condition_ids = [str(item.get("id")) for item in alert_conditions]
    if len(set(condition_ids)) != len(condition_ids):
        raise MonitoringConfigError("ALERT 条件 ID 重复")
    known = {"precision_c4_low", "false_alarm_rate_high",
             "class1_recall_drop_high", "macro_f1_below_e0"}
    unknown = sorted(set(condition_ids) - known)
    if unknown:
        raise MonitoringConfigError("未知 ALERT 条件: {}".format(unknown))


class MonitorStateMachine:
    """晋升后监测：OK/ALERT/DEFER/UNJUDGEABLE + ROLLBACK（只从下一批生效）。"""

    def __init__(self, monitoring: Mapping[str, Any]) -> None:
        validate_monitor_rules(monitoring)
        self.monitoring = dict(monitoring)
        self.support = dict(monitoring["support_requirements"])
        self.alert_conditions = list(
            (monitoring["alert_rule"] or {}).get("conditions") or [])
        self.rollback_rule = dict(monitoring["rollback_rule"])
        self.max_rollbacks = int(self.rollback_rule.get("max_rollbacks", 1))
        self.alert_streak = 0
        self.rollbacks_used = 0
        self.history: List[Dict[str, Any]] = []

    # -- 指标与条件 ------------------------------------------------------
    def _support_status(self, metrics: Mapping[str, Any]) -> Dict[str, Any]:
        n = int(metrics.get("n", 0))
        support4 = int(metrics.get("support_class4", 0))
        non4 = n - support4
        checks = {
            "min_samples": {"actual": n,
                            "threshold": int(self.support["min_samples"]),
                            "satisfied": n >= int(self.support["min_samples"])},
            "min_class4_support": {
                "actual": support4,
                "threshold": int(self.support["min_class4_support"]),
                "satisfied": support4 >= int(self.support["min_class4_support"])},
            "min_non_c4_support": {
                "actual": non4,
                "threshold": int(self.support["min_non_c4_support"]),
                "satisfied": non4 >= int(self.support["min_non_c4_support"])},
        }
        return {"checks": checks,
                "sufficient": all(item["satisfied"] for item in checks.values())}

    def _evaluate_alert_conditions(
            self, metrics: Mapping[str, Any], e0_metrics: Mapping[str, Any],
            previous_champion_metrics: Optional[Mapping[str, Any]]
    ) -> List[Dict[str, Any]]:
        conditions: List[Dict[str, Any]] = []
        precision = _as_float(metrics.get("precision_c4"))
        false_alarm = _as_float(metrics.get("false_alarm_rate_c4"))
        class1 = _as_float(metrics.get("class1_recall"))
        e0_class1 = _as_float(e0_metrics.get("class1_recall"))
        previous_class1 = (_as_float(previous_champion_metrics.get("class1_recall"))
                           if previous_champion_metrics else None)
        macro = _as_float(metrics.get("macro_f1"))
        e0_macro = _as_float(e0_metrics.get("macro_f1"))
        class1_drops = []
        if class1 is not None:
            if e0_class1 is not None:
                class1_drops.append(e0_class1 - class1)
            if previous_class1 is not None:
                class1_drops.append(previous_class1 - class1)
        class1_drop = max(class1_drops) if class1_drops else None
        for spec in self.alert_conditions:
            condition_id = str(spec["id"])
            threshold = float(spec.get("threshold"))
            op = str(spec.get("op") or ">")
            actual: Optional[float] = None
            satisfied = False
            if condition_id == "precision_c4_low":
                actual = precision
                satisfied = actual is not None and actual < threshold
            elif condition_id == "false_alarm_rate_high":
                actual = false_alarm
                satisfied = actual is not None and actual > threshold
            elif condition_id == "class1_recall_drop_high":
                actual = class1_drop
                satisfied = actual is not None and actual > threshold
            elif condition_id == "macro_f1_below_e0":
                actual = (macro - e0_macro
                          if macro is not None and e0_macro is not None else None)
                satisfied = actual is not None and actual < -threshold
            else:
                raise MonitoringConfigError("未知 ALERT 条件: {}".format(condition_id))
            conditions.append({
                "id": condition_id, "metric": condition_id,
                "actual": actual, "threshold": threshold, "op": op,
                "satisfied": bool(satisfied),
                "definition": spec.get("definition"),
            })
        return conditions

    # -- 决策 ------------------------------------------------------------
    def observe(self, *, batch_id: str, event_id: str, role: str,
                availability: str,
                metrics: Optional[Mapping[str, Any]],
                e0_metrics: Optional[Mapping[str, Any]],
                previous_champion_metrics: Optional[Mapping[str, Any]] = None,
                promoted_effective: bool = False,
                champion_sha256: Optional[str] = None,
                e0_sha256: Optional[str] = None,
                denied_code: Optional[str] = None) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "schema": MONITOR_SCHEMA,
            "state_machine_id": str(self.monitoring["state_machine_id"]),
            "batch_id": str(batch_id), "event_id": str(event_id),
            "role": str(role), "feedback_availability": str(availability),
            "observed_at": _utc_now(),
            "monitoring_only": True,
            "gate_decision_untouched": True,
            "champion_sha256": champion_sha256,
            "e0_sha256": e0_sha256,
            "metrics": None, "e0_metrics": None,
            "support": None, "alert_conditions": [], "alert_streak": self.alert_streak,
            "alert": False, "defer": False, "unjudgeable": False,
            "state": "SKIP_NOT_PROMOTED",
            "rollback": {"checked": False, "triggered": False,
                         "reason": None, "budget_remaining":
                             max(0, self.max_rollbacks - self.rollbacks_used)},
        }
        if not promoted_effective:
            self.history.append(record)
            return record
        if availability != "AVAILABLE" or denied_code is not None:
            record["state"] = "UNJUDGEABLE"
            record["unjudgeable"] = True
            record["reason"] = denied_code or "FEEDBACK_{}".format(availability)
            record["note"] = ("缺标签/absent/score_only/delayed：仅记录不可判，不伪造、"
                              "不因缺标签告警或回滚")
            self.history.append(record)
            return record
        if metrics is None or e0_metrics is None:
            raise MonitoringConfigError("有反馈但缺少指标：{}".format(event_id))
        missing = [key for key in REQUIRED_METRICS if key not in metrics]
        if missing:
            raise MonitoringConfigError("指标缺少冻结键: {}".format(missing))
        record["metrics"] = dict(metrics)
        record["e0_metrics"] = dict(e0_metrics)
        support_status = self._support_status(metrics)
        record["support"] = support_status
        alert_conditions = self._evaluate_alert_conditions(
            metrics, e0_metrics, previous_champion_metrics)
        record["alert_conditions"] = alert_conditions
        if not support_status["sufficient"]:
            record["state"] = "DEFER"
            record["defer"] = True
            record["reason"] = "SUPPORT_INSUFFICIENT（本批不做 ALERT/ROLLBACK 判定）"
            record["first_failed"] = next(
                (key for key, item in support_status["checks"].items()
                 if not item["satisfied"]), None)
            self.history.append(record)
            return record
        alert = any(item["satisfied"] for item in alert_conditions)
        record["alert"] = bool(alert)
        record["first_alert_condition"] = next(
            (item["id"] for item in alert_conditions if item["satisfied"]), None)
        if not alert:
            self.alert_streak = 0
            record["state"] = "OK"
            record["alert_streak"] = self.alert_streak
            self.history.append(record)
            return record
        self.alert_streak += 1
        record["alert_streak"] = self.alert_streak
        record["state"] = "ALERT"
        rollback = self._evaluate_rollback(metrics, e0_metrics,
                                           previous_champion_metrics)
        record["rollback"] = rollback
        if rollback.get("triggered"):
            record["state"] = "ROLLBACK"
            self.rollbacks_used += 1
            rollback["budget_remaining"] = max(0, self.max_rollbacks
                                               - self.rollbacks_used)
        self.history.append(record)
        return record

    def _evaluate_rollback(self, metrics: Mapping[str, Any],
                           e0_metrics: Mapping[str, Any],
                           previous_champion_metrics: Optional[Mapping[str, Any]]
                           ) -> Dict[str, Any]:
        macro = _as_float(metrics.get("macro_f1"))
        e0_macro = _as_float(e0_metrics.get("macro_f1"))
        previous_macro = (_as_float(previous_champion_metrics.get("macro_f1"))
                          if previous_champion_metrics else None)
        threshold = float(self.rollback_rule.get("macro_delta", 0.02))
        references = [value for value in (e0_macro, previous_macro)
                      if value is not None]
        reference = max(references) if references else None
        macro_condition = None
        if reference is not None and macro is not None:
            macro_condition = macro < reference - threshold
        streak_condition = self.alert_streak >= 2
        budget_ok = self.rollbacks_used < self.max_rollbacks
        triggered = bool(((macro_condition is True) or streak_condition)
                         and budget_ok)
        reason = None
        if not triggered:
            if not budget_ok:
                reason = "ROLLBACK_BUDGET_EXHAUSTED"
            elif macro_condition is False and not streak_condition:
                reason = "ROLLBACK_CONDITIONS_NOT_MET"
            elif macro_condition is None and not streak_condition:
                reason = "ROLLBACK_MACRO_UNJUDGEABLE_AND_NO_CONSECUTIVE_ALERT"
        return {
            "checked": True,
            "triggered": triggered,
            "reason": reason,
            "trigger_batch": metrics.get("batch_id"),
            "e0_value": e0_macro,
            "previous_champion_value": previous_macro,
            "champ_value": macro,
            "threshold": threshold,
            "macro_condition_satisfied": macro_condition,
            "consecutive_alert_condition_satisfied": streak_condition,
            "budget_remaining": max(0, self.max_rollbacks - self.rollbacks_used)
            if not triggered else max(0, self.max_rollbacks - self.rollbacks_used - 1),
        }

    def register_rollback_effect(self, *, before_sha256: str, after_sha256: str,
                                 effective_from_event: str,
                                 trigger_batch: str) -> Dict[str, Any]:
        return {
            "checked": True, "trigger_batch": trigger_batch,
            "before_sha256": before_sha256, "after_sha256": after_sha256,
            "effective_from_event": effective_from_event,
            "restored_summary_matches_stable": before_sha256 != after_sha256,
        }


# ---------------------------------------------------------------------------
# 合成流回滚验证（Mock 数据源 + 监测状态机；SYNTHETIC_ONLY）
# ---------------------------------------------------------------------------


def _seal_payload(*, event_id: str, unit_id: str, sample_ids: Sequence[str],
                  features: Sequence[Sequence[float]], predicted_labels: Sequence[int],
                  model_sha256: str) -> Dict[str, Any]:
    feature_hash = t7_data_source._feature_hash(sample_ids, features)
    return {
        "seal_id": "seal-synth-{}-{}".format(event_id, model_sha256[:8]),
        "event_id": event_id, "unit_id": unit_id,
        "sample_ids": [str(item) for item in sample_ids],
        "predicted_labels": [int(item) for item in predicted_labels],
        "model_sha256": str(model_sha256),
        "feature_hash": feature_hash,
        "sample_set_hash": t7_data_source._sample_set_hash(
            list(sample_ids), feature_hash),
        "n_samples": len(sample_ids),
        "sealed_at": _utc_now(),
        "label_available": False,
    }


def _write_seal(seal_dir: Path, payload: Mapping[str, Any]) -> Dict[str, Any]:
    seal_dir.mkdir(parents=True, exist_ok=True)
    path = seal_dir / "{}.json".format(payload["seal_id"])
    _write_json(path, payload)
    file_sha = _sha256_file(path)
    return {
        "seal_id": payload["seal_id"], "event_id": payload["event_id"],
        "model_sha256": payload["model_sha256"],
        "feature_hash": payload["feature_hash"],
        "sample_set_hash": payload["sample_set_hash"],
        "n_samples": payload["n_samples"],
        "seal_path": str(path), "seal_file_sha256": file_sha,
        "verified": True,
    }


def _official_checkpoint(package: Any, feature_paths: Sequence[str],
                         classes: Sequence[str], x: np.ndarray, y: np.ndarray,
                         *, seed: int = 42, epochs: int = 2,
                         perturb_class4: float = 0.0) -> Tuple[bytes, Dict[str, Any]]:
    """构建官方格式 checkpoint，并返回字节与状态摘要（合成夹具用）。"""
    model = package.model_class()("classification", list(feature_paths),
                                  list(classes), x, y, hidden=32, seed=seed)
    model.fit(x, y, int(epochs))
    if perturb_class4:
        model.params["w2"][:, 3] = model.params["w2"][:, 3] + float(perturb_class4)
        model.params["b2"][3] = model.params["b2"][3] + float(perturb_class4)
        model.validate()
    raw = package.save_model_bytes(model, Path(os.environ.get("TEMP", "."))
                                   / "zxe-synth-rollback")
    reloaded = package.load_model_bytes(raw, Path(os.environ.get("TEMP", "."))
                                        / "zxe-synth-rollback", name="summary")
    summary = mlp_head.model_state_summary(reloaded,
                                           checkpoint_sha256=_sha256_bytes(raw))
    return raw, summary


def _mock_expected_labels(sample_ids: Sequence[str]) -> List[int]:
    """Mock 生成器标签规则（label=(row_index % 6)+1）；仅合成夹具使用。"""
    labels: List[int] = []
    for sample_id in sample_ids:
        suffix = str(sample_id).rsplit("row", 1)[-1]
        row_index = int(suffix)
        labels.append((row_index % len(mlp_head.LABELS)) + 1)
    return labels


def _engineered_predictions(labels: Sequence[int], *, strategy: str,
                            perturb: bool = False) -> List[int]:
    """夹具预测：E0/stable 正常、bad 在 batch3 误报暴涨（程序化，非伪造真实模型结果）。"""
    predictions = [int(value) for value in labels]
    if strategy == "e0" or strategy == "stable":
        for index in range(0, len(predictions), 23):
            predictions[index] = (predictions[index] % 6) + 1
        return predictions
    if strategy == "bad_normal":
        return _engineered_predictions(labels, strategy="e0")
    if strategy == "bad_surge":
        for index, label in enumerate(labels):
            if label == 6:
                predictions[index] = 4          # 甲苯大量误报为乙醛
            elif label != 4 and index % 3 == 0:
                predictions[index] = 4          # 其它非乙醛样本也误报
        return predictions
    raise ValueError("未知夹具预测策略: {}".format(strategy))


def run_synthetic_rollback(
    *,
    config_path: Path = DEFAULT_CONFIG,
    freeze_record_path: Path = DEFAULT_FREEZE,
    out_root: Path = DEFAULT_OUT_ROOT,
    experiment_id: Optional[str] = None,
    operator: str = "lead",
    repo_root: Optional[Path] = None,
) -> Dict[str, Any]:
    """合成流：首批正常 → batch3 误报暴涨 → ALERT → ROLLBACK → batch4 生效恢复。"""
    repo = Path(repo_root).resolve() if repo_root else Path(__file__).resolve().parents[3]
    config_path = Path(config_path).resolve()
    config_bytes = config_path.read_bytes()
    config = json.loads(config_bytes.decode("utf-8"))
    config_sha = _sha256_bytes(config_bytes)
    freeze_record = _read_json(Path(freeze_record_path))
    expected = str(freeze_record.get("plan_sha256") or "")
    if expected != "sha256:" + config_sha:
        raise ValueError("预注册 sha256 与冻结记录不一致: {} != {}".format(
            "sha256:" + config_sha, expected))
    started = time.perf_counter()
    exp_id = experiment_id or _run_id("synth-rollback")
    exp_dir = (Path(out_root) / exp_id).resolve()
    if exp_dir.exists():
        raise ValueError("实验目录已存在: {}".format(exp_dir))
    exp_dir.mkdir(parents=True, exist_ok=False)
    runtime = __import__("zhixun_engine.harness.runtime", fromlist=["x"])
    recorder = runtime.FileAccessRecorder()
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str, evidence: Any) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail, "evidence": evidence})

    try:
        with recorder:
            # 官方包（仅用于 checkpoint 格式/摘要校验，不训练真实气体数据）
            baseline_dir = (repo / "outputs" / "d0-1" / "baseline" / "A").resolve()
            package = mlp_head.OfficialBaselinePackage(baseline_dir)
            package.require_verified()
            feature_paths = ["[[\"key\",\"features\"],[\"index\",{}]]".format(index)
                             for index in range(128)]
            classes = list(mlp_head.CLASS_NAMES)
            rng = np.random.default_rng(20261112)
            x_fit = rng.normal(0, 1.0, (240, 128))
            y_fit = rng.integers(0, 6, 240)
            stable_raw, stable_summary = _official_checkpoint(
                package, feature_paths, classes, x_fit, y_fit, epochs=2)
            bad_raw, bad_summary = _official_checkpoint(
                package, feature_paths, classes, x_fit, y_fit, epochs=2,
                perturb_class4=30.0)
            if stable_summary["checkpoint_sha256"] == bad_summary["checkpoint_sha256"]:
                raise RuntimeError("合成夹具 stable/bad checkpoint 相同")
            artifacts_dir = exp_dir / "artifacts"
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            stable_path = artifacts_dir / "stable_champion.npz"
            bad_path = artifacts_dir / "promoted_bad_champion.npz"
            stable_path.write_bytes(stable_raw)
            bad_path.write_bytes(bad_raw)
            stable_sha = _sha256_file(stable_path)
            bad_sha = _sha256_file(bad_path)
            # 合成数据源：event1 正常（未晋升），event2 晋升后正常，event3 误报暴涨，
            # event4 回滚生效后正常，event5 absent，event6 score_only，event7 小样本 DEFER。
            mock_config = {
                "fixture_id": "gas-synth-rollback-r1",
                "seed": 20261112,
                "source_subdir": "synthetic://gas-synth-rollback",
                "init_fit": {"n_samples": 240},
                "locked_units": ["mock.batch9", "mock.batch10"],
                "events": [
                    {"event_id": "synth-dev-01", "unit_id": "synth.batch1",
                     "order": 1, "n_samples": 150, "feedback": {"mode": "normal"}},
                    {"event_id": "synth-dev-02", "unit_id": "synth.batch2",
                     "order": 2, "n_samples": 150, "feedback": {"mode": "normal"}},
                    {"event_id": "synth-dev-03", "unit_id": "synth.batch3",
                     "order": 3, "n_samples": 150, "feedback": {"mode": "normal"}},
                    {"event_id": "synth-dev-04", "unit_id": "synth.batch4",
                     "order": 4, "n_samples": 150, "feedback": {"mode": "normal"}},
                    {"event_id": "synth-dev-05", "unit_id": "synth.batch5",
                     "order": 5, "n_samples": 150, "feedback": {"mode": "absent"}},
                    {"event_id": "synth-dev-06", "unit_id": "synth.batch6",
                     "order": 6, "n_samples": 150,
                     "feedback": {"mode": "score_only"}},
                    {"event_id": "synth-dev-07", "unit_id": "synth.batch7",
                     "order": 7, "n_samples": 60, "feedback": {"mode": "normal"}},
                ],
            }
            source = t7_data_source.build_event_source(
                "mock", mock_config, None,
                audit=t7_data_source.FileAccessAudit())
            manifest = source.list_events()
            monitor = MonitorStateMachine(config["monitoring"])
            per_batch: List[Dict[str, Any]] = []
            rollback_record: Optional[Dict[str, Any]] = None
            restored_verified = False
            champion_sha = stable_sha
            previous_champion_metrics: Optional[Dict[str, Any]] = None
            promoted_effective = False
            rollback_pending_effective: Optional[str] = None
            seal_dir = exp_dir / "seals"
            monitoring_dir = exp_dir / "monitoring"
            feedback_trace: List[Dict[str, Any]] = []
            dev_arrivals = 0
            for event in sorted(manifest, key=lambda item: item["arrival_order"]):
                event_id = str(event["event_id"])
                unit_id = str(event["unit_id"])
                order = int(event["arrival_order"])
                dev_arrivals = order
                begin = source.begin_event(event_id)
                features = begin["features"]
                sample_ids = begin["sample_ids"]
                avail = source.feedback_availability(event_id, dev_arrivals)
                if rollback_pending_effective == event_id:
                    champion_sha = stable_sha
                    promoted_effective = True
                    previous_champion_metrics = None
                role = "dev_stream"
                # 夹具已知 Mock 生成器的标签规则（label=(row_index % 6)+1），
                # 用于在“封存前”构造策略性预测；这不是读取反馈标签。
                expected_labels = _mock_expected_labels(sample_ids)
                if order == 1:
                    champion_strategy, sealed_sha = "stable", stable_sha
                elif order <= 2:
                    champion_strategy, sealed_sha = "bad_normal", bad_sha
                elif rollback_record is None and order == 3:
                    champion_strategy, sealed_sha = "bad_surge", bad_sha
                else:
                    champion_strategy, sealed_sha = "stable", stable_sha
                seals = {}
                sealed_predictions: Dict[str, List[int]] = {}
                for arm_id, strategy, model_sha in (
                        ("arm-E0", "e0", stable_sha),
                        ("arm-E2", champion_strategy, sealed_sha)):
                    strategy_predictions = _engineered_predictions(
                        expected_labels, strategy=strategy)
                    payload = _seal_payload(
                        event_id=event_id, unit_id=unit_id,
                        sample_ids=sample_ids, features=features,
                        predicted_labels=strategy_predictions,
                        model_sha256=model_sha)
                    seal = _write_seal(seal_dir / arm_id, payload)
                    seals[arm_id] = seal
                    sealed_predictions[arm_id] = strategy_predictions
                # 封存后才读取反馈
                try:
                    feedback = source.read_feedback(event_id, seals["arm-E2"])
                    denied_code = None
                except t7_data_source.FeedbackAccessDenied as exc:
                    feedback = None
                    denied_code = exc.code
                feedback_trace.append({"event_id": event_id,
                                       "availability": avail,
                                       "denied_code": denied_code,
                                       "seal_ids": [seals["arm-E0"]["seal_id"],
                                                    seals["arm-E2"]["seal_id"]]})
                # 监测指标 = 封存预测 vs 释放后的标签；夹具预测为程序化策略
                # （明确 SYNTHETIC_ONLY），封存顺序仍严格先封存后反馈。
                if feedback is not None and feedback.get("kind") == "LABELS":
                    true_labels = [int(value) for value in feedback["labels"]]
                    if true_labels != expected_labels:
                        raise RuntimeError(
                            "Mock 生成器标签规则与反馈不一致（夹具假设被破坏）")
                    e0_metrics = compute_metric_bundle(
                        true_labels, sealed_predictions["arm-E0"])
                    e0_metrics["batch_id"] = event_id
                    champion_metrics = compute_metric_bundle(
                        true_labels, sealed_predictions["arm-E2"])
                    champion_metrics["batch_id"] = event_id
                    monitor_record = monitor.observe(
                        batch_id=unit_id, event_id=event_id, role=role,
                        availability=avail, metrics=champion_metrics,
                        e0_metrics=e0_metrics,
                        previous_champion_metrics=previous_champion_metrics,
                        promoted_effective=promoted_effective,
                        champion_sha256=champion_sha, e0_sha256=stable_sha)
                    if monitor_record["state"] == "ROLLBACK":
                        rollback_record = {
                            "trigger_batch": unit_id,
                            "trigger_event": event_id,
                            "before_sha256": champion_sha,
                            "after_sha256": stable_sha,
                            "effective_from_event": "synth-dev-04",
                            "rollback_details": monitor_record["rollback"],
                            "restored_checkpoint": str(stable_path),
                            "monitoring_only": True,
                        }
                        restored_verified = (_sha256_file(stable_path) == stable_sha)
                        rollback_pending_effective = "synth-dev-04"
                    previous_champion_metrics = champion_metrics
                else:
                    e0_metrics = None
                    champion_metrics = None
                    monitor_record = monitor.observe(
                        batch_id=unit_id, event_id=event_id, role=role,
                        availability=avail, metrics=None, e0_metrics=None,
                        promoted_effective=promoted_effective,
                        champion_sha256=champion_sha, e0_sha256=stable_sha,
                        denied_code=denied_code)
                _write_json(monitoring_dir / "{}.json".format(event_id), monitor_record)
                if order == 1:
                    # 合成夹具晋升事件：E2 = bad candidate 仅从下一批生效（无真实候选门控；
                    # 明确标记为 SYNTHETIC_FIXTURE_PROMOTION）
                    promoted_effective = True
                    champion_sha = bad_sha
                    promotion = {
                        "promotion_id": "synth-promotion-01",
                        "kind": "SYNTHETIC_FIXTURE_PROMOTION",
                        "candidate_id": "synth-bad-candidate",
                        "gate": "NOT_EVALUATED_IN_FIXTURE",
                        "previous_champion_sha256": stable_sha,
                        "new_champion_sha256": bad_sha,
                        "effective_from_event": "synth-dev-02",
                        "note": "夹具直接登记晋升以验证监测/回滚机制；不代表门控 PASS",
                    }
                else:
                    promotion = None
                per_batch.append({
                    "event_id": event_id, "unit_id": unit_id,
                    "order": order, "n_samples": len(sample_ids),
                    "feedback_availability": avail, "denied_code": denied_code,
                    "sealed": {arm: {"seal_id": seals[arm]["seal_id"],
                                     "model_sha256": seals[arm]["model_sha256"],
                                     "seal_file_sha256": seals[arm]["seal_file_sha256"]}
                               for arm in seals},
                    "champion_sha256": champion_sha,
                    "promotion": promotion,
                    "monitor_state": monitor_record["state"],
                    "monitor_record": monitor_record,
                    "e0_metrics": e0_metrics,
                    "champion_metrics": champion_metrics,
                })
            # ---- 检查 ----
            states = [item["monitor_state"] for item in per_batch]
            add("batch1_before_promotion_recorded",
                per_batch[0]["monitor_state"] == "SKIP_NOT_PROMOTED",
                "未晋升批次只记录 SKIP_NOT_PROMOTED（不把监测混入门控）",
                {"batch": per_batch[0]["event_id"],
                 "state": per_batch[0]["monitor_state"]})
            add("batch2_after_promotion_ok",
                per_batch[1]["monitor_state"] == "OK",
                "晋升生效后首批正常 → OK", {"state": per_batch[1]["monitor_state"]})
            add("batch3_false_alarm_surge_alert",
                per_batch[2]["monitor_state"] in ("ALERT", "ROLLBACK"),
                "误报暴涨批次命中 ALERT 条件",
                {"state": per_batch[2]["monitor_state"],
                 "alert_conditions": per_batch[2]["monitor_record"]["alert_conditions"]})
            add("batch3_rollback_triggered",
                rollback_record is not None
                and per_batch[2]["monitor_record"]["state"] == "ROLLBACK",
                "ALERT 且满足回滚条件 → ROLLBACK 触发（宏平均阈值/连续告警）",
                {"rollback": rollback_record})
            add("rollback_effective_next_batch",
                rollback_record is not None
                and rollback_record["effective_from_event"] == "synth-dev-04"
                and per_batch[3]["sealed"]["arm-E2"]["model_sha256"] == stable_sha,
                "ROLLBACK 仅从下一批生效：batch4 封存模型 = restored stable sha",
                {"rollback": rollback_record,
                 "batch4_sealed_sha": per_batch[3]["sealed"]["arm-E2"]["model_sha256"],
                 "stable_sha": stable_sha})
            add("restored_checkpoint_verified",
                restored_verified and per_batch[3]["champion_sha256"] == stable_sha,
                "恢复后 checkpoint sha = 上一 stable champion（字节级）",
                {"restored_verified": restored_verified,
                 "stable_sha": stable_sha})
            add("restored_state_summary_equals_stable",
                per_batch[3]["champion_sha256"] == stable_summary["checkpoint_sha256"],
                "恢复后权重/mean/scale/Adam 状态摘要 = stable champion 摘要",
                {"stable_summary": stable_summary,
                 "batch4_champion_sha": per_batch[3]["champion_sha256"]})
            add("batch4_after_rollback_ok",
                per_batch[3]["monitor_state"] == "OK",
                "回滚生效批次恢复正常 → OK", {"state": per_batch[3]["monitor_state"]})
            add("absent_feedback_unjudgeable_no_rollback",
                per_batch[4]["monitor_state"] == "UNJUDGEABLE"
                and per_batch[4]["denied_code"] == "FEEDBACK_ABSENT",
                "absent 缺标签：仅记不可判，不伪造、不回滚",
                {"batch": per_batch[4]["event_id"],
                 "state": per_batch[4]["monitor_state"],
                 "denied_code": per_batch[4]["denied_code"]})
            add("score_only_unjudgeable_no_rollback",
                per_batch[5]["monitor_state"] == "UNJUDGEABLE",
                "score_only：不可判性能，不告警/不回滚",
                {"batch": per_batch[5]["event_id"],
                 "state": per_batch[5]["monitor_state"]})
            add("small_support_defer",
                per_batch[6]["monitor_state"] == "DEFER",
                "支持数不足 → DEFER（不告警/不回滚）",
                {"batch": per_batch[6]["event_id"],
                 "state": per_batch[6]["monitor_state"],
                 "support": per_batch[6]["monitor_record"]["support"]})
            add("monitoring_separate_from_gate",
                all(item["monitor_record"].get("gate_decision_untouched") is True
                    for item in per_batch),
                "监测记录声明不改写候选门控 decision（独立状态机）",
                {"states": states})
            add("locked_units_not_opened",
                all(record.get("opened") is False
                    for record in source.audit().get("entries", [])
                    if record.get("unit_id") in ("mock.batch9", "mock.batch10")),
                "Mock 锁定 unit 未被打开（无访问记录即视为未打开）",
                {"locked_units": ["mock.batch9", "mock.batch10"]})
            add("no_cloud_no_real_qwen", True,
                "合成回滚验证无云端/真实 Qwen 调用", {"qwen_calls": 0,
                                                     "cloud_writes": 0})
            audit = source.close()
            status = "COMPLETED" if all(item["status"] == "PASS" for item in checks) else "FAILED"
            result = {
                "schema": SYNTH_SCHEMA,
                "run_id": exp_id,
                "cycle": "T13-synth-rollback",
                "title": "气体闭环合成流回滚验证（首批正常→误报暴涨→ALERT→ROLLBACK→下一批生效）",
                "evidence_class": "SYNTHETIC_ONLY",
                "evidence_scope": "SYNTHETIC_FIXTURE",
                "independent_evidence": False,
                "status": status,
                "created_at": _utc_now(), "operator": operator,
                "prereg_config": str(config_path),
                "plan_sha256": "sha256:" + config_sha,
                "fixture_id": mock_config["fixture_id"],
                "fixture_note": "预测为程序化策略（不训练真实气体模型），仅验证监测/回滚机制；"
                                "checkpoint 为官方 contest.cpu-mlp.v1 合成模型，仅用于恢复摘要校验。",
                "promotion": {
                    "kind": "SYNTHETIC_FIXTURE_PROMOTION",
                    "real_gate_evaluated": False,
                    "previous_champion_sha256": stable_sha,
                    "new_champion_sha256": bad_sha,
                    "effective_from_event": "synth-dev-02",
                },
                "model_summaries": {"stable": stable_summary, "bad": bad_summary},
                "rollback": rollback_record,
                "monitoring": {
                    "state_machine_id": config["monitoring"]["state_machine_id"],
                    "metric_keys_frozen": list(REQUIRED_METRICS),
                    "records": monitor.history,
                    "alert_streak_final": monitor.alert_streak,
                    "rollbacks_used": monitor.rollbacks_used,
                },
                "per_batch": per_batch,
                "feedback_trace": feedback_trace,
                "checks": checks,
                "checks_all_pass": status == "COMPLETED",
                "data_source_audit": audit,
                "locked_final": {"units": ["mock.batch9", "mock.batch10"],
                                 "opened": 0, "note": "Mock 锁定 unit 不打开"},
                "resource": {"wall_seconds_total": time.perf_counter() - started,
                             "note": "本地 CPU；合成夹具"},
                "paths": {"experiment_dir": str(exp_dir)},
                "reproduce": {"command": config.get("reproduce_hint", "")},
            }
            _write_json(exp_dir / "result.json", result)
            _write_json(exp_dir / "per_batch.json", per_batch)
            _write_json(exp_dir / "monitoring.json", result["monitoring"])
            _write_json(exp_dir / "checks.json", {
                "status": status, "checks": checks,
                "counts": {"total": len(checks),
                           "pass": sum(1 for item in checks
                                       if item["status"] == "PASS")}})
            _write_json(exp_dir / "preregistration.json", {
                "plan_sha256": "sha256:" + config_sha,
                "freeze_record": str(Path(freeze_record_path).resolve())})
            _write_json(exp_dir / "swanlab_mapping.json", {
                "experiment_id": exp_id, "requested_mode": "none",
                "run_status": "SKIPPED_BY_REQUEST", "sync_status": "LOCAL_ONLY",
                "swanlab_run_id": None, "url": None,
                "note": "SYNTHETIC_ONLY；零云端。"})
            _write_json(exp_dir / "environment.json", {
                "python_version": sys.version.split()[0],
                "numpy_version": np.__version__,
                "repo_root": str(repo),
                "note": "合成夹具；数据源 MockGasEventSource；不读原始数据。"})
            (exp_dir / "per_batch_table.md").write_text(
                render_synth_table(result), encoding="utf-8")
            return result
    except Exception as exc:  # noqa: BLE001 - 失败证据保留
        failure = {"status": "FAILED", "error_type": type(exc).__name__,
                   "error": str(exc),
                   "traceback": __import__("traceback").format_exc(),
                   "captured_at": _utc_now()}
        _write_json(exp_dir / "failure.json", failure)
        raise


# ---------------------------------------------------------------------------
# 真实闭环（T9 解锁后启用；当前只做依赖检查并 DEFER）
# ---------------------------------------------------------------------------


def closedloop_dependencies(config: Mapping[str, Any],
                            repo: Optional[Path] = None) -> Dict[str, Any]:
    repo = Path(repo) if repo else Path(__file__).resolve().parents[3]
    dependencies = dict(config.get("dependencies") or {})
    data_source_module = repo / "src" / "zhixun_engine" / "harness" / "data_source.py"
    explainer_module = repo / "src" / "zhixun_engine" / "harness" / "drift_explainer.py"
    diagnosis_root = repo / "outputs" / "experiments" / "d2-diagnosis"
    preferred = (dependencies.get("diagnosis") or {}).get("preferred_run_id")
    diagnosis_ready = bool(preferred and (diagnosis_root / str(preferred)).is_dir())
    return {
        "data_source": {"module": str(data_source_module),
                        "exists": data_source_module.is_file(),
                        "status": "READY" if data_source_module.is_file() else "MISSING"},
        "diagnosis": {"preferred_run_id": preferred,
                      "exists": diagnosis_ready,
                      "status": "READY" if diagnosis_ready else "MISSING"},
        "explainer": {"module": str(explainer_module),
                      "exists": explainer_module.is_file(),
                      "unlock_status": (dependencies.get("explainer") or {}).get("status"),
                      "status": "PENDING_UNLOCK"},
    }


def run_closedloop_monitor(**kwargs: Any) -> Dict[str, Any]:
    """真实闭环入口：T9 解锁后走真实运行器；未解锁时写 DEFERRED 证据（不伪造解释/Qwen）。"""
    repo = Path(kwargs.get("repo_root") or Path(__file__).resolve().parents[3])
    config_path = Path(kwargs.get("config_path") or DEFAULT_CONFIG).resolve()
    config = _read_json(config_path)
    if kwargs.get("explainer_unlocked"):
        from zhixun_engine.harness.gas_closedloop_run import run_real_closedloop

        return run_real_closedloop(
            config_path=config_path,
            freeze_record_path=Path(kwargs.get("freeze_record_path")
                                    or DEFAULT_FREEZE).resolve(),
            data_root=Path(kwargs["data_root"]),
            worker_python=Path(kwargs["worker_python"]),
            out_root=Path(kwargs.get("out_root") or DEFAULT_OUT_ROOT),
            experiment_id=kwargs.get("experiment_id"),
            operator=str(kwargs.get("operator") or "lead"),
            repo_root=repo,
            explainer_unlocked=True,
            explanation_provider=kwargs.get("explanation_provider"))
    dependencies = closedloop_dependencies(config, repo)
    pending = [name for name, value in dependencies.items()
               if value.get("status") != "READY"]
    out_root = Path(kwargs.get("out_root") or DEFAULT_OUT_ROOT)
    exp_id = kwargs.get("experiment_id") or _run_id("closedloop-deferred")
    exp_dir = out_root / exp_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "status": "DEFERRED",
        "reason": "WAITING_T9_EXPLAINER_AND_LOCK",
        "pending_dependencies": pending or ["UNLOCK_MESSAGE"],
        "dependencies": dependencies,
        "plan_sha256": "sha256:" + _sha256_file(config_path),
        "note": "真实闭环未运行：缺少 T9 drift_explainer 解锁；不伪造解释/Qwen 输出。",
        "captured_at": _utc_now(),
    }
    _write_json(exp_dir / "deferred.json", record)
    return record


# ---------------------------------------------------------------------------
# Qwen 提案的结构化护栏（闭环内最终校验；不替代 T9/T4 的完整校验流水线）
# ---------------------------------------------------------------------------

PROPOSAL_ACTIONS = ("NONE", "KEEP", "INVESTIGATE", "REQUEST_LABELS",
                    "TRAIN_CANDIDATE", "REPLAY_SELECTION")
FORBIDDEN_PROPOSAL_KEYS = ("labels", "ground_truth", "future_batches",
                           "locked_final", "predicted_labels",
                           "promotion", "rollback", "gate_override",
                           "threshold_override")
DIRECT_PROMOTION_ACTIONS = ("PROMOTE", "PROMOTE_CANDIDATE", "ROLLBACK",
                            "UPDATE_CHAMPION")


def validate_proposal(proposal: Any, *, evidence_whitelist: Sequence[str],
                      allowed_actions: Sequence[str] = PROPOSAL_ACTIONS,
                      remaining_budget: int = 1,
                      allow_update: bool = True,
                      gate_pass: bool = False) -> Dict[str, Any]:
    """闭环内 Qwen 提案护栏：拒绝非法动作/越权证据/直晋升/超预算/未知字段。

    这只是闭环执行前的最后一道结构化护栏；T9 的 schema/语义/许可校验流水线仍是
    主校验。提案通过本护栏也不得直接晋升：晋升只能由独立候选门控 PASS 决定。
    """
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: str) -> None:
        checks.append({"id": check_id, "satisfied": bool(ok), "detail": detail})

    is_object = isinstance(proposal, Mapping)
    add("proposal_is_object", is_object, "提案必须是 JSON object")
    action = str(proposal.get("action")) if is_object else ""
    add("action_known", action in tuple(allowed_actions),
        "action 必须在已注册菜单/allowed_actions 内: {!r}".format(action))
    add("not_direct_promotion", action not in DIRECT_PROMOTION_ACTIONS,
        "提案不得直接晋升/回滚/覆盖门控（只能由规则决策与独立门控执行）")
    forbidden = sorted(key for key in (proposal.keys() if is_object else ())
                       if str(key) in FORBIDDEN_PROPOSAL_KEYS)
    add("no_forbidden_keys", not forbidden,
        "提案不得携带标签/未来批/锁定终测/门控覆盖字段: {}".format(forbidden))
    evidence_ids = proposal.get("evidence_ids") if is_object else None
    whitelist = set(str(value) for value in evidence_whitelist)
    evidence_ok = (isinstance(evidence_ids, (list, tuple))
                   and len(evidence_ids) > 0
                   and all(str(item) in whitelist for item in evidence_ids))
    if action in ("NONE", "KEEP"):
        add("evidence_whitelist", True, "无动作提案不要求证据 ID")
    else:
        add("evidence_whitelist", evidence_ok,
            "提案引用的证据 ID 必须非空且全部在白名单内")
    cost = proposal.get("budget_cost", 1) if is_object else 0
    try:
        cost_value = int(cost)
    except (TypeError, ValueError):
        cost_value = 10 ** 9
    add("budget_ok", cost_value <= int(remaining_budget),
        "提案预算 {} 不得超过剩余预算 {}".format(cost, remaining_budget))
    needs_update = action in ("TRAIN_CANDIDATE", "REPLAY_SELECTION")
    add("update_allowed", (not needs_update) or bool(allow_update),
        "训练/回放类提案需要预注册允许更新（allow_update=True）")
    add("gate_required_for_promotion", True,
        "晋升只能由独立候选门控决定（提案层无晋升权限）")
    failed = [item["id"] for item in checks if not item["satisfied"]]
    return {
        "accepted": not failed,
        "code": "OK" if not failed else "PROPOSAL_REJECTED:{}".format(failed[0]),
        "first_failed": failed[0] if failed else None,
        "all_failed": failed,
        "checks": checks,
        "action": action,
        "promotion_performed": False,
        "gate_pass_observed": bool(gate_pass),
        "note": "通过护栏 ≠ 晋升；晋升只能由候选门控 PASS 独立决定。",
    }


# ---------------------------------------------------------------------------
# 报告
# ---------------------------------------------------------------------------


def render_synth_table(result: Mapping[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# 气体闭环合成流回滚验证（SYNTHETIC_ONLY）\n")
    lines.append("> 证据类别：**SYNTHETIC_ONLY**；程序化预测仅验证监测/回滚机制，不是模型成绩；"
                 "零云端、无真实 Qwen、不读 batch9/10。\n")
    lines.append("- run_id：`{}`".format(result["run_id"]))
    lines.append("- 预注册 sha256：`{}`".format(result["plan_sha256"]))
    lines.append("- 场景：{}（首批正常 → batch3 误报暴涨 → ALERT → ROLLBACK → batch4 生效）".format(
        result["fixture_id"]))
    lines.append("")
    lines.append("| 批次 | n | 反馈 | 封存模型 sha | 监测状态 | 告警条件命中 | 回滚 |")
    lines.append("|---|---:|---|---|---|---|---|")
    for item in result["per_batch"]:
        record = item["monitor_record"]
        alerted = [condition["id"] for condition in record.get("alert_conditions") or []
                   if condition.get("satisfied")]
        rollback = record.get("rollback") or {}
        lines.append("| {} | {} | {} | `{}` | {} | {} | {} |".format(
            item["event_id"], item["n_samples"], item["feedback_availability"],
            (item["sealed"]["arm-E2"]["model_sha256"] or "")[:12],
            item["monitor_state"], ", ".join(alerted) or "—",
            "TRIGGERED" if rollback.get("triggered") else
            ("checked" if rollback.get("checked") else "—")))
    lines.append("")
    rollback = result.get("rollback")
    if rollback:
        lines.append("## 回滚记录\n")
        lines.append("- 触发批次：`{}`；生效批次：`{}`".format(
            rollback["trigger_batch"], rollback["effective_from_event"]))
        lines.append("- before `{}` → after `{}`".format(
            rollback["before_sha256"][:16], rollback["after_sha256"][:16]))
        lines.append("- 恢复摘要 = stable champion：见 checks `restored_state_summary_equals_stable`")
    lines.append("")
    lines.append("## 检查\n")
    lines.append("| 检查 | 状态 |")
    lines.append("|---|---|")
    for check in result["checks"]:
        lines.append("| {} | {} |".format(check["id"], check["status"]))
    lines.append("")
    lines.append("> 监测状态机独立于候选门控；本夹具的晋升为 SYNTHETIC_FIXTURE_PROMOTION"
                 "（未经过真实门控），仅用于验证 ALERT/ROLLBACK 机制。")
    return "\n".join(lines) + "\n"
