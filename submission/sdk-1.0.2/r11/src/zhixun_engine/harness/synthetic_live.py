"""统一 live drift-stream 的合成夹具（SYNTHETIC_ONLY）。

用于验证真实执行器（harness/live_runner.py）的流程语义：两阶段读取、封存核验、
反馈延迟/缺失、重复事件/回执、候选失败、前向门控、晋升生效、晋升后监测、回滚、
进程硬杀后恢复的游标/现役版本/预算一致性。不构成任何模型效果证据。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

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
)

N_CLASSES = 4


def _feature_rows(labels: Sequence[int], quality: float, salt: str,
                  candidate_delta: float = 0.0) -> List[List[float]]:
    import hashlib

    rows: List[List[float]] = []
    for index, label in enumerate(labels):
        digest = hashlib.sha256(
            "{}:{}".format(salt, index).encode("utf-8")).hexdigest()
        u = int(digest[:8], 16) / float(0xFFFFFFFF)
        rows.append([float(label), u, quality, candidate_delta])
    return rows


def make_labels(count: int, salt: str) -> List[int]:
    import hashlib

    labels: List[int] = []
    for index in range(count):
        digest = hashlib.sha256(
            "{}:{}".format(salt, index).encode("utf-8")).hexdigest()
        labels.append(int(digest[-1], 16) % N_CLASSES + 1)
    return labels


class SyntheticEventSource:
    """内存合成事件源（复用 data_source._verify_seal 的两阶段语义）。"""

    kind = "synthetic_live_source"

    def __init__(self, fixture: Mapping[str, Any]) -> None:
        self.fixture = dict(fixture)
        self.events: List[Dict[str, Any]] = []
        self.labels_by_event: Dict[str, List[int]] = {}
        self.availability: Dict[str, str] = {}
        self.delayed_until: Dict[str, int] = {}
        self._payloads: Dict[str, Dict[str, Any]] = {}
        self.audit_log = ds_mod.FileAccessAudit()
        self._recovery_mode = False
        self._load_events()

    def _load_events(self) -> None:
        init_count = int(self.fixture.get("init_fit_samples", 200))
        init_labels = make_labels(init_count, "init")
        self.init_fit = [{
            "sample_id": "init-s{:04d}".format(index),
            "features": row, "label": float(label),
            "unit_id": "init", "group": "init"}
            for index, (row, label) in enumerate(zip(
                _feature_rows(init_labels, 0.5, "init"), init_labels))]
        for spec in self.fixture.get("events") or []:
            event_id = str(spec["event_id"])
            labels = make_labels(int(spec["n_samples"]),
                                 "labels:" + event_id)
            self.labels_by_event[event_id] = labels
            self.availability[event_id] = str(spec.get("feedback", "normal"))
            if spec.get("delay_arrivals"):
                self.delayed_until[event_id] = int(spec["delay_arrivals"])
            gate_pass = float(spec.get("gate_pass_quality", 0.5))
            candidate_delta = float(spec.get("candidate_delta", 0.35))
            self.events.append({
                "event_id": event_id,
                "unit_id": str(spec.get("unit_id") or "unit-" + event_id),
                "arrival_order": int(spec.get("order") or len(self.events) + 1),
                "role": str(spec.get("role") or "dev_stream"),
                "meta": {"quality": gate_pass,
                         "candidate_delta": candidate_delta,
                         "labels": labels,
                         "n_samples": len(labels)},
            })

    # -- EventSource 协议 ---------------------------------------------
    def list_events(self) -> List[Dict[str, Any]]:
        with self.audit_log.use_phase("startup"):
            self.audit_log.mark(unit_id="__manifest__",
                                operation="list_events", opened=False)
        return [{"event_id": event["event_id"],
                 "unit_id": event["unit_id"],
                 "arrival_order": event["arrival_order"],
                 "role": event["role"],
                 "meta": {"synthetic": True}} for event in self.events]

    def enter_recovery(self) -> None:
        self._recovery_mode = True

    def _phase(self) -> str:
        return "recovery" if self._recovery_mode else "load"

    def feedback_availability(self, event_id: str,
                              dev_arrivals: int = 0) -> str:
        self.current_arrivals = int(dev_arrivals)
        mode = self.availability.get(event_id, "normal")
        if mode == "delayed":
            if dev_arrivals >= int(self.delayed_until.get(event_id, 10 ** 9)):
                return "AVAILABLE"
            return "DELAYED"
        if mode == "absent":
            return "ABSENT"
        return "AVAILABLE"

    def begin_event(self, event_id: str) -> Dict[str, Any]:
        event = self._event(event_id)
        labels = list(event["meta"]["labels"])
        quality = float(event["meta"]["quality"])
        candidate_delta = float(event["meta"].get("candidate_delta", 0.0))
        features = _feature_rows(labels, quality,
                                 "features:" + event_id, candidate_delta)
        sample_ids = tuple("{}#s{:04d}".format(event_id, index)
                           for index in range(len(labels)))
        payload = {
            "event_id": event_id, "unit_id": event["unit_id"],
            "arrival_order": int(event["arrival_order"]),
            "role": event["role"], "sample_ids": sample_ids,
            "features": tuple(tuple(row) for row in features),
            "labels": labels, "file_sha256": _digest_json({
                "event_id": event_id, "n": len(labels)}),
            "path": "memory://{}".format(event_id),
            "phase": "features_only", "parsed_label": False,
            "recovery": self._recovery_mode,
            "n_samples": len(labels),
            "fit_eligible_from_round": int(event["arrival_order"]),
        }
        with self.audit_log.use_phase(self._phase()):
            self.audit_log.mark(unit_id=event["unit_id"],
                                operation="open_features_only", opened=True,
                                parsed_label=False,
                                file_sha256=payload["file_sha256"],
                                path=payload["path"])
        self._payloads[event_id] = payload
        return dict(payload)

    def read_feedback(self, event_id: str,
                      seal_record: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._payloads.get(event_id)
        if payload is None:
            payload = self.begin_event(event_id)
        verify_payload = {"sample_ids": list(payload["sample_ids"]),
                          "features": [list(row) for row in
                                       payload["features"]]}
        verified = ds_mod._verify_seal(event_id, verify_payload, seal_record)
        availability = self.feedback_availability(
            event_id, int(getattr(self, "current_arrivals", 0)))
        if availability == "ABSENT":
            raise ds_mod.FeedbackAccessDenied(
                "FEEDBACK_ABSENT", "合成夹具：反馈缺失")
        if availability == "DELAYED":
            raise ds_mod.FeedbackAccessDenied(
                "FEEDBACK_DELAYED", "合成夹具：反馈延迟")
        labels = [float(value) for value in payload["labels"]]
        with self.audit_log.use_phase(self._phase()):
            self.audit_log.mark(unit_id=payload["unit_id"],
                                operation="open_labels_after_seal", opened=True,
                                parsed_label=True,
                                file_sha256=payload["file_sha256"],
                                path=payload["path"])
        return {"kind": "LABELS", "labels": tuple(labels),
                "label_sha256": _digest_json(labels),
                "released_after_seal": True,
                "training_use": "allowed_after_round_rule",
                "feedback_mode": "normal", "seal": verified,
                "file_sha256": payload["file_sha256"],
                "evidence_class": "SYNTHETIC_ONLY"}

    def load_init_fit(self) -> Dict[str, Any]:
        with self.audit_log.use_phase("load"):
            self.audit_log.mark(unit_id="init", operation="open_init_fit",
                                opened=False, parsed_label=True,
                                file_sha256=_digest_json(self.init_fit),
                                path="memory://init")
        return {"init_fit": [dict(row) for row in self.init_fit],
                "validation": [], "old_domain_audit": [],
                "units": ["init"], "n_samples": len(self.init_fit),
                "unit_file_sha256": {}}

    def audit(self) -> Dict[str, Any]:
        return self.audit_log.to_json(extra={"synthetic": True,
                                             "source_kind": self.kind})

    def close(self) -> Dict[str, Any]:
        return {"audit": self.audit()}

    def _event(self, event_id: str) -> Dict[str, Any]:
        for event in self.events:
            if event["event_id"] == event_id:
                return event
        raise ds_mod.EventSourceError("UNKNOWN_EVENT",
                                      "未知事件 {}".format(event_id))


class SyntheticDriver:
    """合成分类驱动：只验证流程语义（非模型效果证据）。"""

    task_key = "A"
    task_type = "classification"
    unit_label = "batch"
    metric_primary = "macro_f1_fixed6"
    support_unit = "batch"

    def __init__(self, *, config: Mapping[str, Any],
                 baseline_root: Any = None) -> None:
        self.config = dict(config)
        self.fail_train = bool(config.get("synthetic_fail_train"))
        self.train_calls = 0

    def build_source(self, *, config: Mapping[str, Any], data_root: Any,
                     baseline_root: Any) -> Any:
        raise NotImplementedError("合成夹具由调用方直接注入 source")

    def initial_arms(self, *, config: Mapping[str, Any], baseline_root: Any,
                     out_dir: Any) -> Dict[str, ArmModel]:
        out_dir = Path(out_dir)
        arms: Dict[str, ArmModel] = {}
        for arm_id in ("E0", "E2"):
            target = out_dir / arm_id / "artifact.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            data = _digest_json({"policy": "accuracy=input_quality",
                                 "arm": "shared"}).encode("utf-8")
            target.write_bytes(data)
            sha = _sha256_bytes(data)
            arms[arm_id] = ArmModel(
                arm_id=arm_id, artifact_path=str(target), sha256=sha,
                digests={"synthetic": True},
                meta={"kind": "synthetic", "steps": 0, "epochs": 0,
                      "role": "incumbent"})
        return arms

    def load_model(self, model: ArmModel) -> Any:
        return {"path": model.artifact_path,
                "role": model.meta.get("role", "incumbent")}

    def _predict(self, features: Sequence[Sequence[float]],
                 accuracy: float, *, candidate: bool = False) -> List[int]:
        predicted: List[int] = []
        for row in features:
            label = int(round(float(row[0])))
            u = float(row[1])
            static_accuracy = float(row[2]) if len(row) > 2 else accuracy
            row_accuracy = static_accuracy
            if candidate and len(row) > 3:
                row_accuracy = static_accuracy + float(row[3])
            row_accuracy = max(0.0, min(1.0, row_accuracy))
            predicted.append(label if u < row_accuracy
                             else (label % N_CLASSES) + 1)
        return predicted

    def predict(self, *, model: ArmModel, features: Sequence[Sequence[float]],
                sample_ids: Sequence[str], scratch_dir: Any) -> ArmPrediction:
        candidate = model.meta.get("role") == "candidate"
        values = self._predict(features, 0.55, candidate=candidate)
        return ArmPrediction(task_type="classification", values=values,
                             unit="class",
                             extra={"sample_ids": [str(item)
                                                   for item in sample_ids]})

    def train_candidate(self, *, base: ArmModel,
                        fit_samples: Sequence[FitSample],
                        preset: Mapping[str, Any], out_dir: Any,
                        candidate_id: str, round_index: int
                        ) -> CandidateArtifact:
        self.train_calls += 1
        if self.fail_train and self.train_calls == 1:
            raise RuntimeError("SYNTHETIC_CANDIDATE_FAILURE")
        target = Path(out_dir) / candidate_id / "artifact.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        data = _digest_json({"policy": "accuracy=0.85",
                             "candidate": candidate_id}).encode("utf-8")
        target.write_bytes(data)
        sha = _sha256_bytes(data + b"|candidate")
        return CandidateArtifact(
            candidate_id=candidate_id, artifact_path=str(target), sha256=sha,
            steps=len(fit_samples),
            digests={"synthetic": True},
            fit_summary={"n_fit_samples": len(fit_samples)},
            meta={"steps": len(fit_samples), "epochs": 1,
                  "role": "candidate"})

    def artifact_from_candidate(self, candidate: CandidateArtifact) -> ArmModel:
        return ArmModel(arm_id=candidate.candidate_id,
                        artifact_path=candidate.artifact_path,
                        sha256=candidate.sha256,
                        digests=dict(candidate.digests),
                        meta=dict(candidate.meta))

    def score(self, *, prediction: ArmPrediction,
              labels: Sequence[float], set_name: str) -> Dict[str, Any]:
        truth = [int(value) for value in labels]
        predicted = [int(value) for value in prediction.values]
        n = len(truth)
        correct = sum(1 for a, b in zip(truth, predicted) if a == b)
        per_class = []
        for label in range(1, N_CLASSES + 1):
            tp = sum(1 for a, b in zip(truth, predicted) if a == label and b == label)
            fp = sum(1 for a, b in zip(truth, predicted) if a != label and b == label)
            fn = sum(1 for a, b in zip(truth, predicted) if a == label and b != label)
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if precision + recall else 0.0)
            per_class.append({"label": label, "f1": f1, "recall": recall,
                              "precision": precision})
        macro = sum(item["f1"] for item in per_class) / N_CLASSES
        accuracy = correct / n if n else 0.0
        return {"n_samples": n, "accuracy": accuracy,
                "macro_f1_fixed6": macro,
                "classes": {str(item["label"]): item for item in per_class},
                "display": {"primary": macro, "metric": "macro_f1_fixed6",
                            "support": n, "accuracy": accuracy}}

    def support(self, *, metrics: Mapping[str, Any]) -> Dict[str, Any]:
        n = int((metrics.get("display") or {}).get("support")
                or metrics.get("n_samples") or 0)
        return {"n": n, "units": 1, "unit_kind": "batch", "n_samples": n}

    def gate(self, *, candidate: Mapping[str, Any],
             incumbent: Mapping[str, Any], static: Mapping[str, Any],
             support: Mapping[str, Any],
             gate_rule: Mapping[str, Any]) -> GateVerdict:
        cand = float((candidate.get("display") or {}).get("primary") or 0.0)
        inc = float((incumbent.get("display") or {}).get("primary") or 0.0)
        delta = cand - inc
        detail = {"candidate_macro_f1": cand, "incumbent_macro_f1": inc,
                  "delta": delta, "support": support}
        if float(support.get("n") or 0) < int(gate_rule.get("min_support", 50)):
            return GateVerdict(decision="DEFER",
                               reason_code="GATE_SUPPORT_INSUFFICIENT",
                               detail=detail)
        if delta >= float(gate_rule.get("min_delta_macro_f1", 0.10)):
            return GateVerdict(decision="PASS", reason_code="GATE_PASS",
                               detail=detail)
        return GateVerdict(decision="REJECT",
                           reason_code="GATE_NO_MATERIAL_IMPROVEMENT",
                           detail=detail)

    def trigger(self, *, event: StreamEvent,
                arm_metrics: Mapping[str, Any],
                static_metrics: Mapping[str, Any],
                history: Sequence[Mapping[str, Any]],
                trigger_rule: Mapping[str, Any]) -> DecisionRecord:
        scored = len([item for item in history if item.get("judgeable")])
        if scored <= 1 and bool(trigger_rule.get("explore_first_event", True)):
            return DecisionRecord(
                decision="TRAIN", source="RULE",
                reason="合成夹具：首个已评分事件后训练 1 个候选做前向门控",
                preset_id=((self.config.get("fit_rule") or {}).get("presets")
                           or [{}])[0].get("preset_id"),
                reason_code="EXPLORATION_BUDGET")
        return DecisionRecord(decision="KEEP", source="RULE",
                              reason="合成夹具：无进一步触发",
                              reason_code="NO_TRIGGER")

    def monitor(self, *, arm: Mapping[str, Any],
                event_metrics: Mapping[str, Any],
                reference: Optional[Mapping[str, Any]],
                monitoring_rule: Mapping[str, Any]) -> Dict[str, Any]:
        display = dict(event_metrics.get("display") or {})
        static = dict((reference or {}).get("static_current") or {})
        static_display = dict(static.get("display") or {})
        alerts: List[Dict[str, Any]] = []
        if display.get("primary") is not None and \
                static_display.get("primary") is not None and \
                float(display["primary"]) < float(static_display["primary"]) - 0.02:
            alerts.append({"metric": "macro_f1_below_static",
                           "value": float(static_display["primary"]) -
                           float(display["primary"]), "threshold": 0.02,
                           "op": ">"})
        return {"verdict": "ALERT" if alerts else "OK", "alerts": alerts,
                "detail": {"macro_f1": display.get("primary"),
                           "static_macro_f1": static_display.get("primary")}}

    def rollback_reference(self, *, event_metrics: Mapping[str, Any],
                           static_metrics: Mapping[str, Any],
                           previous_stable: Optional[Mapping[str, Any]]
                           ) -> Dict[str, Any]:
        display = dict(event_metrics.get("display") or {})
        static_display = dict(static_metrics.get("display") or {})
        macro = display.get("primary")
        static_macro = static_display.get("primary")
        if macro is None or static_macro is None:
            return {"trigger": False, "conditions": {}}
        trigger = float(macro) < float(static_macro) - 0.02
        return {"trigger": trigger,
                "conditions": {"macro_f1": float(macro),
                               "static_macro_f1": float(static_macro)}}

    def build_fit_samples(self, *, init_fit: Mapping[str, Any],
                          released: Mapping[str, Mapping[str, Any]],
                          fit_rule: Mapping[str, Any]) -> List[FitSample]:
        payload_path = init_fit.get("payload_path")
        samples: List[FitSample] = []
        if payload_path and Path(payload_path).is_file():
            import json

            payload = json.loads(Path(payload_path).read_text(
                encoding="utf-8"))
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
        return samples

    def diagnose(self, *, event: StreamEvent, metrics: Mapping[str, Any],
                 history: Sequence[Mapping[str, Any]],
                 features_digest: Mapping[str, Any],
                 features: Optional[Sequence[Sequence[float]]] = None
                 ) -> Dict[str, Any]:
        scores = dict(metrics or {})
        e0 = dict(scores.get("E0") or {})
        e2 = dict(scores.get("E2") or {})
        evidence_ids = ["ev-{}-perf.macro_f1".format(event.event_id),
                        "ev-{}-perf.accuracy".format(event.event_id)]
        return {"schema": "zxe-live-diagnosis-synthetic/1.0",
                "task_key": self.task_key, "event_id": event.event_id,
                "evidence_ids": evidence_ids,
                "performance": {
                    "macro_f1": (e2.get("display") or {}).get("primary"),
                    "static_macro_f1": (e0.get("display") or {}).get("primary")},
                "history_summary": {"n_events": len(history)},
                "data_quality": {"synthetic": True}}

    def aggregate(self, *, per_event: Sequence[Mapping[str, Any]],
                  baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        rows = [item for item in per_event
                if item.get("judgeable") and (item.get("scores") or {})]
        e0 = [float(item["scores"]["E0"]["macro_f1_fixed6"]) for item in rows]
        e2 = [float(item["scores"]["E2"]["macro_f1_fixed6"]) for item in rows]
        deltas = [b - a for a, b in zip(e0, e2)]
        return {"n_events": len(rows),
                "E0_mean": sum(e0) / len(e0) if e0 else None,
                "E2_mean": sum(e2) / len(e2) if e2 else None,
                "mean_delta": sum(deltas) / len(deltas) if deltas else None,
                "worst_delta": min(deltas) if deltas else None,
                "n_improved_0.02": len([d for d in deltas if d >= 0.02])}

    def verdict(self, *, per_event: Sequence[Mapping[str, Any]],
                aggregation: Mapping[str, Any],
                baseline_claim: Mapping[str, Any]) -> Dict[str, Any]:
        agg = dict(aggregation or {})
        mean = agg.get("mean_delta")
        if agg.get("n_events", 0) == 0 or mean is None:
            return {"status": "INSUFFICIENT", "detail": dict(agg)}
        if float(mean) >= 0.02 and int(agg.get("n_improved_0.02") or 0) >= 1:
            return {"status": "IMPROVE", "detail": dict(agg)}
        if float(mean) >= -0.005:
            return {"status": "MAINTAIN", "detail": dict(agg)}
        return {"status": "REGRESS", "detail": dict(agg)}


def synthetic_config(*, rollback: bool = False, fail_train: bool = False,
                     duplicate_receipts: bool = False,
                     delayed_event: Optional[str] = None,
                     absent_event: Optional[str] = None,
                     n_events: int = 5) -> Dict[str, Any]:
    """构造合成漂移流配置：事件2门控PASS→事件3生效；可选事件3告警→事件4回滚。"""

    events: List[Dict[str, Any]] = []
    for index in range(n_events):
        event_id = "syn-dev-{:02d}".format(index + 1)
        quality = 0.55
        candidate_delta = 0.35
        if rollback and index == 2:
            candidate_delta = -0.45  # 晋升后候选表现崩坏 → 触发回滚
        event: Dict[str, Any] = {
            "event_id": event_id,
            "unit_id": "syn-unit-{:02d}".format(index + 1),
            "order": index + 1,
            "n_samples": 160,
            "gate_pass_quality": quality,
            "candidate_delta": candidate_delta,
        }
        if delayed_event == event_id:
            event["feedback"] = "delayed"
            event["delay_arrivals"] = 3
        if absent_event == event_id:
            event["feedback"] = "absent"
        events.append(event)
    return {
        "schema": "zxe-drift-stream-config/1.0",
        "config_id": "synthetic-fault-r1",
        "task_key": "A",
        "evidence_class": "SYNTHETIC_ONLY",
        "evidence_scope": "FAULT_RECOVERY_ONLY",
        "description": "统一 live 执行器合成故障流：两阶段读取/封存核验/延迟缺失反馈/重复/候选失败/晋升/回滚/恢复",
        "preregistered": True,
        "source": {"kind": "synthetic_fixture"},
        "synthetic": {"fixture": "fault-suite", "rollback": rollback,
                      "fail_train": fail_train},
        "baseline_claim": {"improve": {"min_mean_delta": 0.02},
                           "maintain": {"min_mean_delta": -0.005}},
        "budget": {"max_total_candidates": 2, "max_promotions": 1,
                   "max_rollbacks": 1, "max_qwen_calls": 0,
                   "max_qwen_tokens": 0},
        "trigger_rule": {"min_scored_events_before_train": 1,
                         "explore_first_event": True},
        "gate_rule": {"min_support": 50, "min_delta_macro_f1": 0.10},
        "monitoring": {"min_support": 50},
        "rollback_rule": {"max_rollbacks": 1},
        "fit_rule": {"init_fit_allowed": True,
                     "released_events_allowed": True,
                     "max_samples": 2000,
                     "presets": [{"preset_id": "synthetic-preset",
                                  "epochs": 1}]},
        "decision": {"policy": "rule",
                     "menu_actions": ["KEEP", "TRAIN"],
                     "menu_presets": ["synthetic-preset"]},
        "events": events,
    }


def build_fixture(config: Mapping[str, Any]) -> Dict[str, Any]:
    return {"init_fit_samples": 200,
            "events": list(config.get("events") or
                           synthetic_config()["events"])}


def build_synthetic_pair(*, config: Mapping[str, Any],
                         rollback: bool = False,
                         fail_train: bool = False
                         ) -> tuple[SyntheticDriver, SyntheticEventSource]:
    fixture = build_fixture(config)
    source = SyntheticEventSource(fixture)
    driver = SyntheticDriver(config={**dict(config),
                                     "synthetic_fail_train": fail_train})
    return driver, source
