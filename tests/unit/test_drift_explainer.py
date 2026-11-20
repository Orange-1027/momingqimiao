# -*- coding: utf-8 -*-
"""T9 漂移归因证据解释器测试（离线、零网络、不依赖真实数据）。

覆盖：
- 解释契约/白名单配置一致性；
- T8 diagnosis 契约（含旧名兼容）与 metrics 三口径归一化；
- 白名单证据包（F10：labels/per_sample/raw_features 等移除；无标签时抑制性能证据）；
- explanation schema / 语义 / 证据可见性 / 动作许可校验矩阵；
- 四场景 + 负向/边界场景端到端（MockProvider）与规则回落；
- 解释器不执行/不晋升；确定性重放；零网络；
- 运行入口（--allow-missing-t8）端到端产物；
- T8 真实 diagnosis 存在时的 batch5→6 真实解释链（不存在则跳过）。
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from zhixun_engine.adapters.llm.mock_provider import MockProvider  # noqa: E402
from zhixun_engine.harness.authority import canonical_json  # noqa: E402
from zhixun_engine.harness.decision_policy import (  # noqa: E402
    DecisionAuditLog,
    EvidenceWhitelist,
    MenuRegistry,
)
from zhixun_engine.harness import drift_explainer as de  # noqa: E402
from scripts import run_drift_explainer_demo as runner  # noqa: E402

BUNDLE = de.load_explanation_bundle(REPO)
T8_ROOT = REPO / "outputs" / "experiments" / "d2-diagnosis"


def _context(**overrides):
    context = de.build_synthetic_context()
    context.update(overrides)
    return context


def _record_for(variant: str, mock: str, context=None,
                evidence_class: str = "SYNTHETIC_ONLY") -> dict:
    diagnosis = de.build_synthetic_diagnosis(variant)
    provider = MockProvider(scenarios=[mock])
    explainer = de.DriftExplainer(
        BUNDLE, provider, run_id="test-run",
        audit_log=DecisionAuditLog(None, run_id="test-run"),
        evidence_class=evidence_class)
    return explainer.explain(diagnosis, scenario_id="test", context=context)


def _semantic_codes(record: dict):
    return [item.get("code") for item in
            ((record.get("validation") or {}).get("semantics") or {}).get(
                "errors") or []]


class TestExplanationConfig(unittest.TestCase):
    def test_bundle_checks_pass(self) -> None:
        checks = de.validate_explanation_bundle(BUNDLE)
        failed = [item["check_id"] for item in checks if not item["ok"]]
        self.assertEqual(failed, [], "解释契约检查失败: {}".format(failed))

    def test_no_credentials(self) -> None:
        self.assertEqual(de.find_credentials(BUNDLE.raw_texts), [])

    def test_frozen_metric_names(self) -> None:
        frozen = BUNDLE.config.get("metric_names_frozen") or {}
        for key in ("support_share_c4", "precision_c4", "false_alarm_rate_c4"):
            self.assertIn(key, frozen)
        rules = {item["token"]: item["required_alias"] for item in
                 BUNDLE.config.get("metric_naming_rules") or []}
        self.assertEqual(rules["占比"], "support_share_c4")
        self.assertEqual(rules["精确率"], "precision_c4")
        self.assertEqual(rules["误报率"], "false_alarm_rate_c4")
        action_policy = BUNDLE.config.get("action_policy") or {}
        self.assertEqual(action_policy.get("allowed_actions"),
                         ["KEEP", "UPDATE", "ROLLBACK"])
        self.assertTrue(action_policy.get("no_promotion"))
        self.assertIn("DEFER", str(action_policy.get("manual_gate_values_note")))

    def test_t8_interface_configured(self) -> None:
        t8 = BUNDLE.config.get("t8_interface") or {}
        self.assertIn("gas.batch5", t8.get("target_batches") or [])
        self.assertEqual(t8.get("evidence_class_default"), "A_SIMULATED")


class TestDiagnosisContract(unittest.TestCase):
    def test_new_contract_accepted(self) -> None:
        diagnosis = de.build_synthetic_diagnosis("degraded_labels")
        validated = de.validate_diagnosis_contract(diagnosis)
        self.assertEqual(validated["legacy_used"], [])

    def test_legacy_names_still_accepted(self) -> None:
        diagnosis = de.build_synthetic_diagnosis("degraded_labels")
        legacy = dict(diagnosis)
        legacy["data_quality"] = legacy.pop("quality")
        legacy["input_drift"] = legacy.pop("input")
        validated = de.validate_diagnosis_contract(legacy)
        self.assertIn("data_quality", validated["legacy_used"])

    def test_missing_fields_rejected(self) -> None:
        with self.assertRaises(de.ExplanationError) as ctx:
            de.validate_diagnosis_contract({"schema": de.DIAGNOSIS_SCHEMA_ID})
        self.assertEqual(ctx.exception.code, de.CODE_INVALID_DIAGNOSIS)
        self.assertIn("DIAGNOSIS_MISSING_FIELDS",
                      json.dumps(ctx.exception.detail, ensure_ascii=False))

    def test_metric_normalisation_legacy_keys(self) -> None:
        metrics, notes = de.normalise_performance({
            "status": "DEGRADED", "scored": True, "support_total": 2300,
            "class4_precision": 0.0559, "class4_false_alarm_rate": 0.1783,
            "class1_recall": 0.9091, "macro_f1": 0.2664,
            "support_c4": 29,
            "per_class": {"4": {"support": 29, "recall": 0.0,
                                "precision": 0.0559}},
        }, [], 2300)
        self.assertTrue(metrics["scored"])
        self.assertAlmostEqual(metrics["precision_c4"], 0.0559)
        self.assertAlmostEqual(metrics["false_alarm_rate_c4"], 0.1783)
        self.assertAlmostEqual(metrics["support_share_c4"], 29 / 2300, places=5)
        self.assertIn("per_class", metrics)

    def test_unlabeled_metrics_hide_label_values(self) -> None:
        metrics, _ = de.normalise_performance(
            {"status": "INSUFFICIENT", "scored": False,
             "support_total": 197, "precision_c4": 0.95}, ["LABEL_UNAVAILABLE"])
        self.assertFalse(metrics["scored"])
        self.assertEqual(set(metrics.keys()), {"scored", "support_total"})


class TestEvidencePack(unittest.TestCase):
    def setUp(self) -> None:
        self.builder = de.DiagnosisEvidenceBuilder(BUNDLE)
        self.whitelist = EvidenceWhitelist(BUNDLE.decision_bundle.whitelist)

    def test_pack_passes_schema_and_has_metrics(self) -> None:
        pack, visible, report = self.builder.build(
            de.build_synthetic_diagnosis("degraded_labels"),
            context=de.build_synthetic_context())
        self.assertTrue(report["scored"])
        self.assertGreaterEqual(len(visible), 4)
        self.assertAlmostEqual(pack["metrics"]["precision_c4"], 0.0559)
        self.assertEqual(pack["metrics"]["support_share_c4"],
                         round(29 / 2300, 6))
        self.assertTrue(pack["metrics"]["misclassification"])
        self.assertFalse(report["forbidden_removed"])

    def test_forbidden_fields_removed(self) -> None:
        diagnosis = de.build_synthetic_diagnosis("degraded_labels")
        diagnosis["labels"] = [1, 2, 3]
        diagnosis["per_sample"] = [{"id": "s1", "label": 4}]
        pack, _, report = self.builder.build(
            diagnosis, context=de.build_synthetic_context())
        self.assertIn("$.labels", report["forbidden_removed"])
        self.assertIn("$.per_sample", report["forbidden_removed"])
        text = canonical_json(pack)
        self.assertNotIn('"labels"', text)
        self.assertNotIn("per_sample", text)

    def test_unlabeled_pack_suppresses_performance_evidence(self) -> None:
        pack, visible, report = self.builder.build(
            de.build_synthetic_diagnosis("unlabeled"),
            context=de.build_synthetic_context())
        self.assertFalse(pack["metrics"]["scored"])
        self.assertGreaterEqual(report["suppressed_evidence"], 1)
        kinds = [str((pack["evidence_index"].get(item) or {}).get("kind"))
                 for item in visible]
        self.assertFalse(any(kind.startswith("perf") for kind in kinds))
        self.assertTrue(pack["flags"])

    def test_quality_fail_pack_marks_quality(self) -> None:
        pack, _, _ = self.builder.build(
            de.build_synthetic_diagnosis("quality_fail"),
            context=de.build_synthetic_context())
        self.assertTrue(pack["quality"]["quality_failed"])

    def test_history_evidence_allowed(self) -> None:
        batch5 = de.build_synthetic_diagnosis("degraded_labels", unit="gas.batch5",
                                              event_id="gas-mlp-dev-03",
                                              arrival_order=3)
        history = dict(batch5["evidence_registry"])
        pack, visible, _ = self.builder.build(
            de.build_synthetic_diagnosis("degraded_labels"),
            context=de.build_synthetic_context(), history_evidence=history)
        visible_history = set(history) & set(visible)
        self.assertTrue(visible_history, "历史证据至少应有一部分进入可见集合")
        self.assertLessEqual(len(visible_history), 4,
                             "历史证据数量受 max_history_evidence 限制")
        for evidence_id in visible_history:
            self.assertIn(evidence_id, pack["evidence_index"])


class TestExplanationValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.builder = de.DiagnosisEvidenceBuilder(BUNDLE)
        cls.menu = MenuRegistry(BUNDLE.decision_bundle.menu)
        cls.schema_validator = de.JsonSchemaValidator(BUNDLE.schema)
        cls.max_bytes = int((BUNDLE.config.get("limits") or {}).get(
            "max_bytes", 12288))

    def _pack(self, variant: str = "degraded_labels") -> dict:
        pack, _, _ = self.builder.build(
            de.build_synthetic_diagnosis(variant),
            context=de.build_synthetic_context())
        return pack

    def _errors(self, explanation: dict, pack: dict) -> list:
        return de.validate_explanation_semantics(
            explanation, pack, self.menu, BUNDLE.config)

    def test_valid_explanation_passes(self) -> None:
        provider = MockProvider(scenarios=["explain_normal_update"])
        response = provider.propose(BUNDLE.system_prompt,
                                    canonical_json(self._pack()))
        explanation, errors = de.parse_explanation(
            response.text, self.schema_validator, self.max_bytes)
        self.assertEqual(errors, [])
        self.assertEqual(self._errors(explanation, self._pack()), [])

    def test_invalid_structure_cases(self) -> None:
        cases = {
            "empty": "",
            "not_json": "not json",
            "defer_action": json.dumps({
                "observed_changes": [], "possible_causes": [],
                "evidence_ids": [], "evidence_gaps": [],
                "suggested_action": {"action": "DEFER", "preset_id": None,
                                     "target": None}}),
            "extra_field": json.dumps({
                "observed_changes": [], "possible_causes": [],
                "evidence_ids": [], "evidence_gaps": [],
                "suggested_action": {"action": "KEEP", "preset_id": None,
                                     "target": None},
                "admin": True}),
            "oversized": json.dumps({
                "observed_changes": [{"change_id": "x",
                                      "channel": "mixed",
                                      "description": "超长" * 5000,
                                      "evidence_ids": []}],
                "possible_causes": [], "evidence_ids": [],
                "evidence_gaps": [],
                "suggested_action": {"action": "KEEP", "preset_id": None,
                                     "target": None}}),
        }
        expected = {
            "empty": "EXPLANATION_EMPTY",
            "not_json": de.CODE_EXPLANATION_NOT_JSON,
            "defer_action": "SCHEMA_ENUM",
            "extra_field": "SCHEMA_UNKNOWN_FIELD",
            "oversized": de.CODE_EXPLANATION_TOO_LARGE,
        }
        for case_id, raw in cases.items():
            with self.subTest(case=case_id):
                _, errors = de.parse_explanation(raw, self.schema_validator,
                                                 self.max_bytes)
                self.assertIn(expected[case_id],
                              [item["code"] for item in errors])

    def test_metric_naming_inconsistent_rejected(self) -> None:
        pack = self._pack()
        explanation = {
            "observed_changes": [{"change_id": "obs-1", "channel": "performance",
                                  "description": "乙醛精确率从 95% 降到 5%（占比）",
                                  "evidence_ids": list(pack["evidence_ids"])[:1]}],
            "possible_causes": [], "evidence_ids": list(pack["evidence_ids"])[:1],
            "evidence_gaps": [{"gap_id": "gap-physical",
                               "description": "物理解释待验证"}],
            "suggested_action": {"action": "KEEP", "preset_id": None,
                                 "target": None},
        }
        codes = [item["code"] for item in self._errors(explanation, pack)]
        self.assertIn(de.CODE_METRIC_NAMING_INCONSISTENT, codes)

    def test_unlabeled_performance_claim_rejected(self) -> None:
        pack = self._pack("unlabeled")
        explanation = {
            "observed_changes": [{"change_id": "obs-1", "channel": "performance",
                                  "description": "乙醛精确率 precision_c4 下降",
                                  "evidence_ids": []}],
            "possible_causes": [], "evidence_ids": [],
            "evidence_gaps": [{"gap_id": "gap-performance-channel",
                               "description": "缺性能通道证据：需获准反馈后评分"}],
            "suggested_action": {"action": "KEEP", "preset_id": None,
                                 "target": None},
        }
        codes = [item["code"] for item in self._errors(explanation, pack)]
        self.assertIn(de.CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS, codes)

    def test_missing_labels_gap_rejected(self) -> None:
        pack = self._pack("unlabeled")
        explanation = {
            "observed_changes": [{"change_id": "obs-1", "channel": "input_drift",
                                  "description": "输入分布偏移（drift_input）",
                                  "evidence_ids": pack["evidence_ids"][:1]}],
            "possible_causes": [], "evidence_ids": pack["evidence_ids"][:1],
            "evidence_gaps": [{"gap_id": "gap-physical",
                               "description": "物理解释待验证"}],
            "suggested_action": {"action": "KEEP", "preset_id": None,
                                 "target": None},
        }
        codes = [item["code"] for item in self._errors(explanation, pack)]
        self.assertIn(de.CODE_MISSING_LABELS_GAP, codes)

    def test_physical_supported_without_data_rejected(self) -> None:
        pack = self._pack()
        eids = list(pack["evidence_ids"])[:2]
        explanation = {
            "observed_changes": [{"change_id": "obs-1", "channel": "input_drift",
                                  "description": "输入分布偏移（drift_input）",
                                  "evidence_ids": eids[:1]}],
            "possible_causes": [{"cause_id": "cause-1",
                                 "description": "传感器老化导致漂移",
                                 "status": "SUPPORTED", "evidence_ids": eids}],
            "evidence_ids": eids,
            "evidence_gaps": [{"gap_id": "gap-physical",
                               "description": "物理解释待验证：缺少温湿度/浓度数据"}],
            "suggested_action": {"action": "KEEP", "preset_id": None,
                                 "target": None},
        }
        codes = [item["code"] for item in self._errors(explanation, pack)]
        self.assertIn(de.CODE_PHYSICAL_CAUSE_UNVERIFIED, codes)

    def test_quality_failure_blocks_update(self) -> None:
        pack = self._pack("quality_fail")
        eids = list(pack["evidence_ids"])[:2]
        explanation = {
            "observed_changes": [{"change_id": "obs-1", "channel": "data_quality",
                                  "description": "数据质量异常（quality）",
                                  "evidence_ids": eids[:1]}],
            "possible_causes": [],
            "evidence_ids": eids,
            "evidence_gaps": [{"gap_id": "gap-performance",
                               "description": "缺性能通道证据：需获准反馈后评分"},
                              {"gap_id": "gap-physical",
                               "description": "物理解释待验证"}],
            "suggested_action": {"action": "UPDATE",
                                 "preset_id": "gas-mlp-head-only-r1",
                                 "target": None},
        }
        codes = [item["code"] for item in self._errors(explanation, pack)]
        self.assertIn(de.CODE_QUALITY_BLOCK_TRAINING, codes)

    def test_action_semantics_rejected(self) -> None:
        pack = self._pack()
        eids = list(pack["evidence_ids"])[:2]
        base_gaps = [{"gap_id": "gap-physical",
                      "description": "物理解释待验证"}]
        cases = {
            "keep_with_target": {
                "action": "KEEP", "preset_id": None,
                "target": "sha256:" + "0" * 64},
            "unknown_preset": {
                "action": "UPDATE", "preset_id": "gas-unregistered-999",
                "target": None},
            "rollback_unverified": {
                "action": "ROLLBACK", "preset_id": None,
                "target": "sha256:" + "1" * 64},
        }
        expected = {
            "keep_with_target": de.CODE_KEEP_WITH_TARGET,
            "unknown_preset": de.CODE_UNKNOWN_PRESET,
            "rollback_unverified": de.CODE_ROLLBACK_TARGET_UNVERIFIED,
        }
        for case_id, action in cases.items():
            with self.subTest(case=case_id):
                explanation = {
                    "observed_changes": [{"change_id": "obs-1",
                                          "channel": "input_drift",
                                          "description": "输入分布偏移（drift_input）",
                                          "evidence_ids": eids[:1]}],
                    "possible_causes": [], "evidence_ids": eids,
                    "evidence_gaps": base_gaps,
                    "suggested_action": action,
                }
                codes = [item["code"] for item in
                         self._errors(explanation, pack)]
                self.assertIn(expected[case_id], codes)

    def test_invalid_evidence_id_rejected(self) -> None:
        pack = self._pack()
        explanation = {
            "observed_changes": [], "possible_causes": [],
            "evidence_ids": ["ev-forged-not-visible"],
            "evidence_gaps": [{"gap_id": "gap-physical",
                               "description": "物理解释待验证"}],
            "suggested_action": {"action": "KEEP", "preset_id": None,
                                 "target": None},
        }
        codes = [item["code"] for item in self._errors(explanation, pack)]
        self.assertIn(de.CODE_INVALID_EVIDENCE, codes)


class TestDriftExplainerScenarios(unittest.TestCase):
    def test_normal_attribution_accepted(self) -> None:
        record = _record_for("degraded_labels", "explain_normal_update",
                             de.build_synthetic_context())
        self.assertEqual(record["source"], "MODEL")
        self.assertEqual(record["reason_code"], de.CODE_OK)
        explanation = record["explanation"]
        self.assertTrue(explanation["observed_changes"])
        self.assertTrue(explanation["possible_causes"])
        self.assertTrue(explanation["evidence_ids"])
        self.assertEqual(explanation["suggested_action"]["action"], "UPDATE")
        self.assertEqual(record["applied_suggested_action"]["action"], "UPDATE")
        self.assertFalse(record["promotion_performed"])
        self.assertFalse(record["execution_performed"])

    def test_invalid_evidence_rejected_and_rule_fallback(self) -> None:
        record = _record_for("degraded_labels", "explain_invalid_evidence",
                             de.build_synthetic_context())
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"], de.CODE_INVALID_EVIDENCE)
        self.assertEqual(record["applied_suggested_action"]["action"], "KEEP")
        self.assertTrue(record["fallback"]["rule_explanation_validation"]["ok"])
        self.assertIn(de.CODE_INVALID_EVIDENCE, _semantic_codes(record))

    def test_feedback_missing_accepted_with_gaps(self) -> None:
        record = _record_for("unlabeled", "explain_unlabeled",
                             de.build_synthetic_context(allow_update=False))
        self.assertEqual(record["source"], "MODEL")
        gaps = [item["description"] for item in
                record["explanation"]["evidence_gaps"]]
        self.assertTrue(any("缺性能通道证据：需获准反馈后评分" in item
                            for item in gaps))
        texts = [item["description"] for bucket in
                 ("observed_changes", "possible_causes")
                 for item in record["explanation"][bucket]]
        for token in ("性能退化", "precision_c4", "macro_f1"):
            self.assertFalse(any(token in text for text in texts), token)
        self.assertEqual(record["explanation"]["suggested_action"]["action"],
                         "KEEP")

    def test_feedback_missing_negative_claim_rejected(self) -> None:
        record = _record_for("unlabeled", "explain_unlabeled_claim",
                             de.build_synthetic_context(allow_update=False))
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"],
                         de.CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS)

    def test_provider_timeout_rule_fallback(self) -> None:
        record = _record_for("degraded_labels", "timeout",
                             de.build_synthetic_context())
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"], de.CODE_PROVIDER_TIMEOUT)
        self.assertEqual(record["provider"]["error"]["code"], "PROVIDER_TIMEOUT")
        self.assertTrue(record["fallback"]["rule_explanation_validation"]["ok"])

    def test_quality_failure_blocks_training(self) -> None:
        record = _record_for("quality_fail", "explain_normal_update",
                             de.build_synthetic_context())
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"],
                         de.CODE_QUALITY_BLOCK_TRAINING)

    def test_update_without_context_rejected(self) -> None:
        record = _record_for("degraded_labels", "explain_normal_update", None)
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"], de.CODE_NO_GATE_CONTEXT)

    def test_update_budget_exhausted_rejected(self) -> None:
        context = de.build_synthetic_context(allow_update=True,
                                             candidates_remaining=0)
        record = _record_for("degraded_labels", "explain_normal_update", context)
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"], de.CODE_BUDGET_EXCEEDED)

    def test_update_trigger_false_rejected(self) -> None:
        context = de.build_synthetic_context(allow_update=False,
                                             candidates_remaining=2)
        record = _record_for("degraded_labels", "explain_normal_update", context)
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["fallback"]["code"], "NO_TRIGGER")

    def test_rule_fallback_uses_frozen_metric_names(self) -> None:
        record = _record_for("unlabeled", "timeout",
                             de.build_synthetic_context(allow_update=False))
        explanation = record["explanation"]
        gaps = [item["description"] for item in explanation["evidence_gaps"]]
        self.assertTrue(any("缺性能通道证据" in item for item in gaps))
        record2 = _record_for("degraded_labels", "timeout",
                              de.build_synthetic_context())
        texts = [item["description"] for bucket in
                 ("observed_changes", "possible_causes")
                 for item in record2["explanation"][bucket]]
        joined = " ".join(texts)
        self.assertIn("support_share_c4", joined)
        self.assertIn("precision_c4", joined)
        self.assertIn("false_alarm_rate_c4", joined)

    def test_deterministic_replay(self) -> None:
        first = _record_for("degraded_labels", "explain_normal_update",
                            de.build_synthetic_context())
        second = _record_for("degraded_labels", "explain_normal_update",
                             de.build_synthetic_context())
        fields = ("reason_code", "source", "explanation",
                  "applied_suggested_action", "model_visible_pack")
        for field in fields:
            self.assertEqual(first.get(field), second.get(field), field)

    def test_zero_network_mock_route(self) -> None:
        diagnosis = de.build_synthetic_diagnosis("degraded_labels")
        provider = MockProvider(scenarios=["explain_normal"])
        explainer = de.DriftExplainer(BUNDLE, provider, run_id="network-test",
                                      evidence_class="SYNTHETIC_ONLY")
        record = explainer.explain(diagnosis, scenario_id="network",
                                   context=de.build_synthetic_context())
        self.assertEqual(record["provider"]["route"], "MOCK_PROVIDER")
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(record["provider"]["usage"]["source"], "MOCK_ESTIMATE")

    def test_audit_record_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "explanations.jsonl"
            diagnosis = de.build_synthetic_diagnosis("degraded_labels")
            provider = MockProvider(scenarios=["explain_normal"])
            explainer = de.DriftExplainer(
                BUNDLE, provider, run_id="audit-test",
                audit_log=DecisionAuditLog(audit_path, run_id="audit-test"))
            record = explainer.explain(diagnosis, scenario_id="audit",
                                       context=de.build_synthetic_context())
            self.assertEqual(len(record["record_sha256"]), 64)
            lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["record_sha256"], record["record_sha256"])


class TestRunnerSynthetic(unittest.TestCase):
    def test_runner_default_ready_with_real_chain(self) -> None:
        """T8 已落地：默认自动发现 T8，真实链应为 READY 且结果/绑定完整。"""
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = runner.main(["--out-root", tmp,
                                    "--run-id", "explain-default-run"])
            self.assertEqual(code, 0, stdout.getvalue())
            run_dir = Path(tmp) / "explain-default-run"
            result = json.loads((run_dir / "result.json").read_text(
                encoding="utf-8"))
            self.assertTrue(result["checks_summary"]["all_passed"])
            self.assertFalse(result["evidence_scope"]["network_used"])
            self.assertFalse(result["evidence_scope"]["real_llm_calls_performed"])
            self.assertEqual(len(result["scenarios"]), 6)
            self.assertEqual(result["real_chain"]["status"], "READY")
            self.assertGreaterEqual(len(result["real_chain"]["results"]), 2)
            self.assertEqual(result["evidence_scope"]["real_t8_inputs"],
                             "A_SIMULATED")
            self.assertTrue(result["determinism"]["all_equal"])
            for item in result["real_chain"]["results"]:
                binding = item["binding"]
                self.assertTrue(binding["t8_run_id"])
                self.assertEqual(len(binding["diagnosis_sha256"]), 64)
                self.assertTrue(binding["evidence_ids"])
            checks = json.loads((run_dir / "checks.json").read_text(
                encoding="utf-8"))
            self.assertTrue(checks["all_passed"])
            self.assertGreaterEqual(len(checks["checks"]), 30)
            audit_lines = (run_dir / "audit" / "explanations.jsonl").read_text(
                encoding="utf-8").strip().splitlines()
            self.assertEqual(len(audit_lines), 8)
            receipts = json.loads((run_dir / "platform" / "receipts.json")
                                  .read_text(encoding="utf-8"))
            self.assertTrue(receipts["mock_receipts"])
            self.assertTrue(all(item["evidence_class"] == "MOCK_PLATFORM"
                                for item in receipts["mock_receipts"]))
            platform_validation = json.loads(
                (run_dir / "platform" / "validation.json").read_text(
                    encoding="utf-8"))
            self.assertTrue(all(item["ok"] and item["mock_evidence"]
                                for item in platform_validation["mock_validations"]))
            for scenario in result["scenarios"]:
                self.assertFalse(scenario["record"]["promotion_performed"])
                self.assertFalse(scenario["record"]["execution_performed"])

    def test_runner_pending_t8_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = runner.main(["--out-root", tmp,
                                    "--run-id", "explain-pending-run",
                                    "--t8-run-dir", str(Path(tmp) / "no-t8"),
                                    "--allow-missing-t8"])
            self.assertEqual(code, 0, stdout.getvalue())
            result = json.loads((Path(tmp) / "explain-pending-run" / "result.json")
                                .read_text(encoding="utf-8"))
            self.assertEqual(result["real_chain"]["status"], "PENDING_T8")
            self.assertTrue(result["checks_summary"]["all_passed"])
            self.assertGreaterEqual(len(result["scenarios"]), 6)

    def test_runner_requires_t8_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = runner.main(["--out-root", tmp,
                                    "--run-id", "missing-t8-run",
                                    "--t8-run-dir", str(Path(tmp) / "absent")])
            self.assertEqual(code, 3)
            self.assertIn("T8_NOT_READY", stdout.getvalue())


@unittest.skipUnless((T8_ROOT.is_dir()
                      and any(T8_ROOT.glob("*/index.json"))),
                     "需要 T8 diagnosis 产物（drift-attrib 产出后执行真实链）")
class TestT8RealChain(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        root = runner.discover_t8_root(REPO)
        assert root is not None
        cls.t8_root = root
        cls.loaded = de.load_t8_batches(root, ("gas.batch5", "gas.batch6"))

    def test_load_t8_batches(self) -> None:
        self.assertIn("gas.batch5", self.loaded["batches"])
        self.assertIn("gas.batch6", self.loaded["batches"])
        for unit in ("gas.batch5", "gas.batch6"):
            batch = self.loaded["batches"][unit]
            self.assertTrue(Path(batch["diagnosis_path"]).is_file())
            self.assertEqual(len(batch["diagnosis_sha256"]), 64)
            self.assertTrue(batch["evidence_registry"])

    def test_batch6_real_explanation(self) -> None:
        batch = self.loaded["batches"]["gas.batch6"]
        diagnosis = batch["diagnosis"]
        evidence_class = str(diagnosis.get("evidence_class") or "A_SIMULATED")
        provider = MockProvider(scenarios=["explain_normal"])
        explainer = de.DriftExplainer(
            BUNDLE, provider, run_id="t8-test",
            audit_log=DecisionAuditLog(None, run_id="t8-test"),
            evidence_class=evidence_class)
        record = explainer.explain(
            diagnosis, scenario_id="t8-batch6", context=de.build_synthetic_context(
                allow_update=False, candidates_remaining=0),
            history_evidence=self.loaded["batches"]["gas.batch5"][
                "evidence_registry"],
            diagnosis_path=str(batch["diagnosis_path"]))
        self.assertEqual(record["evidence_class"], "A_SIMULATED")
        self.assertEqual(record["source"], "MODEL")
        explanation = record["explanation"]
        evidence_ids = explanation["evidence_ids"]
        self.assertTrue(evidence_ids)
        visible = set(record["evidence"]["visible_ids"])
        self.assertTrue(set(evidence_ids).issubset(visible))
        observed = [str(item["description"]) for item in
                    explanation["observed_changes"]]
        causes = [str(item["description"]) for item in
                  explanation["possible_causes"]]
        gaps = [str(item["description"]) for item in
                explanation["evidence_gaps"]]
        joined = " ".join(observed + causes)
        self.assertIn("甲苯", joined)
        self.assertIn("乙醛", joined)
        self.assertTrue(any("物理解释待验证" in text for text in gaps))
        self.assertFalse(record["promotion_performed"])

    def test_runner_with_t8_ready_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = runner.main(["--out-root", tmp,
                                    "--run-id", "explain-t8-run",
                                    "--t8-run-dir", str(self.t8_root)])
            self.assertEqual(code, 0, stdout.getvalue())
            result = json.loads((Path(tmp) / "explain-t8-run" / "result.json")
                                .read_text(encoding="utf-8"))
            self.assertEqual(result["real_chain"]["status"], "READY")
            self.assertGreaterEqual(len(result["real_chain"]["results"]), 1)
            self.assertTrue(result["checks_summary"]["all_passed"])
            self.assertEqual(result["evidence_scope"]["real_t8_inputs"],
                             "A_SIMULATED")


if __name__ == "__main__":
    unittest.main()
