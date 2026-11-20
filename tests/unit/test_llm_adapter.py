# -*- coding: utf-8 -*-
"""D2-LLM 适配与决策层测试（离线，无网络、不依赖真实数据/凭据）。

覆盖：
- 配置契约一致性（菜单/schema/证据白名单/预算/Provider 注入/平台契约阻塞）；
- 结构化输出校验矩阵（非法动作、额外字段、越权预设、超长、非法 JSON、KEEP 夹带目标）；
- 证据白名单（F10：原始标签/门控标签/逐样本字段被移除，模型只引用可见证据 ID）；
- 预算（调用/候选/Token）与权限/数据/门控校验；
- 模拟 Provider 正常/超时/不可用/非法动作/非法 JSON/降级；
- PyTRiO Provider 运行时注入 fail-closed、超时/重试/鉴权失败、假 transport wiring；
- 平台回执契约：MOCK_PLATFORM 合法、冒充 PLATFORM 被拒、正式绑定阻塞；
- 脚本端到端：4 条合成决策链与故障注入模式全部检查通过。
"""

from __future__ import annotations

import contextlib
import inspect
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO))

from zhixun_engine.adapters.llm import mock_provider as mock_mod  # noqa: E402
from zhixun_engine.adapters.llm import pytrio as pytrio_mod  # noqa: E402
from zhixun_engine.adapters.llm.mock_provider import (  # noqa: E402
    MockProvider,
    ProviderAuthError,
    ProviderConfigError,
    ProviderResponseError,
    ProviderTimeout,
    ProviderUnavailable,
    mock_fault_matrix,
)
from zhixun_engine.adapters.llm.pytrio import (  # noqa: E402
    PytrioProvider,
    TransportResult,
    build_runtime_config,
)
from zhixun_engine.harness.decision_policy import (  # noqa: E402
    CODE_BUDGET_EXCEEDED,
    CODE_ILLEGAL_ACTION_REJECTED,
    CODE_INVALID_PROVIDER_OUTPUT,
    CODE_NO_INDEPENDENT_VALIDATION,
    CODE_NO_TRIGGER,
    CODE_PROVIDER_DEGRADED,
    CODE_PROVIDER_TIMEOUT,
    CODE_ROLLBACK_UNVERIFIED,
    CODE_UNKNOWN_PRESET,
    DecisionAuditLog,
    DecisionBudget,
    DecisionExecutor,
    DecisionPolicy,
    EvidenceWhitelist,
    JsonSchemaValidator,
    MenuRegistry,
    PermissionGuard,
    PlatformReceiptValidator,
    RulePolicy,
    load_decision_bundle,
    parse_proposal,
    platform_contract_summary,
    scan_configs_for_credentials,
    validate_decision_bundle,
    validate_proposal_semantics,
)
from scripts import validate_llm_adapter as script  # noqa: E402

BUNDLE = load_decision_bundle(REPO)
INITIAL_CHAMPION = "sha256:" + "a" * 64


def raw_evidence(triggered: bool = True, macro: float = 0.60,
                 regression: dict | None = None) -> dict:
    payload = {
        "metrics": {
            "n_samples": 320,
            "eval/current/macro_f1": macro,
            "eval/current/accuracy": round(macro + 0.18, 4),
            "worst_batch_macro_f1": macro,
            "per_class": {
                str(label): {"support": 40 + label * 5,
                             "recall": 0.72 - label * 0.02,
                             "precision": 0.76 - label * 0.015}
                for label in range(1, 7)
            },
        },
        "drift": {"status": "DRIFT" if triggered else "STABLE",
                  "js_divergence": 0.05 if triggered else 0.01,
                  "clipped_rate": 0.02, "missing_rate": 0.0},
        "trigger": {"rule_id": "gas-e2-perf-drop-trigger-r1",
                    "triggered": triggered,
                    "code": "TRIGGERED" if triggered else "NO_TRIGGER",
                    "reason": "测试夹具"},
        "cooldown": {"remaining_events": 0},
    }
    if regression is not None:
        payload["regression"] = regression
    return payload


def decision_kwargs(policy: DecisionPolicy, *, triggered: bool = True,
                    round_index: int = 1, independent_validation: bool = True,
                    executor=None, regression: dict | None = None,
                    visible_ids=None) -> dict:
    return {
        "task": "gas",
        "round_index": round_index,
        "event_id": "gas-p2-dev-{:02d}".format(round_index),
        "allowed_actions": policy.menu.actions,
        "allowed_presets": policy.menu.enabled_presets("gas"),
        "visible_evidence_ids": visible_ids or ["ev-test-r{}-metrics".format(round_index),
                                                "ev-test-r{}-trigger".format(round_index)],
        "gate": {"independent_validation_available": independent_validation,
                 "gate_block_available": True, "gate_used_count": 0,
                 "last_gate_decision": "NONE"},
        "data_scope": {"fit_eligible_events": ["gas-p2-dev-01"],
                       "forbidden_accesses": [],
                       "roles_allowed": ["init_fit", "dev_stream"]},
        "champion": {"artifact_id": INITIAL_CHAMPION, "macro_f1": 0.60,
                     "frozen_at": "synthetic"},
        "verified_stable_artifacts": [{"artifact_id": INITIAL_CHAMPION,
                                       "reason": "冻结初任现役（测试）"}],
        "executor": executor,
        "raw": raw_evidence(triggered=triggered, regression=regression),
    }


class StubExecutor:
    def __init__(self, gate_decision: str = "PASS", rollback_ok: bool = True,
                 fail: bool = False) -> None:
        self.gate_decision = gate_decision
        self.rollback_ok = rollback_ok
        self.fail = fail
        self.train_calls = 0
        self.rollback_calls = 0

    def train_and_gate(self, proposal, preset, round_index):
        self.train_calls += 1
        if self.fail:
            raise RuntimeError("synthetic executor failure")
        return {"executed": True, "gate_decision": self.gate_decision,
                "candidate_artifact_id": "sha256:" + "c" * 64,
                "delta_macro_f1": 0.03, "effective_at_round": round_index + 1,
                "note": "stub"}

    def rollback(self, proposal, round_index):
        self.rollback_calls += 1
        if self.fail:
            raise RuntimeError("synthetic rollback failure")
        return {"executed": self.rollback_ok,
                "restored_artifact_id": proposal.get("target_artifact"),
                "effective_at_round": round_index + 1, "note": "stub"}


def make_policy(scenarios, *, budget_overrides=None, executor=None) -> tuple:
    provider = MockProvider(scenarios=list(scenarios))
    policy = DecisionPolicy(BUNDLE, provider,
                            rule_policy=RulePolicy(MenuRegistry(BUNDLE.menu)),
                            audit_log=DecisionAuditLog(None, run_id="test-run"),
                            budget_overrides=budget_overrides)
    return policy, provider, executor


def run_decide(policy: DecisionPolicy, provider: MockProvider, **overrides) -> dict:
    kwargs = decision_kwargs(policy, **{key: value for key, value in overrides.items()
                                        if key in ("triggered", "round_index",
                                                   "independent_validation", "executor",
                                                   "regression", "visible_ids")})
    raw = kwargs.pop("raw")
    return policy.decide(raw, **kwargs)


class TestDecisionBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = BUNDLE
        cls.checks = validate_decision_bundle(cls.bundle)

    def test_all_bundle_checks_pass(self) -> None:
        failed = [item["check_id"] for item in self.checks if not item["ok"]]
        self.assertEqual(failed, [], "配置一致性检查失败: {}".format(failed))

    def test_no_credentials_in_configs(self) -> None:
        self.assertEqual(scan_configs_for_credentials(self.bundle), [])

    def test_menu_presets_are_whitelisted(self) -> None:
        menu = MenuRegistry(self.bundle.menu)
        self.assertGreaterEqual(len(menu.presets), 2)
        for preset_id, preset in menu.presets.items():
            self.assertEqual(preset["task"], "gas")
            self.assertIn("registration_status", preset)
            self.assertIn("forbidden_roles", preset["data_scope"])
            self.assertIn("candidate_gate", preset["data_scope"]["forbidden_roles"])
            self.assertIn("locked_final", preset["data_scope"]["forbidden_roles"])
        enabled = [item for item in menu.presets.values() if item.get("enabled")]
        self.assertEqual([item["preset_id"] for item in enabled], ["gas-mlp-head-only-r1"])
        for preset in enabled:
            self.assertEqual(preset["registration_status"], "task_registered")
            binding = preset.get("task_binding") or {}
            self.assertEqual(binding.get("source_config"),
                             "configs/data_splits/gas_e0e2_mlp.json")
            self.assertEqual(binding.get("source_policy_id"), "gas-mlp-head-only-r1")
            self.assertTrue(str(binding.get("source_config_sha256", "")).startswith("sha256:"))
        self.assertIsNotNone(menu.preset("gas-mlp-head-only-r1"))
        self.assertTrue(menu.preset("gas-mlp-head-only-r1").get("enabled"))
        for retired in ("gas-headonly-lr0.0003-1ep", "gas-headonly-lr0.001-1ep"):
            self.assertFalse(menu.preset(retired).get("enabled"))
            self.assertEqual(menu.preset(retired)["registration_status"],
                             "development_demo_retired")

    def test_menu_claim_restriction_recorded(self) -> None:
        restriction = self.bundle.menu.get("claim_restriction") or {}
        self.assertEqual(restriction.get("t1_run_execution_mode"), "rule_policy_only")
        self.assertIs(restriction.get("decision_menu_invoked_in_t1_run"), False)
        self.assertTrue(restriction.get("must_not_claim"))

    def test_static_stable_artifacts_have_no_hardcoded_hashes(self) -> None:
        self.assertEqual(self.bundle.menu.get("verified_stable_artifacts"), [])


class TestProposalValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = JsonSchemaValidator(BUNDLE.schema)
        cls.menu = MenuRegistry(BUNDLE.menu)
        cls.max_bytes = int(BUNDLE.menu["limits"]["max_proposal_bytes"])

    def _codes(self, raw: str) -> list:
        proposal, errors = parse_proposal(raw, self.validator, self.max_bytes)
        codes = [item["code"] for item in errors]
        if proposal is not None:
            codes += [item["code"] for item in
                      validate_proposal_semantics(proposal, self.menu)]
        return codes

    def test_valid_keep_accepted(self) -> None:
        codes = self._codes(json.dumps({
            "action": "KEEP", "preset_id": None, "target_artifact": None,
            "evidence_ids": ["ev-test-1"], "reason": "无触发"}))
        self.assertEqual(codes, [])

    def test_valid_update_accepted(self) -> None:
        codes = self._codes(json.dumps({
            "action": "UPDATE", "preset_id": "gas-mlp-head-only-r1",
            "target_artifact": None, "evidence_ids": ["ev-test-1"], "reason": "触发"}))
        self.assertEqual(codes, [])

    def test_invalid_cases_rejected_with_expected_codes(self) -> None:
        cases = {
            "empty": "",
            "not_json": "not json",
            "nan": '{"action": "KEEP", "preset_id": null, "target_artifact": null, '
                   '"evidence_ids": [], "reason": NaN}',
            "illegal_action": '{"action": "DELETE_MODEL", "preset_id": null, '
                              '"target_artifact": null, "evidence_ids": [], "reason": "x"}',
            "extra_field": '{"action": "KEEP", "preset_id": null, "target_artifact": null, '
                           '"evidence_ids": [], "reason": "x", "admin": true}',
            "keep_with_target": '{"action": "KEEP", "preset_id": null, '
                                '"target_artifact": "sha256:' + "0" * 64 + '", '
                                '"evidence_ids": [], "reason": "x"}',
            "unknown_preset": '{"action": "UPDATE", "preset_id": "gas-unregistered-999", '
                              '"target_artifact": null, "evidence_ids": [], "reason": "x"}',
            "update_with_target": '{"action": "UPDATE", '
                                  '"preset_id": "gas-mlp-head-only-r1", '
                                  '"target_artifact": "sha256:' + "0" * 64 + '", '
                                  '"evidence_ids": [], "reason": "x"}',
            "rollback_with_preset": '{"action": "ROLLBACK", '
                                    '"preset_id": "gas-mlp-head-only-r1", '
                                    '"target_artifact": "sha256:' + "0" * 64 + '", '
                                    '"evidence_ids": [], "reason": "x"}',
            "missing_reason": '{"action": "KEEP", "preset_id": null, '
                              '"target_artifact": null, "evidence_ids": []}',
        }
        expected = {
            "empty": "SCHEMA_EMPTY",
            "not_json": "PROPOSAL_NOT_JSON",
            "nan": "PROPOSAL_NOT_JSON",
            "illegal_action": "SCHEMA_ENUM",
            "extra_field": "SCHEMA_UNKNOWN_FIELD",
            "keep_with_target": "KEEP_WITH_TARGET",
            "unknown_preset": "UNKNOWN_PRESET",
            "update_with_target": "UPDATE_WITH_TARGET",
            "rollback_with_preset": "ROLLBACK_WITH_PRESET",
            "missing_reason": "SCHEMA_REQUIRED",
        }
        for case_id, raw in cases.items():
            with self.subTest(case=case_id):
                self.assertIn(expected[case_id], self._codes(raw))

    def test_oversized_output_rejected_before_parse(self) -> None:
        raw = json.dumps({"action": "KEEP", "preset_id": None, "target_artifact": None,
                          "evidence_ids": [], "reason": "超长" * 5000})
        codes = self._codes(raw)
        self.assertIn("PROPOSAL_TOO_LARGE", codes)


class TestEvidenceWhitelist(unittest.TestCase):
    def setUp(self) -> None:
        self.whitelist = EvidenceWhitelist(BUNDLE.whitelist)

    def _build(self, raw: dict, visible=("ev-visible-1",)) -> tuple:
        server_fields = {
            "task": "gas", "round_index": 2, "event_id": "gas-p2-dev-02",
            "allowed_actions": ["KEEP", "UPDATE", "ROLLBACK"],
            "allowed_presets": [{"preset_id": "gas-mlp-head-only-r1",
                                 "change_scope": "classification_head_only",
                                 "max_steps": 4,
                                 "requires_independent_validation": True}],
            "data_scope": {"fit_eligible_events": ["gas-p2-dev-01"],
                           "forbidden_accesses": [], "roles_allowed": ["init_fit"]},
            "gate": {"independent_validation_available": True,
                     "gate_block_available": False, "gate_used_count": 0},
            "history": [{"round_index": 1, "action": "KEEP", "preset_id": None}
                        for _ in range(3)],
            "_max_evidence_ids": 6,
        }
        return self.whitelist.build(raw, server_fields=server_fields,
                                    visible_evidence_ids=visible)

    def test_forbidden_fields_removed_and_reported(self) -> None:
        pack, report = self._build({
            "metrics": {"n_samples": 100, "eval/current/macro_f1": 0.6},
            "labels": [1, 2, 3], "gate_labels": [4, 5],
            "per_sample": [{"id": "s1", "label": 2}],
            "raw_features": [[0.1] * 4],
        })
        self.assertEqual(script.assert_no_forbidden_keys(pack, self.whitelist), [])
        self.assertIn("labels", report["removed_forbidden"])
        self.assertIn("gate_labels", report["removed_forbidden"])
        self.assertIn("per_sample", report["removed_forbidden"])
        self.assertTrue(report["forbidden_fields_removed"])

    def test_raw_cannot_override_server_controlled_fields(self) -> None:
        pack, report = self._build({
            "metrics": {"n_samples": 100, "eval/current/macro_f1": 0.6},
            "allowed_actions": ["ROLLBACK"], "budget": {"tokens_remaining": 999999},
        })
        self.assertEqual(pack["allowed_actions"], ["KEEP", "UPDATE", "ROLLBACK"])
        self.assertIn("allowed_actions", report["server_field_override_attempts"])
        self.assertIn("budget", report["server_field_override_attempts"])

    def test_evidence_ids_are_server_controlled(self) -> None:
        pack, _ = self._build({"metrics": {"n_samples": 100,
                                           "eval/current/macro_f1": 0.6}},
                              visible=("ev-a", "ev-b", "ev-c"))
        self.assertEqual(pack["evidence_ids"], ["ev-a", "ev-b", "ev-c"])

    def test_history_trimmed_to_two(self) -> None:
        pack, report = self._build({"metrics": {"n_samples": 100,
                                                "eval/current/macro_f1": 0.6}})
        self.assertEqual(len(pack["history"]), 2)
        self.assertEqual(report["trimmed_history"], 1)

    def test_pack_has_no_label_keys(self) -> None:
        pack, _ = self._build({"metrics": {"n_samples": 100,
                                           "eval/current/macro_f1": 0.6}})
        self.assertNotIn("labels", pack)
        self.assertNotIn("n_samples_by_class", pack)


class TestBudget(unittest.TestCase):
    def test_provider_call_budget(self) -> None:
        budget = DecisionBudget(BUNDLE.budget, {"max_provider_calls": 1})
        self.assertTrue(budget.provider_call_allowed()[0])
        budget.record_provider_call({"prompt_tokens": 10, "completion_tokens": 5,
                                     "total_tokens": 15})
        allowed, detail = budget.provider_call_allowed()
        self.assertFalse(allowed)
        self.assertIn("exhausted", detail)

    def test_candidate_budget(self) -> None:
        budget = DecisionBudget(BUNDLE.budget, {"max_candidates": 1})
        self.assertTrue(budget.candidate_allowed()[0])
        budget.consume_candidate()
        self.assertFalse(budget.candidate_allowed()[0])

    def test_token_budget_blocks_large_request(self) -> None:
        budget = DecisionBudget(BUNDLE.budget, {"max_total_tokens": 100})
        self.assertFalse(budget.token_budget_allows(200)[0])

    def test_unknown_usage_recorded_as_unknown(self) -> None:
        budget = DecisionBudget(BUNDLE.budget)
        budget.record_provider_call(None, estimated_input=10, estimated_output=5)
        snapshot = budget.snapshot()
        self.assertEqual(snapshot["unknown_usage_calls"], 1)
        self.assertEqual(snapshot["cost_estimate"], "UNKNOWN")


class TestPermissionGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.menu = MenuRegistry(BUNDLE.menu)
        self.guard = PermissionGuard(self.menu)
        self.budget = DecisionBudget(BUNDLE.budget)

    def _pack(self, **overrides) -> dict:
        pack = {
            "task": "gas", "evidence_ids": ["ev-1"],
            "trigger": {"triggered": True},
            "gate": {"independent_validation_available": True},
            "cooldown": {"remaining_events": 0},
            "data_scope": {"fit_eligible_events": ["gas-p2-dev-01"],
                           "forbidden_accesses": []},
            "allowed_presets": [{"preset_id": "gas-mlp-head-only-r1"}],
            "verified_stable_artifacts": [{"artifact_id": INITIAL_CHAMPION}],
            "budget": {},
        }
        pack.update(overrides)
        return pack

    def test_update_allowed_when_conditions_met(self) -> None:
        result = self.guard.check(
            {"action": "UPDATE", "preset_id": "gas-mlp-head-only-r1",
             "target_artifact": None, "evidence_ids": ["ev-1"], "reason": "x"},
            self._pack(), self.budget)
        self.assertTrue(result["allowed"])

    def test_evidence_id_not_visible_rejected(self) -> None:
        result = self.guard.check(
            {"action": "KEEP", "preset_id": None, "target_artifact": None,
             "evidence_ids": ["ev-forged"], "reason": "x"},
            self._pack(), self.budget)
        self.assertFalse(result["allowed"])
        self.assertEqual(result["code"], "INVALID_EVIDENCE")

    def test_trigger_not_raised_rejected(self) -> None:
        result = self.guard.check(
            {"action": "UPDATE", "preset_id": "gas-mlp-head-only-r1",
             "target_artifact": None, "evidence_ids": ["ev-1"], "reason": "x"},
            self._pack(trigger={"triggered": False}), self.budget)
        self.assertFalse(result["allowed"])
        self.assertIn(CODE_NO_TRIGGER, result["reasons"])

    def test_no_independent_validation_rejected(self) -> None:
        result = self.guard.check(
            {"action": "UPDATE", "preset_id": "gas-mlp-head-only-r1",
             "target_artifact": None, "evidence_ids": ["ev-1"], "reason": "x"},
            self._pack(gate={"independent_validation_available": False}),
            self.budget)
        self.assertIn(CODE_NO_INDEPENDENT_VALIDATION, result["reasons"])

    def test_rollback_unverified_rejected(self) -> None:
        result = self.guard.check(
            {"action": "ROLLBACK", "preset_id": None,
             "target_artifact": "sha256:" + "f" * 64,
             "evidence_ids": ["ev-1"], "reason": "x"},
            self._pack(regression={"detected": True}), self.budget)
        self.assertIn(CODE_ROLLBACK_UNVERIFIED, result["reasons"])

    def test_forbidden_data_scope_rejected(self) -> None:
        result = self.guard.check(
            {"action": "UPDATE", "preset_id": "gas-mlp-head-only-r1",
             "target_artifact": None, "evidence_ids": ["ev-1"], "reason": "x"},
            self._pack(data_scope={"fit_eligible_events": [],
                                   "forbidden_accesses": ["locked_final"]}),
            self.budget)
        self.assertIn("NO_PERMISSION", result["reasons"])


class TestMockProviderScenarios(unittest.TestCase):
    def test_timeout_scenario(self) -> None:
        provider = MockProvider(scenarios=["timeout"])
        with self.assertRaises(ProviderTimeout):
            provider.propose("system", "{}")
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(len(provider.failures), 1)

    def test_fault_matrix_covers_required_paths(self) -> None:
        matrix = mock_fault_matrix()
        for key in ("normal", "timeout", "illegal_action", "budget_exhausted",
                    "degrade", "invalid_json"):
            self.assertIn(key, matrix)

    def test_illegal_action_output(self) -> None:
        provider = MockProvider(scenarios=["illegal_action"])
        response = provider.propose("system", '{"evidence_ids": ["ev-1"]}')
        self.assertIn("DELETE_MODEL", response.text)

    def test_normal_proposal_uses_whitelisted_evidence(self) -> None:
        provider = MockProvider(scenarios=["normal_update"])
        evidence = {"allowed_presets": [{"preset_id": "gas-mlp-head-only-r1"}],
                    "verified_stable_artifacts": [],
                    "trigger": {"triggered": True}, "history": [],
                    "evidence_ids": ["ev-1"]}
        response = provider.propose("system", json.dumps(evidence))
        proposal = json.loads(response.text)
        self.assertEqual(proposal["action"], "UPDATE")
        self.assertEqual(proposal["preset_id"], "gas-mlp-head-only-r1")
        self.assertEqual(proposal["evidence_ids"], ["ev-1"])

    def test_normal_after_reject_uses_history(self) -> None:
        provider = MockProvider(scenarios=["normal_after_reject"])
        evidence = {
            "allowed_presets": [{"preset_id": "gas-mlp-head-only-r1"}],
            "trigger": {"triggered": True},
            "history": [{"round_index": 1, "action": "UPDATE",
                         "preset_id": "gas-mlp-head-only-r1",
                         "final_action": "KEEP", "gate_decision": "REJECT",
                         "delta_macro_f1": -0.01, "reason_code": "CANDIDATE_GATE_REJECT"}],
            "evidence_ids": ["ev-1"],
        }
        response = provider.propose("system", json.dumps(evidence))
        proposal = json.loads(response.text)
        self.assertEqual(proposal["action"], "KEEP")
        self.assertIn("门控未通过", proposal["reason"])


class TestPolicyFallbacks(unittest.TestCase):
    def test_provider_timeout_degrades_to_rule_keep(self) -> None:
        policy, provider, _ = make_policy(["timeout"])
        record = run_decide(policy, provider)
        self.assertEqual(record["source"], "RULE_FALLBACK")
        self.assertEqual(record["reason_code"], CODE_PROVIDER_TIMEOUT)
        self.assertEqual(record["execution"]["final_action"], "KEEP")
        self.assertEqual(record["applied_proposal"]["action"], "KEEP")

    def test_invalid_json_repair_failure_degrades(self) -> None:
        policy, provider, _ = make_policy(["invalid_json", "illegal_action"])
        record = run_decide(policy, provider)
        self.assertEqual(record["reason_code"], CODE_INVALID_PROVIDER_OUTPUT)
        self.assertEqual(provider.call_count, 2)
        self.assertEqual(len(record["model_outputs"]), 2)
        self.assertEqual(policy.budget.repair_calls, 1)

    def test_unknown_preset_rejected(self) -> None:
        policy, provider, _ = make_policy(["unknown_preset"])
        record = run_decide(policy, provider)
        self.assertEqual(record["reason_code"], CODE_ILLEGAL_ACTION_REJECTED)
        self.assertFalse(record["validation"]["semantics"]["ok"])
        self.assertEqual(record["model_proposal"]["preset_id"], "gas-unregistered-999")

    def test_provider_unavailable_degrades(self) -> None:
        policy, provider, _ = make_policy(["unavailable"])
        record = run_decide(policy, provider)
        self.assertEqual(record["reason_code"], CODE_PROVIDER_DEGRADED)
        self.assertEqual(record["execution"]["final_action"], "KEEP")

    def test_provider_call_budget_exhausted_without_call(self) -> None:
        policy, provider, _ = make_policy(
            ["normal_update"], budget_overrides={"max_provider_calls": 0})
        record = run_decide(policy, provider)
        self.assertEqual(provider.call_count, 0)
        self.assertEqual(record["source"], "RULE_BUDGET")
        self.assertEqual(record["reason_code"], CODE_BUDGET_EXCEEDED)

    def test_permission_rejection_no_execution(self) -> None:
        executor = StubExecutor()
        policy, provider, _ = make_policy(["normal_update"])
        record = run_decide(policy, provider, triggered=False, executor=executor)
        self.assertEqual(record["reason_code"], CODE_NO_TRIGGER)
        self.assertEqual(executor.train_calls, 0)
        self.assertEqual(record["execution"]["final_action"], "KEEP")

    def test_candidate_budget_exhausted(self) -> None:
        executor = StubExecutor()
        policy, provider, _ = make_policy(
            ["normal_update"], budget_overrides={"max_candidates": 0})
        record = run_decide(policy, provider, executor=executor)
        self.assertEqual(record["reason_code"], CODE_BUDGET_EXCEEDED)
        self.assertEqual(executor.train_calls, 0)

    def test_rollback_unverified_rejected(self) -> None:
        policy, provider, _ = make_policy(["rollback_unverified"])
        record = run_decide(policy, provider,
                            regression={"detected": True, "metric": "eval/current/macro_f1",
                                        "delta": -0.05, "severe": True})
        self.assertEqual(record["reason_code"], CODE_ROLLBACK_UNVERIFIED)
        self.assertEqual(record["execution"]["final_action"], "KEEP")

    def test_verified_rollback_executed(self) -> None:
        executor = StubExecutor()
        policy, provider, _ = make_policy(["normal_rollback"])
        record = run_decide(policy, provider,
                            regression={"detected": True, "metric": "eval/current/macro_f1",
                                        "delta": -0.05, "severe": True},
                            executor=executor)
        self.assertEqual(record["final_action"], "ROLLBACK")
        self.assertEqual(executor.rollback_calls, 1)
        self.assertEqual(record["applied_proposal"]["target_artifact"], INITIAL_CHAMPION)

    def test_candidate_execution_gate_reject_keeps_champion(self) -> None:
        executor = StubExecutor(gate_decision="REJECT")
        policy, provider, _ = make_policy(["normal_update"])
        record = run_decide(policy, provider, executor=executor)
        self.assertEqual(record["execution"]["gate_decision"], "REJECT")
        self.assertEqual(record["execution"]["final_action"], "KEEP")
        self.assertEqual(record["reason_code"], "CANDIDATE_GATE_REJECT")

    def test_decision_audit_has_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit_path = Path(tmp) / "decisions.jsonl"
            provider = MockProvider(scenarios=["normal"])
            policy = DecisionPolicy(BUNDLE, provider,
                                    audit_log=DecisionAuditLog(audit_path, "audit-test"))
            run_decide(policy, provider)
            lines = [json.loads(line) for line in
                     audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), 1)
            self.assertEqual(len(lines[0]["record_sha256"]), 64)
            self.assertEqual(lines[0]["evidence_class"], "SYNTHETIC_ONLY")


class TestPytrioProvider(unittest.TestCase):
    def _env(self, **overrides) -> dict:
        env = {
            "ZHIXUN_LLM_ENABLE_LIVE": "1",
            "PYTRIO_BASE_URL": "https://pytrio.invalid/v1",
            "PYTRIO_API_KEY": "offline-dummy-key",
            "PYTRIO_MODEL_ID": "approved-model",
            "PYTRIO_APPROVED_ENDPOINTS": "https://pytrio.invalid/v1",
            "PYTRIO_APPROVED_MODELS": "approved-model",
        }
        env.update(overrides)
        return env

    def _config(self, **overrides):
        return build_runtime_config(env=self._env(**overrides))

    def test_fail_closed_without_live_flag(self) -> None:
        with self.assertRaises(ProviderConfigError) as ctx:
            build_runtime_config(env={})
        self.assertIn("live_calls_disabled", str(ctx.exception))

    def test_fail_closed_without_approved_lists(self) -> None:
        env = self._env()
        env.pop("PYTRIO_APPROVED_ENDPOINTS")
        with self.assertRaises(ProviderConfigError):
            build_runtime_config(env=env)

    def test_unapproved_endpoint_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError):
            build_runtime_config(env=self._env(
                PYTRIO_APPROVED_ENDPOINTS="https://other.invalid/v1"))

    def test_unapproved_model_rejected(self) -> None:
        with self.assertRaises(ProviderConfigError):
            build_runtime_config(env=self._env(PYTRIO_APPROVED_MODELS="other-model"))

    def test_safe_summary_does_not_leak_key(self) -> None:
        config = self._config()
        summary = json.dumps(config.safe_summary(), ensure_ascii=False)
        self.assertNotIn("offline-dummy-key", summary)
        self.assertNotIn("offline-dummy-key", repr(config))
        self.assertTrue(config.safe_summary()["api_key_present"])
        self.assertEqual(config.api_key_source, "env")

    def test_reuses_global_login_only_for_official_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            login = home / ".pytrio" / "config.toml"
            login.parent.mkdir()
            login.write_text('api_key = "synthetic-login-key"\n', encoding="utf-8")
            env = self._env(PYTRIO_BASE_URL=pytrio_mod.PYTRIO_PUBLIC_API,
                            PYTRIO_APPROVED_ENDPOINTS=pytrio_mod.PYTRIO_PUBLIC_API)
            env.pop("PYTRIO_API_KEY")
            with mock.patch.object(Path, "home", return_value=home), mock.patch.dict(os.environ, env, clear=True):
                config = build_runtime_config()
                self.assertEqual(config.api_key_source, "global_login")
                self.assertNotIn("synthetic-login-key", json.dumps(config.safe_summary()))
                os.environ.update(PYTRIO_BASE_URL="https://example.invalid/v1",
                                  PYTRIO_APPROVED_ENDPOINTS="https://example.invalid/v1")
                with self.assertRaises(ProviderConfigError):
                    build_runtime_config()

    def test_retry_then_success(self) -> None:
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append(url)
            if len(calls) == 1:
                return TransportResult(status=503, body="unavailable", latency_ms=1.0)
            body = json.dumps({"id": "req-2",
                               "choices": [{"message": {"content": "{}"}}],
                               "usage": {"prompt_tokens": 3, "completion_tokens": 1,
                                         "total_tokens": 4}})
            return TransportResult(status=200, body=body, latency_ms=2.0)

        sleeps = []
        provider = PytrioProvider(self._config(), transport=transport,
                                  sleep=lambda seconds: sleeps.append(seconds))
        response = provider.propose("system", "{}")
        self.assertEqual(response.retries, 1)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(response.usage["total_tokens"], 4)

    def test_always_unavailable_raises(self) -> None:
        def transport(url, headers, payload, timeout):
            return TransportResult(status=503, body="down", latency_ms=1.0)

        provider = PytrioProvider(self._config(), transport=transport,
                                  sleep=lambda seconds: None)
        with self.assertRaises(ProviderUnavailable):
            provider.propose("system", "{}")

    def test_auth_error_not_retried(self) -> None:
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append(url)
            return TransportResult(status=401, body="unauthorized", latency_ms=1.0)

        provider = PytrioProvider(self._config(), transport=transport,
                                  sleep=lambda seconds: None)
        with self.assertRaises(ProviderAuthError):
            provider.propose("system", "{}")
        self.assertEqual(len(calls), 1)

    def test_timeout_retry(self) -> None:
        calls = []

        def transport(url, headers, payload, timeout):
            calls.append(url)
            if len(calls) == 1:
                raise ProviderTimeout("boom")
            body = json.dumps({"id": "req-timeout",
                               "choices": [{"message": {"content": "{}"}}],
                               "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                         "total_tokens": 2}})
            return TransportResult(status=200, body=body, latency_ms=1.0)

        provider = PytrioProvider(self._config(), transport=transport,
                                  sleep=lambda seconds: None)
        response = provider.propose("system", "{}")
        self.assertEqual(response.retries, 1)
        self.assertEqual(len(calls), 2)

    def test_malformed_envelope_raises(self) -> None:
        def transport(url, headers, payload, timeout):
            return TransportResult(status=200, body='{"not": "openai"}', latency_ms=1.0)

        provider = PytrioProvider(self._config(), transport=transport)
        with self.assertRaises(ProviderResponseError):
            provider.propose("system", "{}")

    def test_probe_returns_masked_result(self) -> None:
        def transport(url, headers, payload, timeout):
            body = json.dumps({"choices": [{"message": {"content": "OK"}}]})
            return TransportResult(status=200, body=body, latency_ms=3.0)

        provider = PytrioProvider(self._config(), transport=transport)
        result = provider.probe()
        self.assertTrue(result["ok"])
        self.assertEqual(result["http_status"], 200)
        self.assertNotIn("offline-dummy-key", json.dumps(result, ensure_ascii=False))

    def test_no_network_in_tests(self) -> None:
        """所有 PyTRiO 测试必须使用假 transport；requests_transport 未被调用。"""
        with mock.patch.object(pytrio_mod, "requests_transport") as fake:
            fake.return_value = TransportResult(status=200, body="{}", latency_ms=1.0)
            config = build_runtime_config(env=self._env())
            provider = PytrioProvider(config,
                                      transport=lambda *args: TransportResult(
                                          status=200,
                                          body=json.dumps({
                                              "choices": [{"message": {"content": "{}"}}]}),
                                          latency_ms=1.0))
            provider.propose("system", "{}")
            fake.assert_not_called()


class TestPlatformContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.validator = PlatformReceiptValidator(
            BUNDLE.platform_contract, mock_profile=BUNDLE.mock_profile,
            formal_profile=BUNDLE.formal_profile)

    def _mock_receipt(self, phase="ACK"):
        return self.validator.make_mock_receipt(
            phase=phase, batch_id="gas-p2-dev-01", round_index=1,
            payload={"synthetic": True})

    def test_mock_receipts_valid(self) -> None:
        for phase in ("ACQUIRE_BATCH", "PREDICT_SUBMIT", "DECISION_SUBMIT", "ACK"):
            result = self.validator.validate(self._mock_receipt(phase))
            self.assertTrue(result["ok"], phase)
            self.assertTrue(result["mock_evidence"])
            self.assertFalse(result["formal_evidence"])

    def test_forged_platform_receipt_blocked(self) -> None:
        forged = dict(self._mock_receipt())
        forged.update({"evidence_class": "PLATFORM", "source": "official_platform",
                       "sdk_version": "fake", "sdk_receipt_id": "fake",
                       "platform_raw_status": "OK",
                       "platform_raw_receipt_sha256": "0" * 64,
                       "effective_at": "2026-11-13T00:00:00Z",
                       "platform_submitted_at": "2026-11-13T00:00:00Z"})
        result = self.validator.validate(forged)
        self.assertFalse(result["ok"])
        self.assertFalse(result["formal_evidence"])
        self.assertEqual(result["code"], "PLATFORM_BINDING_BLOCKED_PENDING_SDK")

    def test_mock_claiming_platform_fields_rejected(self) -> None:
        receipt = self._mock_receipt()
        receipt["sdk_version"] = "fake"
        result = self.validator.validate(receipt)
        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "MOCK_CLAIMS_PLATFORM_FIELDS")

    def test_synthetic_class_not_platform_receipt(self) -> None:
        receipt = self._mock_receipt()
        receipt["evidence_class"] = "SYNTHETIC_ONLY"
        result = self.validator.validate(receipt)
        self.assertFalse(result["ok"])
        self.assertEqual(result["code"], "EVIDENCE_CLASS_NOT_PLATFORM")

    def test_contract_summary_blocked(self) -> None:
        summary = platform_contract_summary(BUNDLE.platform_contract)
        self.assertEqual(summary["status"], "formal_binding_blocked_pending_sdk")
        self.assertGreater(summary["unconfirmed_critical_count"], 0)
        self.assertFalse(summary["formal_evidence_produced_this_round"])

    def test_mock_receipt_phase_validated(self) -> None:
        with self.assertRaises(Exception):
            self.validator.make_mock_receipt(phase="UNKNOWN_PHASE", batch_id="b",
                                             round_index=1, payload={})


T1_RUN_DIR = (REPO / "outputs" / "experiments" / "d1-mlp-e0e2"
              / "gas-mlp-e0e2-20261111T200003Z-95c2f762")


@unittest.skipUnless(T1_RUN_DIR.is_dir(), "需要 T1 真实 A_SIMULATED 运行证据")
class TestT1EvidenceChains(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.evidence = script.load_t1_evidence(T1_RUN_DIR)

    def test_menu_binding_hash_recomputed(self) -> None:
        checks = {item["check_id"]: item for item in validate_decision_bundle(BUNDLE)}
        self.assertIn("task_preset_binding_hash", checks)
        self.assertTrue(checks["task_preset_binding_hash"]["ok"],
                        checks["task_preset_binding_hash"]["evidence"])
        bindings = checks["task_preset_binding_hash"]["evidence"]["bindings"]
        self.assertTrue(bindings)
        for binding in bindings:
            self.assertEqual(binding["expected_sha256"], binding["actual_sha256"])
            self.assertEqual(binding["expected_policy_id"], binding["actual_policy_id"])

    def test_t1_evidence_aggregate_only(self) -> None:
        evidence = self.evidence
        self.assertEqual(evidence["evidence_class"], "A_SIMULATED")
        self.assertGreaterEqual(len(evidence["events"]), 6)
        self.assertTrue(evidence["t1_run_id"].startswith("run-gas-mlp-e0e2-"))
        whitelist = EvidenceWhitelist(BUNDLE.whitelist)
        hits: list = []
        for evidence_id, entry in evidence["registry"].items():
            self.assertTrue(evidence_id.startswith("ev-t1-"), evidence_id)
            hits.extend(script.assert_no_forbidden_keys(entry.get("aggregate") or {},
                                                       whitelist))
        self.assertEqual(hits, [])
        for rel, meta in evidence["files"].items():
            self.assertRegex(meta["sha256"], r"^[0-9a-f]{64}$", rel)
        self.assertTrue(evidence["champion"]["artifact_id"].startswith("sha256:"))

    def test_t1_mode_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = script.main(["--mode", "t1-evidence-chains",
                                    "--t1-run-dir", str(T1_RUN_DIR),
                                    "--out-root", tmp,
                                    "--run-id", "t1-evidence-test-run"])
            self.assertEqual(code, 0, stdout.getvalue())
            run_dir = Path(tmp) / "t1-evidence-test-run"
            result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(result["checks_summary"]["all_passed"])
            self.assertEqual(result["evidence_scope"]["decision_inputs"], "A_SIMULATED")
            self.assertFalse(result["evidence_scope"]["network_used"])
            self.assertFalse(result["evidence_scope"]["real_llm_calls_performed"])
            self.assertEqual(result["evidence_scope"]["t1_run_id"],
                             self.evidence["t1_run_id"])
            self.assertEqual(len(result["chains"]), 3)
            self.assertEqual(len(result["decision_bindings"]), 7)
            self.assertTrue(script.assert_no_formal_evidence(result))
            chains = result["chains"]
            chain1 = chains["t1-chain-1-batch3-trigger-gate-reject-keep"]["rounds"]
            self.assertEqual(chain1[0]["gate_decision"], "REJECT")
            self.assertEqual(chain1[0]["reason_code"], "CANDIDATE_GATE_REJECT")
            self.assertEqual(chain1[0]["final_action"], "KEEP")
            self.assertEqual(chain1[1]["final_action"], "KEEP")
            chain2 = chains["t1-chain-2-delta-macro-positive-class1-violation"]["rounds"]
            self.assertGreater(chain2[0]["delta_macro_f1"], 0.15)
            gate_record = next(
                gate for gate in self.evidence["gates_by_candidate"].values()
                if gate["candidate_id"] == "e2-mlp-cand-gas-mlp-dev-02-2")
            self.assertIn("delta_recall_class1", gate_record["failed_conditions"])
            chain3 = chains["t1-chain-3-budget-exhausted-keep-champion"]["rounds"]
            self.assertEqual(chain3[0]["reason_code"], "NO_TRIGGER")
            self.assertEqual(chain3[0]["source"], "RULE_FALLBACK")
            self.assertEqual([row["candidates_remaining"] for row in chain3], [0, 0, 0])
            self.assertEqual([row["t1_trigger_code"] for row in chain3],
                             ["BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED",
                              "NO_FUTURE_SCORING_EVENT"])
            for binding in result["decision_bindings"]:
                self.assertEqual(binding["t1_run_id"], self.evidence["t1_run_id"])
                self.assertIn(binding["trigger_evidence_id"], self.evidence["registry"])
            audit = (run_dir / "audit" / "decisions.jsonl").read_text(encoding="utf-8")
            self.assertEqual(len(audit.strip().splitlines()), 7)
            self.assertTrue((run_dir / "t1_evidence" / "manifest.json").is_file())
            self.assertTrue((run_dir / "t1_evidence" / "decision_bindings.jsonl").is_file())

    def test_t1_mode_rejects_missing_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = script.main(["--mode", "t1-evidence-chains",
                                    "--t1-run-dir", str(Path(tmp) / "missing"),
                                    "--out-root", tmp, "--run-id", "missing-run"])
            self.assertEqual(code, 2)
            self.assertIn("BLOCKED", stdout.getvalue())


class TestPublicInterfaceContract(unittest.TestCase):
    """只读接口一致性：我方暴露的决策入口须与 docs/llm-adapter.md 给 T2 的契约一致。

    只断言接口形态（签名/参数名/方法存在）与文档 token，不导入/修改 T2 文件。
    """

    def test_decision_policy_entry_signature(self) -> None:
        signature = inspect.signature(DecisionPolicy.decide)
        params = signature.parameters
        self.assertIn("raw_evidence", params)
        self.assertEqual(params["raw_evidence"].kind,
                         inspect.Parameter.POSITIONAL_OR_KEYWORD)
        keyword_only = (
            "task", "round_index", "event_id", "allowed_actions", "allowed_presets",
            "visible_evidence_ids", "gate", "data_scope", "champion",
            "verified_stable_artifacts", "history", "unit_kind", "executor",
            "policy_note",
        )
        for name in keyword_only:
            self.assertIn(name, params, name)
            self.assertEqual(params[name].kind, inspect.Parameter.KEYWORD_ONLY, name)
        self.assertIsNone(params["executor"].default)

    def test_decision_executor_protocol_shape(self) -> None:
        for method in ("train_and_gate", "rollback"):
            self.assertTrue(callable(getattr(DecisionExecutor, method, None)), method)
        train_params = list(inspect.signature(DecisionExecutor.train_and_gate).parameters)
        self.assertEqual(train_params[1:], ["proposal", "preset", "round_index"])
        rollback_params = list(inspect.signature(DecisionExecutor.rollback).parameters)
        self.assertEqual(rollback_params[1:], ["proposal", "round_index"])

    def test_docs_match_decision_contract(self) -> None:
        doc = (REPO / "docs" / "llm-adapter.md").read_text(encoding="utf-8")
        for token in (
            "DecisionPolicy.decide",
            "DecisionExecutor",
            "train_and_gate(proposal, preset, round_index)",
            "rollback(proposal, round_index)",
            "visible_evidence_ids",
            "effective_at_round",
            "decision_id",
            "evidence.sha256",
        ):
            self.assertIn(token, doc, "docs/llm-adapter.md 缺少契约 token: {}".format(token))


class TestScriptEndToEnd(unittest.TestCase):
    def _run(self, argv: list) -> tuple:
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = script.main(argv)
        return code, stdout.getvalue()

    def test_validate_configs_mode(self) -> None:
        code, output = self._run(["--mode", "validate-configs"])
        self.assertEqual(code, 0, output)
        payload = json.loads(output.strip().splitlines()[-1])
        self.assertTrue(payload["all_passed"])

    def test_demo_chains_writes_evidence_and_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, output = self._run(["--mode", "demo-chains",
                                      "--out-root", tmp,
                                      "--run-id", "d2-llm-test-run"])
            self.assertEqual(code, 0, output)
            run_dir = Path(tmp) / "d2-llm-test-run"
            result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
            self.assertTrue(result["checks_summary"]["all_passed"])
            self.assertGreaterEqual(len(result["chains"]), 3)
            self.assertFalse(result["evidence_scope"]["real_llm_calls_performed"])
            self.assertFalse(result["evidence_scope"]["network_used"])
            for chain_id, summary in result["chains"].items():
                self.assertGreaterEqual(len(summary["rounds"]), 3, chain_id)
            audit = (run_dir / "audit" / "decisions.jsonl").read_text(encoding="utf-8")
            self.assertGreater(len(audit.strip().splitlines()), 0)
            packs = list(run_dir.glob("chains/*/packs/round-*.json"))
            self.assertGreaterEqual(len(packs), 9)
            whitelist = EvidenceWhitelist(BUNDLE.whitelist)
            for pack_path in packs:
                pack = json.loads(pack_path.read_text(encoding="utf-8"))
                self.assertEqual(script.assert_no_forbidden_keys(pack, whitelist), [],
                                 str(pack_path))
            receipts = json.loads((run_dir / "platform" / "receipts.json")
                                  .read_text(encoding="utf-8"))["mock_receipts"]
            self.assertTrue(receipts)
            self.assertTrue(all(item["evidence_class"] == "MOCK_PLATFORM"
                                for item in receipts))
            self.assertTrue(script.assert_no_formal_evidence(result))

    def test_fault_injection_mode_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            code, output = self._run(["--mode", "fault-injection",
                                      "--out-root", tmp, "--run-id", "fault-run"])
            self.assertEqual(code, 0, output)
            result = json.loads((Path(tmp) / "fault-run" / "result.json")
                                .read_text(encoding="utf-8"))
            self.assertTrue(result["checks_summary"]["all_passed"])
            self.assertEqual(set(result["chains"]),
                             {"chain-b-fault-degrade", "chain-c-budget-exhausted"})

    def test_env_check_fails_closed_without_injection(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=True):
            code, output = self._run(["--mode", "env-check"])
        self.assertEqual(code, 3)
        payload = json.loads(output.strip().splitlines()[-1])
        self.assertFalse(payload["env"]["ready"])

    def test_probe_and_live_modes_blocked_without_injection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.dict(os.environ, {}, clear=True):
                code, output = self._run(["--mode", "probe-pytrio"])
                self.assertEqual(code, 3)
                self.assertEqual(json.loads(output.strip().splitlines()[-1])["status"],
                                 "BLOCKED")
                code, output = self._run(["--mode", "live-decision",
                                          "--out-root", tmp, "--run-id", "live-blocked"])
                self.assertEqual(code, 3)
                payload = json.loads(output.strip().splitlines()[-1])
                self.assertEqual(payload["status"], "BLOCKED")
                self.assertFalse((Path(tmp) / "live-blocked").exists())


if __name__ == "__main__":
    unittest.main()
