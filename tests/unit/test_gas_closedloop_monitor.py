# -*- coding: utf-8 -*-
"""T13 气体闭环监测/回滚 + Qwen 提案护栏测试（合成夹具，不依赖原始数据）。

覆盖：
1. 监测状态机独立于候选门控：SKIP_NOT_PROMOTED / OK / ALERT / DEFER / UNJUDGEABLE；
2. 支持不足 → DEFER；缺标签/absent/score_only → UNJUDGEABLE 且不回滚、不伪造；
3. ALERT 但未达回滚条件 → 记录并继续；宏平均阈值触发回滚；连续 2 个 ALERT 触发回滚；
4. 回滚预算 ≤1、回滚从下一批生效、恢复后模型摘要 = 上一 stable champion；
5. 合成流「首批正常 → 误报暴涨 → ALERT → ROLLBACK → 下一批生效」端到端；
6. Qwen 提案护栏拒绝路径（未知动作/白名单外证据/直晋升/超预算/非法字段）；
7. 真实闭环在 T9 解锁前返回 DEFERRED（不伪造解释/Qwen 输出）。
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness import gas_closedloop_monitor as monitor_mod  # noqa: E402

CONFIG_PATH = REPO / "configs" / "data_splits" / "gas_closedloop_monitor_r1.json"
FREEZE_PATH = REPO / "outputs" / "experiments" / "d3-closedloop" / "prereg_freeze_r1.json"
MONITORING = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))["monitoring"]


def _metrics(*, n: int = 150, support4: int = 25, macro: float = 0.90,
             precision: float = 1.0, fpr: float = 0.0,
             class1_recall: float = 1.0) -> dict:
    return {
        "n": n, "support_class4": support4,
        "support_share_c4": support4 / n,
        "precision_c4": precision,
        "false_alarm_rate_c4": fpr,
        "class1_recall": class1_recall,
        "macro_f1": macro,
    }


class MonitorStateMachineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.machine = monitor_mod.MonitorStateMachine(MONITORING)
        self.e0 = _metrics(macro=0.90)

    def test_synthetic_explanation_replay_injected_provider(self) -> None:
        from zhixun_engine.adapters.llm.mock_provider import MockProvider
        from zhixun_engine.harness.gas_closedloop_run import run_explanation_replay

        provider = MockProvider(scenarios=["explain_unlabeled"])
        with tempfile.TemporaryDirectory() as directory:
            result = run_explanation_replay(REPO, Path(directory), "offline-smoke",
                                            provider=provider, synthetic=True)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["source_kind"], "SYNTHETIC_ONLY")
        self.assertEqual(provider.call_count, 1)
        self.assertEqual(result["qwen_calls"], 0)
        self.assertFalse(result["execution_performed"])

    def observe(self, metrics, *, availability="AVAILABLE", promoted=True,
                previous=None, denied_code=None):
        return self.machine.observe(
            batch_id="synth.batch", event_id="synth-dev-01", role="dev_stream",
            availability=availability, metrics=metrics, e0_metrics=self.e0,
            previous_champion_metrics=previous,
            promoted_effective=promoted, champion_sha256="a" * 64,
            e0_sha256="b" * 64, denied_code=denied_code)

    def test_skip_before_promotion(self):
        record = self.observe(self.e0, promoted=False)
        self.assertEqual(record["state"], "SKIP_NOT_PROMOTED")
        self.assertFalse(record["rollback"]["checked"])
        self.assertTrue(record["gate_decision_untouched"])

    def test_ok_when_metrics_healthy(self):
        record = self.observe(_metrics(macro=0.90))
        self.assertEqual(record["state"], "OK")
        self.assertFalse(record["alert"])

    def test_support_insufficient_defer(self):
        small = _metrics(n=60, support4=10, macro=0.90)
        record = self.observe(small)
        self.assertEqual(record["state"], "DEFER")
        self.assertTrue(record["defer"])
        self.assertFalse(record["rollback"]["checked"])

    def test_absent_and_score_only_unjudgeable(self):
        for availability in ("ABSENT", "SCORE_ONLY", "DELAYED"):
            machine = monitor_mod.MonitorStateMachine(MONITORING)
            record = machine.observe(
                batch_id="synth.batch", event_id="synth-dev-01",
                role="dev_stream", availability=availability,
                metrics=None, e0_metrics=None, promoted_effective=True,
                champion_sha256="a" * 64, e0_sha256="b" * 64,
                denied_code="FEEDBACK_{}".format(availability))
            self.assertEqual(record["state"], "UNJUDGEABLE", availability)
            self.assertFalse(record["rollback"]["triggered"])
            self.assertIn("不伪造", record["note"])

    def test_alert_without_rollback(self):
        champion = _metrics(macro=0.89, precision=0.20)
        record = self.observe(champion, previous=_metrics(macro=0.90,
                                                         precision=1.0))
        self.assertEqual(record["state"], "ALERT")
        self.assertTrue(record["alert"])
        self.assertFalse(record["rollback"]["triggered"])
        self.assertEqual(record["rollback"]["reason"],
                         "ROLLBACK_CONDITIONS_NOT_MET")

    def test_macro_threshold_triggers_rollback(self):
        previous = _metrics(macro=0.90)
        champion = _metrics(macro=0.70, precision=0.20, fpr=0.5)
        record = self.observe(champion, previous=previous)
        self.assertEqual(record["state"], "ROLLBACK")
        self.assertTrue(record["rollback"]["triggered"])
        self.assertTrue(record["rollback"]["macro_condition_satisfied"])
        self.assertEqual(self.machine.rollbacks_used, 1)
        self.assertEqual(self.machine.max_rollbacks, 1)

    def test_consecutive_alerts_trigger_rollback(self):
        previous = _metrics(macro=0.90)
        champion = _metrics(macro=0.89, precision=0.20)
        first = self.observe(champion, previous=previous)
        self.assertEqual(first["state"], "ALERT")
        second = self.observe(champion, previous=previous)
        self.assertEqual(second["state"], "ROLLBACK")
        self.assertTrue(second["rollback"]["consecutive_alert_condition_satisfied"])

    def test_rollback_budget_exhausted(self):
        champion = _metrics(macro=0.60, precision=0.20, fpr=0.6)
        first = self.observe(champion, previous=_metrics(macro=0.90))
        self.assertEqual(first["state"], "ROLLBACK")
        second = self.observe(champion, previous=_metrics(macro=0.90))
        self.assertEqual(second["state"], "ALERT")
        self.assertEqual(second["rollback"]["reason"],
                         "ROLLBACK_BUDGET_EXHAUSTED")
        self.assertEqual(self.machine.rollbacks_used, 1)

    def test_rollback_effect_fields(self):
        effect = self.machine.register_rollback_effect(
            before_sha256="a" * 64, after_sha256="b" * 64,
            effective_from_event="synth-dev-04", trigger_batch="synth.batch3")
        self.assertTrue(effect["checked"])
        self.assertEqual(effect["effective_from_event"], "synth-dev-04")
        self.assertEqual(effect["after_sha256"], "b" * 64)

    def test_invalid_alert_condition_rejected(self):
        bad = copy.deepcopy(MONITORING)
        bad["alert_rule"]["conditions"] = [{"id": "unknown_condition",
                                            "threshold": 1.0}]
        with self.assertRaises(monitor_mod.MonitoringConfigError):
            monitor_mod.MonitorStateMachine(bad)


class ProposalGuardTest(unittest.TestCase):
    WHITELIST = ["ev-batch5-metrics-01", "ev-batch5-drift-02"]

    def validate(self, proposal, **kwargs):
        return monitor_mod.validate_proposal(
            proposal, evidence_whitelist=self.WHITELIST, **kwargs)

    def test_accept_legal_keep(self):
        result = self.validate({"action": "KEEP", "budget_cost": 0})
        self.assertTrue(result["accepted"])
        self.assertFalse(result["promotion_performed"])

    def test_accept_legal_train_with_whitelisted_evidence(self):
        result = self.validate({
            "action": "TRAIN_CANDIDATE",
            "evidence_ids": ["ev-batch5-metrics-01"],
            "budget_cost": 1,
        })
        self.assertTrue(result["accepted"], result)

    def test_reject_unknown_action(self):
        result = self.validate({"action": "DO_MAGIC", "evidence_ids": []})
        self.assertFalse(result["accepted"])
        self.assertEqual(result["first_failed"], "action_known")

    def test_reject_direct_promotion(self):
        result = self.validate({"action": "PROMOTE_CANDIDATE",
                                "evidence_ids": ["ev-batch5-metrics-01"]})
        self.assertFalse(result["accepted"])
        self.assertIn("not_direct_promotion", result["all_failed"])

    def test_reject_evidence_outside_whitelist(self):
        result = self.validate({"action": "INVESTIGATE",
                                "evidence_ids": ["ev-secret"]})
        self.assertFalse(result["accepted"])
        self.assertIn("evidence_whitelist", result["all_failed"])

    def test_reject_forbidden_keys(self):
        result = self.validate({"action": "KEEP", "labels": [1, 2, 3]})
        self.assertFalse(result["accepted"])
        self.assertIn("no_forbidden_keys", result["all_failed"])

    def test_reject_budget_exceeded(self):
        result = self.validate({"action": "TRAIN_CANDIDATE",
                                "evidence_ids": ["ev-batch5-metrics-01"],
                                "budget_cost": 5}, remaining_budget=1)
        self.assertFalse(result["accepted"])
        self.assertIn("budget_ok", result["all_failed"])

    def test_reject_when_update_not_allowed(self):
        result = self.validate({"action": "REPLAY_SELECTION",
                                "evidence_ids": ["ev-batch5-metrics-01"]},
                               allow_update=False)
        self.assertFalse(result["accepted"])
        self.assertIn("update_allowed", result["all_failed"])

    def test_gate_pass_observed_but_no_promotion(self):
        result = self.validate({"action": "REQUEST_LABELS",
                                "evidence_ids": ["ev-batch5-metrics-01"]},
                               gate_pass=True)
        self.assertTrue(result["accepted"])
        self.assertTrue(result["gate_pass_observed"])
        self.assertFalse(result["promotion_performed"])


class SyntheticRollbackFlowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (REPO / "outputs" / "d0-1" / "baseline" / "A" / "baselines"
                / "model.py").is_file():
            raise unittest.SkipTest("缺少工程内官方 baselines/model.py")
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.result = monitor_mod.run_synthetic_rollback(
            config_path=CONFIG_PATH, freeze_record_path=FREEZE_PATH,
            out_root=Path(cls._tmp.name), experiment_id="unittest-synth-rollback",
            operator="unittest", repo_root=REPO)
        cls.exp_dir = Path(cls.result["paths"]["experiment_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_run_completed_and_checks_pass(self):
        self.assertEqual(self.result["status"], "COMPLETED",
                         [check for check in self.result["checks"]
                          if check["status"] != "PASS"])
        self.assertEqual(self.result["evidence_class"], "SYNTHETIC_ONLY")
        failed = [check["id"] for check in self.result["checks"]
                  if check["status"] != "PASS"]
        self.assertEqual(failed, [])

    def test_states_sequence(self):
        states = [item["monitor_state"] for item in self.result["per_batch"]]
        self.assertEqual(states, ["SKIP_NOT_PROMOTED", "OK", "ROLLBACK", "OK",
                                  "UNJUDGEABLE", "UNJUDGEABLE", "DEFER"])

    def test_rollback_effective_next_batch_and_restored_summary(self):
        rollback = self.result["rollback"]
        self.assertIsNotNone(rollback)
        self.assertEqual(rollback["trigger_batch"], "synth.batch3")
        self.assertEqual(rollback["effective_from_event"], "synth-dev-04")
        batch4 = self.result["per_batch"][3]
        self.assertEqual(batch4["sealed"]["arm-E2"]["model_sha256"],
                         rollback["after_sha256"])
        self.assertEqual(batch4["champion_sha256"],
                         self.result["model_summaries"]["stable"]["checkpoint_sha256"])

    def test_absent_score_only_do_not_rollback(self):
        for item in self.result["per_batch"]:
            if item["monitor_state"] == "UNJUDGEABLE":
                self.assertFalse(item["monitor_record"]["rollback"]["triggered"])
                self.assertIn("不伪造", item["monitor_record"]["note"])

    def test_evidence_files_written(self):
        for name in ("result.json", "per_batch.json", "per_batch_table.md",
                     "monitoring.json", "checks.json", "preregistration.json",
                     "environment.json", "swanlab_mapping.json"):
            self.assertTrue((self.exp_dir / name).is_file(), name)
        self.assertTrue((self.exp_dir / "seals" / "arm-E2").is_dir())
        self.assertTrue((self.exp_dir / "monitoring").is_dir())


class RealClosedLoopDeferredTest(unittest.TestCase):
    def test_deferred_until_t9_unlock(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            record = monitor_mod.run_closedloop_monitor(
                config_path=CONFIG_PATH, out_root=Path(tmp),
                experiment_id="unittest-closedloop-deferred", repo_root=REPO)
            self.assertEqual(record["status"], "DEFERRED")
            self.assertEqual(record["reason"], "WAITING_T9_EXPLAINER_AND_LOCK")
            self.assertTrue((Path(tmp) / "unittest-closedloop-deferred"
                             / "deferred.json").is_file())
            self.assertIn("explainer", record["pending_dependencies"])


if __name__ == "__main__":
    unittest.main()
