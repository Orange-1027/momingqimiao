"""统一 live drift-stream 执行器合成夹具测试（SYNTHETIC_ONLY）。"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.harness.live_runner import run_live_stream  # noqa: E402
from zhixun_engine.harness.live_stream import DecisionRecord  # noqa: E402
from zhixun_engine.harness.resumable import InterruptionController  # noqa: E402
from zhixun_engine.harness.synthetic_live import (  # noqa: E402
    SyntheticDriver,
    SyntheticEventSource,
    synthetic_config,
)

CONFIG_PATH = REPO_ROOT / "configs" / "drift" / "synthetic_fault_r1.json"


class LiveStreamRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="zxe-live-test-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, *, run_id: str, config: dict, rollback: bool = False,
             fail_train: bool = False, resume: bool = False,
             interruption=None, faults=None, train_every_event=False):
        events = list(config.get("events") or [])
        source = SyntheticEventSource({"init_fit_samples": 120,
                                       "events": events})
        driver = SyntheticDriver(config={**config,
                                         "synthetic_fail_train": fail_train})
        if train_every_event:
            driver.trigger = lambda **kw: DecisionRecord(
                "TRAIN", "RULE", "test force", preset_id=config["fit_rule"]["presets"][0]["preset_id"])
        return run_live_stream(
            config_path=CONFIG_PATH, config=config,
            out_root=self.tmp, experiment_id=run_id, resume=resume,
            operator="test", interruption=interruption, driver=driver,
            source=source, faults=faults)

    def _config(self, **kwargs):
        config = synthetic_config(n_events=5, **kwargs)
        return config

    def test_promotion_effective_from_next_event(self) -> None:
        config = self._config()
        result = self._run(run_id="promote", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertTrue(all(item["ok"] for item in result["checks"]))
        promotions = result["promotions"]
        self.assertEqual(len(promotions), 1)
        promotion = promotions[0]
        order = {row["event_id"]: row["arrival_order"]
                 for row in result["per_event"]}
        self.assertGreater(order[promotion["effective_event_id"]],
                           order[promotion["decided_event_id"]])
        # 晋升后 E2 模型摘要改变，生效前与初始一致
        initial = result["initial_arm_sha256"]
        by_event = {row["event_id"]: row for row in result["per_event"]}
        self.assertEqual(by_event[promotion["decided_event_id"]]
                         ["E2_model_sha256"], initial)
        self.assertNotEqual(by_event[promotion["effective_event_id"]]
                            ["E2_model_sha256"], initial)
        self.assertEqual(result["verdict"]["status"], "IMPROVE")
        state = json.loads((self.tmp / "promote" / "state" / "state.json")
                           .read_text(encoding="utf-8"))
        candidate_id = promotion["candidate_id"]
        self.assertEqual(state["candidates"], result["candidates"])
        self.assertEqual(state["candidates"][candidate_id]["status"], "PROMOTED")
        self.assertEqual(state["arms"]["E2"]["sha256"], promotion["to_sha256"])

    def test_in_flight_and_tail_reject_without_charging(self) -> None:
        result = self._run(run_id="forced", config=self._config(), train_every_event=True)
        state = json.loads((self.tmp / "forced" / "state" / "state.json").read_text(encoding="utf-8"))
        stages = [row for row in state["stages"] if row["stage"] == "TIMEOUT"]
        self.assertTrue(any(row["status"] == "SKIPPED_CANDIDATE_IN_FLIGHT" for row in stages))
        self.assertTrue(any(row["status"] == "SKIPPED_NO_EFFECTIVE_WINDOW" for row in stages))
        self.assertIsNone(state["pending_candidate"])
        self.assertIsNone(state["pending_effect"])
        self.assertEqual(result["budget"]["used"]["candidates"], len(result["candidates"]))
        records = list(result["candidates"].values())
        self.assertEqual(records[1]["parent_sha256"], records[0]["sha256"])

    def test_gate_pass_cannot_publish_without_promotion_budget(self) -> None:
        config = self._config()
        config["budget"]["max_promotions"] = 0
        result = self._run(run_id="promotion-cap", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["promotions"], [])
        self.assertEqual(result["budget"]["used"]["promotions"], 0)
        candidate = next(iter(result["candidates"].values()))
        self.assertEqual(candidate["gate_decision"], "PASS")
        self.assertEqual(candidate["status"], "PROMOTION_BUDGET_EXHAUSTED")
        directory = self.tmp / "promotion-cap" / "ledgers" / "ledger-export"
        releases = json.loads((directory / "releases.json").read_text(encoding="utf-8"))
        self.assertEqual(releases, [])

    def test_opt_in_skips_training_without_promotion_budget(self) -> None:
        config = self._config()
        config["budget"]["max_promotions"] = 0
        config.setdefault("decision", {})["skip_after_promotion_budget"] = True
        result = self._run(run_id="skip-training", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["candidates"], {})
        self.assertEqual(result["budget"]["used"]["candidates"], 0)
        decision = self.tmp / "skip-training" / "decisions" / "syn-dev-01.json"
        self.assertEqual(json.loads(decision.read_text(encoding="utf-8"))["reason_code"],
                         "NO_PROMOTION_BUDGET")

    def test_rollback_effective_from_next_event(self) -> None:
        config = self._config(rollback=True)
        result = self._run(run_id="rollback", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        rollbacks = [item for item in result["rollbacks"]
                     if item.get("triggered") or
                     item.get("code") == "ROLLBACK_TRIGGERED"]
        self.assertEqual(len(rollbacks), 1, result["rollbacks"])
        rollback = rollbacks[0]
        state = json.loads((self.tmp / "rollback" / "state" / "state.json")
                           .read_text(encoding="utf-8"))
        self.assertIsNone(state.get("pending_rollback"))
        self.assertEqual(state["arms"]["E2"]["sha256"],
                         result["initial_arm_sha256"])
        effects = [item for item in state["stages"]
                   if item["stage"] == "ROLLBACK"
                   and item["status"] == "EFFECTIVE"]
        self.assertTrue(effects, "回滚必须在后续事件生效")
        self.assertIsNotNone(
            rollback.get("effective_from_event_id"),
            "回滚必须登记生效事件")

    def test_delayed_feedback_late_scored(self) -> None:
        config = self._config(delayed_event="syn-dev-02")
        result = self._run(run_id="delayed", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        rows = {row["event_id"]: row for row in result["per_event"]}
        self.assertTrue(rows["syn-dev-02"]["judgeable"])
        self.assertIsNone(rows["syn-dev-02"].get("promotion"))
        state = json.loads((self.tmp / "delayed" / "state" / "state.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual(state.get("pending_feedback"), [])

    def test_absent_feedback_marked_unjudgeable(self) -> None:
        config = self._config(absent_event="syn-dev-02")
        result = self._run(run_id="absent", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        rows = {row["event_id"]: row for row in result["per_event"]}
        self.assertFalse(rows["syn-dev-02"]["judgeable"])

    def test_candidate_failure_continues(self) -> None:
        config = self._config()
        result = self._run(run_id="candidate-fail", config=config,
                           fail_train=True)
        self.assertEqual(result["status"], "COMPLETED")
        statuses = [record.get("status") for record in
                    (result.get("candidates") or {}).values()]
        self.assertIn("CANDIDATE_FAILED", statuses)
        failed = next(row for row in result["candidates"].values()
                      if row["status"] == "CANDIDATE_FAILED")
        self.assertEqual(failed["resources"]["candidate_attempts"], 1)
        self.assertEqual(failed["resources"]["trained_candidates"], 0)
        self.assertGreaterEqual(failed["resources"]["cpu_seconds"], 0)
        self.assertEqual(result["budget"]["used"]["candidates"], len(statuses))
        # 候选失败后仍用现役跑完剩余事件
        self.assertEqual(result["n_scored_events"], 5)

    def test_duplicate_receipt_idempotent(self) -> None:
        config = self._config()
        candidate_id = "cand-A-1-1"
        result = self._run(
            run_id="duplicate-receipt", config=config,
            faults={"duplicate_receipts": ["release-{}".format(candidate_id)]})
        self.assertEqual(result["status"], "COMPLETED")
        state = json.loads((self.tmp / "duplicate-receipt" / "state"
                            / "state.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(
            int(state["counters"].get("duplicate_receipts", 0)), 1)

    def test_kill_and_resume_equivalence(self) -> None:
        config = self._config()
        baseline = self._run(run_id="baseline", config=config)
        interrupted = self._run(
            run_id="resume", config=config,
            interruption=InterruptionController(kill_at="TRAIN",
                                                mode="exception"))
        self.assertEqual(interrupted["status"], "INTERRUPTED")
        resumed = self._run(run_id="resume", config=config, resume=True)
        self.assertEqual(resumed["status"], "COMPLETED")
        self.assertEqual(resumed["semantic_digest"],
                         baseline["semantic_digest"])
        self.assertEqual(resumed["budget"], baseline["budget"])
        state = json.loads((self.tmp / "resume" / "state" / "state.json")
                           .read_text(encoding="utf-8"))
        self.assertEqual(state["cursor"]["next_event_index"],
                         5)
        self.assertGreaterEqual(int(state["diagnostics"]["resumes"]), 1)
        recovery_audit = json.loads(
            (self.tmp / "resume" / "audit" / "file_access_audit.json")
            .read_text(encoding="utf-8"))
        self.assertGreater(len(recovery_audit.get("recovery") or []), 0)

    def test_startup_audit_zero_opens(self) -> None:
        config = self._config()
        result = self._run(run_id="audit", config=config)
        self.assertEqual(result["audit"]["startup_opens_total"], 0)


if __name__ == "__main__":
    unittest.main()
