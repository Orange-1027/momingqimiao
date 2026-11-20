# -*- coding: utf-8 -*-
"""D1 前置：气体 Harness 合成闭环验收测试。

覆盖任务要求的三条路径：
1. 候选通过并生效：第1批封存/释放/评分 → 固定规则触发候选 → 候选在第2批前冻结
   → 第2批现役与候选同批封存并评分 → 门控 PASS → 第3批由新模型担任现役。
2. 提前取标签被拒绝：封存前取当前批标签、下一批到达前取下一批标签/特征 → 拒绝并留痕。
3. 候选失败保留现役；规则 KEEP 时未启动训练。

另外核对：封存摘要与实际生效时点、训练输入范围、晋升后评分归属、trace 可复现、
以及 CLI 复跑入口。全部使用合成数据；不读真实数据、不训练官方模型、不调用 Qwen。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness import synthetic_gas  # noqa: E402

D0_4_MANIFEST = (REPO / "outputs" / "experiments" / "d0-4"
                 / "freeze-manifest-20261111T172403Z.json")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SyntheticGasLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls._tmp.name)
        cls.result = synthetic_gas.run_synthetic_loop(
            cls.root / "run", seed=synthetic_gas.DEFAULT_SEED, operator="unittest")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # -- 工具 ------------------------------------------------------------
    def scenario(self, scenario_id: str) -> dict:
        return self.result["scenarios"][scenario_id]

    def scenario_dir(self, scenario_id: str) -> Path:
        return Path(self.result["paths"]["experiment_dir"]) / "scenarios" / scenario_id

    # -- 全局 ------------------------------------------------------------
    def test_all_scenarios_and_checks_pass(self):
        self.assertEqual(self.result["status"], "COMPLETED")
        self.assertEqual(set(self.result["scenarios"]), set(synthetic_gas.SCENARIOS))
        for scenario_id, result in self.result["scenarios"].items():
            self.assertEqual(result["status"], "COMPLETED", scenario_id)
            failed = [check["id"] for check in result["checks"]
                      if check["status"] != "PASS"]
            self.assertEqual(failed, [], scenario_id)
        for check in self.result["aggregate_checks"]:
            self.assertEqual(check["status"], "PASS", check)

    def test_scope_is_synthetic_only(self):
        for scenario_id, result in self.result["scenarios"].items():
            scope = result["scope"]
            self.assertFalse(scope["real_data_used"], scenario_id)
            self.assertFalse(scope["reserved_batches_opened"], scenario_id)
            self.assertFalse(scope["official_model_trained"], scenario_id)
            self.assertFalse(scope["qwen_called"], scenario_id)
            self.assertEqual(result["source_kind"], "SYNTHETIC_ONLY")
            self.assertEqual(result["evidence_class"], "SYNTHETIC_PROCESS_ACCEPTANCE")
        self.assertEqual(self.result["source_kind"], "SYNTHETIC_ONLY")

    def test_d0_4_manifest_read_only_reference(self):
        reference = self.result["d0_4_freeze_reference"]
        self.assertTrue(reference["unchanged"], reference)
        self.assertTrue(D0_4_MANIFEST.is_file())
        self.assertEqual(reference["before"]["sha256"], _sha256_file(D0_4_MANIFEST))
        self.assertEqual(reference["after"]["sha256"], _sha256_file(D0_4_MANIFEST))
        gas = reference["before"]["gas_frozen_artifact"]
        self.assertEqual(gas["sha256"],
                         "sha256:fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757")

    def test_feature_view_has_no_label_field(self):
        fields = synthetic_gas.FeatureView.__dataclass_fields__
        self.assertNotIn("label", fields)
        self.assertNotIn("labels", fields)
        check = next(item for item in self.scenario("candidate_pass")["checks"]
                     if item["id"] == "provider_answers_isolated_from_interfaces")
        self.assertEqual(check["status"], "PASS")
        self.assertFalse(check["evidence"]["feature_view_has_label_field"])

    # -- 路径 1：候选通过并生效 ------------------------------------------
    def test_candidate_pass_seals_and_effective_model(self):
        result = self.scenario("candidate_pass")
        initial_sha = result["initial_artifact"]["sha256"]
        candidate_sha = result["candidates"][0]["artifact_sha256"]
        seals = [event["seals"][0]["model_sha256"] for event in result["events"]]
        # 第1、2批现役仍是原模型；第3批现役变成候选。
        self.assertEqual(seals, [initial_sha, initial_sha, candidate_sha])
        self.assertNotEqual(initial_sha, candidate_sha)
        # 第2批之前候选已冻结。
        training = result["training_records"][0]
        self.assertLess(training["candidate_frozen_trace_seq"],
                        result["events"][1]["arrival_trace_seq"])
        self.assertEqual(training["frozen_before_event"], "gas-syn-02")
        self.assertEqual(training["fit_event_ids"], ["init_fit", "gas-syn-01"])
        # 第2批现役与候选都封存，并用同一批标签评分。
        second = result["events"][1]
        self.assertEqual(second["candidate_seals"][0]["model_sha256"], candidate_sha)
        self.assertEqual(second["candidate"]["same_label_sha256"],
                         second["label_release"]["label_sha256"])
        self.assertEqual(second["champion"]["label_sha256"],
                         second["label_release"]["label_sha256"])
        gate = result["gate_evaluations"][0]
        self.assertEqual(gate["decision"], "PASS")
        self.assertGreater(gate["rule_result"]["gain"], 0.02)
        # 晋升在第3批到达前完成，第3批由新模型预测。
        promotion = result["promotions"][0]
        self.assertTrue(promotion["promoted"])
        self.assertEqual(promotion["target_event_id"], "gas-syn-03")
        self.assertLess(promotion["promotion_trace_seq"],
                        result["events"][2]["arrival_trace_seq"])
        self.assertEqual(result["events"][2]["seals"][0]["model_sha256"],
                         promotion["new_champion_sha256"])
        # 下一批实际模型与封存摘要一致。
        next_models = result["next_batch_effective_model"]
        self.assertEqual(next_models["gas-syn-01"]["next_sealed_model_sha256"],
                         initial_sha)
        self.assertTrue(next_models["gas-syn-01"]["equals_champion_after_event"])
        self.assertEqual(next_models["gas-syn-02"]["next_sealed_model_sha256"],
                         candidate_sha)
        self.assertTrue(next_models["gas-syn-02"]["equals_champion_after_event"])

    def test_candidate_pass_metrics_and_attribution(self):
        result = self.scenario("candidate_pass")
        first, second, third = result["events"]
        self.assertAlmostEqual(first["champion"]["macro_f1"], 2.0 / 6.0, places=12)
        self.assertAlmostEqual(second["champion"]["macro_f1"], 2.0 / 6.0, places=12)
        self.assertAlmostEqual(second["candidate"]["macro_f1"], 1.0, places=12)
        self.assertAlmostEqual(third["champion"]["macro_f1"], 1.0, places=12)
        attribution = result["post_promotion_attribution"]
        self.assertEqual(attribution["status"], "PASS", attribution["problems"])
        actual = [event for item in attribution["promotions"]
                  for event in item["actual_scoring"]]
        self.assertEqual([event["event_id"] for event in actual], ["gas-syn-03"])
        self.assertEqual(actual[0]["sealed_model_sha256"],
                         result["candidates"][0]["artifact_sha256"])
        self.assertAlmostEqual(actual[0]["e1_actual_macro_f1"], 1.0, places=12)

    # -- 路径 2：提前取标签被拒绝 ----------------------------------------
    def test_early_label_access_rejected_and_logged(self):
        result = self.scenario("candidate_pass")
        negatives = {item["test_id"]: item for item in result["negative_tests"]}
        self.assertEqual(negatives["label_before_seal_current_batch"]["actual"],
                         "NO_PREDICTIONS_SEALED")
        self.assertEqual(negatives["label_before_next_batch_arrival"]["actual"],
                         "EVENT_NOT_ARRIVED")
        self.assertEqual(negatives["feature_before_next_batch_arrival"]["actual"],
                         "EVENT_NOT_ARRIVED")
        for item in negatives.values():
            self.assertFalse(item["allowed"])
            self.assertLessEqual(item["frontier_order"], 1)
        # 拒绝记录写入 SQLite access_log，也在 SQLite 导出文件中可见。
        db = self.scenario_dir("candidate_pass") / "ledgers" / "ledger.sqlite"
        conn = sqlite3.connect(str(db))
        conn.row_factory = sqlite3.Row
        try:
            rows = [dict(row) for row in conn.execute(
                "SELECT api, allowed, code FROM access_log")]
        finally:
            conn.close()
        denied = [row for row in rows if row["allowed"] == 0]
        codes = {row["code"] for row in denied}
        self.assertIn("NO_PREDICTIONS_SEALED", codes)
        self.assertIn("EVENT_NOT_ARRIVED", codes)
        export = json.loads((self.scenario_dir("candidate_pass") / "ledgers"
                             / "export" / "access_log.json").read_text(encoding="utf-8"))
        self.assertTrue(any(row["allowed"] == 0 for row in export))
        # 标签释放发生在封存之后（trace 序号）。
        for event in result["events"]:
            self.assertGreater(event["label_release"]["trace_seq"],
                               event["seal_trace_seq"])
            self.assertTrue(event["label_release"]["seal_ids"])

    def test_training_interface_sees_only_released_events(self):
        result = self.scenario("candidate_pass")
        training = result["training_records"][0]
        self.assertEqual(training["released_events_at_training"], ["gas-syn-01"])
        self.assertEqual(training["n_fit_samples"],
                         len(synthetic_gas.LABELS) * synthetic_gas.INIT_FIT_PER_CLASS
                         + synthetic_gas.N_SAMPLES)
        self.assertEqual(training["trainer_call"]["label_set"], list(synthetic_gas.LABELS))
        self.assertNotIn("gas-syn-02", training["fit_event_ids"])
        self.assertNotIn("gas-syn-03", training["fit_event_ids"])
        check = next(item for item in result["checks"]
                     if item["id"] == "training_only_sees_released_fit_events")
        self.assertEqual(check["status"], "PASS")

    # -- 路径 3：候选失败保留现役 / 规则 KEEP -----------------------------
    def test_candidate_fail_keeps_incumbent(self):
        result = self.scenario("candidate_fail")
        initial_sha = result["initial_artifact"]["sha256"]
        candidate_sha = result["candidates"][0]["artifact_sha256"]
        seals = [event["seals"][0]["model_sha256"] for event in result["events"]]
        self.assertEqual(seals, [initial_sha, initial_sha, initial_sha])
        self.assertNotIn(candidate_sha, seals)
        gate = result["gate_evaluations"][0]
        self.assertEqual(gate["decision"], "REJECT")
        self.assertLess(gate["rule_result"]["gain"], 0.02)
        promotion = result["promotions"][0]
        self.assertFalse(promotion["promoted"])
        self.assertEqual(promotion["code"], "GATE_EVALUATION_NOT_PASSED")
        self.assertEqual(result["expectations"]["actual"]["batch3_effective_model"],
                         "incumbent")
        check = next(item for item in result["checks"]
                     if item["id"] == "promotion_effect_matches_fixture")
        self.assertEqual(check["status"], "PASS")

    def test_rule_keep_starts_no_training(self):
        result = self.scenario("rule_keep")
        initial_sha = result["initial_artifact"]["sha256"]
        self.assertEqual(result["candidates"], [])
        self.assertEqual(result["training_records"], [])
        self.assertEqual(result["gate_evaluations"], [])
        self.assertEqual(result["promotions"], [])
        actions = [item["action"] for item in result["trigger_records"]]
        codes = [item["code"] for item in result["trigger_records"]]
        self.assertEqual(actions, ["KEEP", "KEEP", "KEEP"])
        self.assertEqual(codes[0], "HISTORY_TOO_SHORT")
        self.assertEqual(codes[1], "HISTORY_TOO_SHORT")
        self.assertEqual(codes[2], "NO_FUTURE_SCORING_EVENT")
        self.assertIn("不启动训练", result["trigger_records"][0]["reason"])
        seals = [event["seals"][0]["model_sha256"] for event in result["events"]]
        self.assertEqual(seals, [initial_sha, initial_sha, initial_sha])
        self.assertFalse(result["events"][1]["candidate_seals"])
        check = next(item for item in result["checks"]
                     if item["id"] == "no_training_started_when_rule_keeps")
        self.assertEqual(check["status"], "PASS")
        self.assertEqual(check["evidence"]["trainer_calls"], [])

    # -- 可复现与交付物 ---------------------------------------------------
    def test_trace_deterministic_for_same_scenario(self):
        digests = []
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            for index in range(2):
                result = synthetic_gas.run_scenario(
                    "candidate_pass", Path(tmp) / "run{}".format(index),
                    seed=synthetic_gas.DEFAULT_SEED, operator="unittest")
                self.assertEqual(result["status"], "COMPLETED")
                digests.append(result["trace"]["trace_sha256"])
        self.assertEqual(digests[0], digests[1])

    def test_event_log_and_deliverables(self):
        root = Path(self.result["paths"]["experiment_dir"])
        for name in ("result.json", "event_log.json", "event_log.md", "README.md",
                     "code_identity.json", "environment.json"):
            self.assertTrue((root / name).is_file(), name)
        markdown = (root / "event_log.md").read_text(encoding="utf-8")
        for expected in ("SYNTHETIC_ONLY", "候选通过并生效", "候选失败保留现役",
                         "规则选择 KEEP", "NO_PREDICTIONS_SEALED",
                         "EVENT_NOT_ARRIVED", "下一批封存模型"):
            self.assertIn(expected, markdown)
        event_log = json.loads((root / "event_log.json").read_text(encoding="utf-8"))
        self.assertEqual(set(event_log["scenarios"]), set(synthetic_gas.SCENARIOS))
        for scenario_id, payload in event_log["scenarios"].items():
            self.assertTrue(payload["trace_sha256"], scenario_id)
            self.assertEqual(len(payload["events"]), 3, scenario_id)

    def test_reproduce_cli_command(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            env = dict(os.environ)
            # Locale independence: the child must emit UTF-8 and the parent must
            # decode it as UTF-8 even when the console locale is GBK/cp936.
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            command = [sys.executable,
                       str(REPO / "scripts" / "run_gas_synthetic_loop.py"),
                       "--out-root", tmp, "--scenario", "candidate_pass",
                       "--operator", "unittest"]
            completed = subprocess.run(command, cwd=str(REPO), env=env,
                                       capture_output=True, text=True,
                                       encoding="utf-8", errors="replace",
                                       timeout=300)
            self.assertEqual(completed.returncode, 0,
                             completed.stderr or completed.stdout)
            self.assertIn("合成闭环完成", completed.stdout)
            results = list(Path(tmp).glob("system-gas-synthetic-*/result.json"))
            self.assertEqual(len(results), 1, list(Path(tmp).iterdir()))
            cli_result = json.loads(results[0].read_text(encoding="utf-8"))
            self.assertEqual(cli_result["status"], "COMPLETED")
            self.assertIn("candidate_pass", cli_result["scenarios"])


if __name__ == "__main__":
    unittest.main()
