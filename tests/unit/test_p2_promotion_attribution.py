# -*- coding: utf-8 -*-
"""回归测试：P2 晋升后评分必须按封存模型哈希与账本分数归属。

对应复核：第一轮晋升只覆盖 batch6/7，第二轮只覆盖 batch8；
E1 实际 Macro-F1 batch6=0.6154514166685959、batch7=0.512804192746635、batch8=0.731231337224132。
"""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness.post_promotion import attribute_post_promotion  # noqa: E402
from zhixun_engine.adapters.experiment.swanlab import historical_experiment_path  # noqa: E402

P2_ID = "gas-p2-forward-shadow-20261111T024748Z-seed42"

EXPECTED = {
    "gas-p2-dev-03": (0.6154514166685959, "1cdf8ba309c326dd213ade32c2fa80d399b5a52f8765033c2ab48dfc807b63b4"),
    "gas-p2-dev-04": (0.512804192746635, "1cdf8ba309c326dd213ade32c2fa80d399b5a52f8765033c2ab48dfc807b63b4"),
    "gas-p2-dev-05": (0.731231337224132, "c4fce9a0d48e4f2ddafad060a13c4f10fb6b7d98f775fbadfa14dc0f43b579c4"),
}


@unittest.skipUnless(os.environ.get("ZHIXUN_HISTORY_ROOT"), "需要归档根目录")
class PostPromotionAttributionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.p2_dir = Path(temp.name) / P2_ID
        shutil.copytree(historical_experiment_path(P2_ID), self.p2_dir)
        self.result = json.loads((self.p2_dir / "result.json").read_text(encoding="utf-8"))
        self.attribution = attribute_post_promotion(self.p2_dir)

    def test_attribution_status_and_promotions(self):
        self.assertEqual(self.attribution["status"], "PASS", self.attribution["problems"])
        promotions = [item for item in self.attribution["promotions"]
                      if item["candidate_id"].endswith("round1")]
        self.assertEqual(len(self.attribution["promotions"]), 2)
        first = self.attribution["promotions"][0]
        second = self.attribution["promotions"][1]
        self.assertEqual([e["event_id"] for e in first["actual_scoring"]],
                         ["gas-p2-dev-03", "gas-p2-dev-04"])
        self.assertEqual([e["event_id"] for e in second["actual_scoring"]],
                         ["gas-p2-dev-05"])
        # 第一轮晋升不得覆盖 batch8
        self.assertNotIn("gas-p2-dev-05",
                         [e["event_id"] for e in first["actual_scoring"]])
        # 影子与反事实字段存在且分开
        for item in (first, second):
            self.assertIn("decision_shadow_scoring", item)
            self.assertIn("counterfactual_previous_champion", item)
            for event in item["actual_scoring"]:
                self.assertEqual(event["actual_source"], "sealed_prediction+ledger_metric")
                self.assertNotIn("counterfactual_previous_champion_macro_f1",
                                 event.get("actual_source", ""))

    def test_actual_matches_seal_and_ledger(self):
        conn = sqlite3.connect(str(self.p2_dir / "ledgers" / "ledger.sqlite"))
        conn.row_factory = sqlite3.Row
        try:
            for promotion in self.attribution["promotions"]:
                for event in promotion["actual_scoring"]:
                    event_id = event["event_id"]
                    expected_value, expected_model = EXPECTED[event_id]
                    self.assertAlmostEqual(event["e1_actual_macro_f1"], expected_value, places=12)
                    self.assertEqual(event["sealed_model_sha256"], expected_model)
                    # 封存文件中的模型哈希与事件
                    seal = json.loads(Path(event["seal_path"]).read_text(encoding="utf-8"))
                    self.assertEqual(seal["event_id"], event_id)
                    self.assertEqual(seal["model_sha256"], expected_model)
                    # 账本 metrics 行与 metric_id/payload 一致
                    row = conn.execute(
                        "SELECT event_id,arm_id,kind,payload_json FROM metrics WHERE metric_id=?",
                        (event["metric_id"],)).fetchone()
                    self.assertIsNotNone(row)
                    self.assertEqual(row["event_id"], event_id)
                    self.assertEqual(row["arm_id"], "arm-E1")
                    self.assertEqual(row["kind"], "champion")
                    payload = json.loads(row["payload_json"])
                    self.assertAlmostEqual(payload["eval/current/macro_f1"],
                                           expected_value, places=12)
                    # 账本 seals 行模型哈希一致
                    seal_row = conn.execute(
                        "SELECT event_id,arm_id,model_sha256 FROM seals "
                        "WHERE seal_id=?", (event["seal_id"],)).fetchone()
                    self.assertIsNotNone(seal_row)
                    self.assertEqual(seal_row["event_id"], event_id)
                    self.assertEqual(seal_row["arm_id"], "arm-E1")
                    self.assertEqual(seal_row["model_sha256"], expected_model)
        finally:
            conn.close()

    def test_correction_record_matches(self):
        path = self.p2_dir / "corrections" / "correction_record.json"
        if not path.is_file():
            self.skipTest("尚无更正记录")
        record = json.loads(path.read_text(encoding="utf-8"))
        self.assertTrue(record["expected_match"])
        values = {item["event_id"]: item["e1_actual_macro_f1"]
                  for item in record["corrected_values"]}
        for event_id, (expected, _) in EXPECTED.items():
            self.assertAlmostEqual(values[event_id], expected, places=12)
        wrong = {item["event_id"]: item["reported_e1_actual_macro_f1"]
                 for item in record["original_wrong_values"]}
        # 原错误值不应等于更正后的实际值（至少 batch6 原为最终冠军事后重算）
        self.assertNotAlmostEqual(wrong["gas-p2-dev-03"],
                                  values["gas-p2-dev-03"], places=6)


if __name__ == "__main__":
    unittest.main()
