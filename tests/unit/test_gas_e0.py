# -*- coding: utf-8 -*-
"""气体 E0 相关单元/集成测试（标准库 unittest；集成用例需数据根）。

运行：
  .\.venv\Scripts\python.exe -m unittest tests.unit.test_gas_e0 -v
集成用例在未设置 ZHIXUN_DATA_ROOT 时跳过。
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.tasks.gas import dataset as gas_dataset  # noqa: E402
from zhixun_engine.tasks.gas import metrics as gas_metrics  # noqa: E402


class MetricPolicyTest(unittest.TestCase):
    def test_metric_self_test_passes(self) -> None:
        result = gas_metrics.self_test()
        self.assertEqual(result["status"], "PASS", result["problems"])

    def test_fixed_six_labels_and_unjudgeable_missing_class(self) -> None:
        y_true = [1, 1, 2, 3]
        y_pred = [1, 2, 2, 4]
        m = gas_metrics.compute_classification_metrics(y_true, y_pred, "t")
        self.assertEqual(m["labels_fixed"], [1, 2, 3, 4, 5, 6])
        self.assertEqual(m["average"], "macro")
        self.assertEqual(m["zero_division"], 0)
        self.assertEqual(m["incomplete_classes"], [4, 5, 6])
        self.assertIsNone(m["per_class"]["class/4"]["recall"])
        self.assertEqual(m["per_class"]["class/4"]["recall_status"], "unjudgeable")
        # 主指标与辅助指标必须是不同键、不同分母
        self.assertIn("eval/current/macro_f1", m)
        self.assertIn("eval/auxiliary/macro_f1_present_classes", m)
        self.assertNotEqual(m["eval/current/macro_f1"], m["eval/auxiliary/macro_f1_present_classes"])

    def test_aggregate_batch_metrics(self) -> None:
        batches = [
            {"n_samples": 10, "eval/current/macro_f1": 0.5},
            {"n_samples": 30, "eval/current/macro_f1": 0.9},
        ]
        agg = gas_metrics.aggregate_batch_metrics(batches)
        self.assertEqual(agg["n_batches"], 2)
        self.assertAlmostEqual(agg["mean_equal_weight"], 0.7)
        self.assertAlmostEqual(agg["min"], 0.5)
        self.assertAlmostEqual(agg["mean_sample_weighted"], (0.5 * 10 + 0.9 * 30) / 40)


class ParserTest(unittest.TestCase):
    def _line(self, label: int = 1, bad_index: bool = False) -> str:
        tokens = [str(label)]
        for i in range(1, 129):
            index = i + 1 if (bad_index and i == 10) else i
            tokens.append("{}:{:.6f}".format(index, i * 0.5))
        return " ".join(tokens)

    def test_parse_ok(self) -> None:
        features, label = gas_dataset.parse_dat_line(self._line(), 1, "t")
        self.assertEqual(label, 1)
        self.assertEqual(len(features), 128)
        self.assertAlmostEqual(features[0], 0.5)

    def test_parse_rejects_bad_index(self) -> None:
        with self.assertRaises(gas_dataset.GasDataError):
            gas_dataset.parse_dat_line(self._line(bad_index=True), 1, "t")

    def test_parse_rejects_bad_token_count(self) -> None:
        with self.assertRaises(gas_dataset.GasDataError):
            gas_dataset.parse_dat_line("1 1:0.1", 1, "t")

    def test_parse_rejects_label_out_of_range(self) -> None:
        with self.assertRaises(gas_dataset.GasDataError):
            gas_dataset.parse_dat_line(self._line(label=7), 1, "t")


class HoldoutRuleTest(unittest.TestCase):
    def _unit(self, unit_id: str, labels) -> gas_dataset.UnitRows:
        return gas_dataset.UnitRows(
            unit_id=unit_id,
            path=Path("synthetic") / "{}.dat".format(unit_id),
            file_sha256="0" * 64,
            features=[tuple([0.0] * 128) for _ in labels],
            labels=list(labels),
            row_ids=list(range(len(labels))),
        )

    def test_holdout_counts_and_determinism(self) -> None:
        labels = ([1] * 30 + [2] * 10 + [3] * 5)
        unit = self._unit("gas.batch1", labels)
        rule = {"salt": "test-salt", "fraction": 0.2}
        first = gas_dataset.compute_holdout([unit], rule)
        second = gas_dataset.compute_holdout([unit], rule)
        self.assertEqual(first, second, "留出必须确定可复现")
        selected = first["gas.batch1"]
        self.assertEqual(len(selected), 6 + 2 + 1)  # ceil(0.2*30)+ceil(0.2*10)+ceil(0.2*5)
        # 每类内留出数量符合 ceil 规则
        counts = {}
        for index in selected:
            counts[unit.labels[index]] = counts.get(unit.labels[index], 0) + 1
        self.assertEqual(counts, {1: 6, 2: 2, 3: 1})


@unittest.skipUnless(os.environ.get("ZHIXUN_DATA_ROOT"), "需要 ZHIXUN_DATA_ROOT 的集成用例")
class RealSplitIntegrationTest(unittest.TestCase):
    def test_real_split_counts_and_isolation(self) -> None:
        data_root = gas_dataset.resolve_data_root(None)
        config_path = REPO / "configs" / "data_splits" / "gas.json"
        bundle = gas_dataset.load_gas_split(config_path, data_root)
        self.assertEqual(len(bundle.init_fit), 1349)
        self.assertEqual(len(bundle.init_valid), 1586)
        self.assertEqual(len(bundle.old_domain_audit), 340)
        self.assertEqual(sum(len(e.samples) for e in bundle.dev_events), 2658)
        self.assertEqual(bundle.holdout_by_unit, {"gas.batch1": 90, "gas.batch2": 250})
        check = gas_dataset.verify_bundle_against_config(bundle)
        self.assertEqual(check["status"], "PASS", check["problems"])
        for sample in bundle.init_fit:
            self.assertEqual(len(sample.features), 128)


if __name__ == "__main__":
    unittest.main()
