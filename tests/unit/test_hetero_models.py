"""T11 异构与树模型对照的合成单测（不依赖原始数据）。

覆盖：
- 气体 batch .dat 解析、冻结气体指标口径、XGBoost 可训练/可预测/确定性、训练标签 0/1 基兼容；
- 轴承 34 维官方顺序特征向量、树回归非负输出、确定性、锁定轴承常量；
- 发动机单周期 24 维顺序（sensors→settings）、30 周期摘要 170 维窗口构造（按整机分组、
  逐周期一行）、树回归非负/确定性、逐整机指标。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.bearing import tree_regressor as btree  # noqa: E402
from zhixun_engine.tasks.bearing import training as btrain  # noqa: E402
from zhixun_engine.tasks.engine_rul import tree_regressor as etree  # noqa: E402
from zhixun_engine.tasks.engine_rul import window as wd  # noqa: E402
from zhixun_engine.tasks.gas import xgboost_model as xgbm  # noqa: E402

SMALL_XGB = {
    "objective": "multi:softprob",
    "num_class": 6,
    "n_estimators": 10,
    "max_depth": 2,
    "learning_rate": 0.3,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": 42,
    "verbosity": 0,
}
SMALL_TREE = {
    "objective": "reg:squarederror",
    "n_estimators": 10,
    "max_depth": 2,
    "learning_rate": 0.3,
    "tree_method": "hist",
    "n_jobs": 1,
    "random_state": 42,
}


def _write_gas_batch(path: Path, labels) -> None:
    lines = []
    for row_index, label in enumerate(labels):
        tokens = [str(label)]
        for feature_index in range(1, 129):
            tokens.append("{}:{:.6f}".format(feature_index, (row_index + feature_index) / 100.0))
        lines.append(" ".join(tokens))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class GasXgboostTest(unittest.TestCase):
    def test_load_batch_parses_features_and_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_gas_batch(
                root / xgbm.SOURCE_SUBDIR / "batch4.dat", labels=[1, 4, 6]
            )
            loaded = xgbm.load_batch(root, 4)
            self.assertEqual(loaded["rows"], 3)
            self.assertEqual(loaded["x"].shape, (3, 128))
            self.assertEqual(loaded["y"].tolist(), [1, 4, 6])
            self.assertAlmostEqual(loaded["x"][0, 0], 0.01, places=9)
            self.assertAlmostEqual(loaded["x"][2, 127], (2 + 128) / 100.0, places=9)
            with self.assertRaises(Exception):
                xgbm.load_batch(root, 9)
            with self.assertRaises(Exception):
                xgbm.load_batch(root, 10)

    def test_frozen_gas_metrics_definition(self):
        truth = [1, 1, 4, 4, 4, 6]
        predicted = [1, 4, 4, 6, 6, 4]
        metrics = xgbm.frozen_gas_metrics(truth, predicted, batch="synthetic")
        # support4 = 3/6; predicted4 = 3; CM[4][4] = 1 -> precision 1/3
        self.assertAlmostEqual(metrics["support_share_c4"], 0.5, places=12)
        self.assertAlmostEqual(metrics["precision_c4"], 1.0 / 3.0, places=12)
        # 非 class4 真值中预测为 4 的：sample0(1->4)、sample5(6->4) -> 2/(6-3)
        self.assertAlmostEqual(metrics["false_alarm_rate_c4"], 2.0 / 3.0, places=12)
        self.assertAlmostEqual(metrics["recall_c4"], 1.0 / 3.0, places=12)
        self.assertEqual(metrics["cm_4_1"], 0)
        self.assertEqual(metrics["cm_6_4"] if "cm_6_4" in metrics else 0, 0)
        # 固定六类 macro-F1（zero_division=0）应由混淆矩阵直接计算
        f1_values = []
        for label in xgbm.GAS_CLASSES:
            tp = sum(1 for t, p in zip(truth, predicted) if t == label and p == label)
            support = sum(1 for t in truth if t == label)
            predicted_support = sum(1 for p in predicted if p == label)
            denominator = support + predicted_support
            f1_values.append(2 * tp / denominator if denominator else 0.0)
        self.assertAlmostEqual(metrics["macro_f1"], float(np.mean(f1_values)), places=12)

    def test_train_predict_determinism_and_label_bases(self):
        rng = np.random.default_rng(7)
        x = rng.normal(size=(60, 128))
        y = np.repeat(np.arange(1, 7), 10)
        trained = xgbm.train_xgb(x, y, params=SMALL_XGB)
        probabilities = xgbm.predict_proba(trained["model"], x)
        self.assertEqual(probabilities.shape, (60, 6))
        self.assertAlmostEqual(float(probabilities.sum(axis=1).min()), 1.0, places=5)
        labels = xgbm.predict_labels(trained["model"], x)
        self.assertTrue(set(labels.tolist()).issubset(set(xgbm.GAS_CLASSES)))
        # 0-based labels are accepted and equivalent for prediction shape
        trained_zero = xgbm.train_xgb(x, y - 1, params=SMALL_XGB)
        self.assertEqual(xgbm.predict_labels(trained_zero["model"], x).shape, (60,))
        determinism = xgbm.determinism_check(x, y, repeats=2)
        self.assertTrue(determinism["predictions_equal"])
        self.assertIn("fit_seconds", trained)
        self.assertIn("peak_rss_bytes", trained)

    def test_model_identity_fields(self):
        identity = xgbm.model_identity()
        self.assertEqual(identity["library"], "xgboost")
        self.assertEqual(identity["seed"], 42)
        self.assertEqual(identity["cpu_threads"], 1)
        self.assertIn("n_estimators", identity["params"])


def _bearing_record(snapshot: int, bearing: str = "Bearing1_1", scale: float = 1.0):
    features = {}
    for channel_index, channel in enumerate(btrain.BEARING_CHANNELS):
        features[channel] = {
            field: scale * (10.0 * channel_index + field_index + 1) + snapshot
            for field_index, field in enumerate(sorted(btrain.BEARING_FIELDS))
        }
    return {
        "id": "xjtu_{}_s{:06d}".format(bearing, snapshot),
        "inputs": {"features": features},
        "answer": float(100 - snapshot),
        "meta": {"bearing": bearing, "snapshot": snapshot},
    }


class BearingTreeTest(unittest.TestCase):
    def test_feature_vector_official_order(self):
        record = _bearing_record(1)
        vector = btree.feature_vector(record)
        self.assertEqual(len(vector), btree.FEATURE_COUNT)
        # 前 17 维是 horizontal（按字段名排序），后 17 维是 vertical
        horizontal_fields = sorted(btrain.BEARING_FIELDS)
        for field_index, field in enumerate(horizontal_fields):
            self.assertAlmostEqual(
                vector[field_index], record["inputs"]["features"]["horizontal"][field],
                places=12,
            )
            self.assertAlmostEqual(
                vector[17 + field_index],
                record["inputs"]["features"]["vertical"][field],
                places=12,
            )

    def test_tree_train_predict_determinism(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(40, btree.FEATURE_COUNT))
        y = np.linspace(10.0, 200.0, len(x))
        trained = btree.train_tree(x, y, params=SMALL_TREE)
        predictions = btree.predict_nonneg(trained["model"], x)
        self.assertTrue(np.all(predictions >= 0))
        determinism = btree.determinism_check(x, y, repeats=2)
        self.assertTrue(determinism["predictions_equal"])
        metrics = btree.metrics(predictions, y)
        self.assertEqual(metrics["target_unit"], "minutes")
        self.assertEqual(btree.LOCKED_BEARING, "Bearing3_5")


def _engine_record(subset, unit, cycle, sensors_value=1.0, settings=(0.0, 0.0, 100.0)):
    return {
        "id": "{}_{}_u{:04d}_c{:05d}".format(subset.lower(), "train", unit, cycle),
        "inputs": {
            "settings": [float(value) for value in settings],
            "sensors": [float(sensors_value)] * 21,
        },
        "answer": int(5 - cycle),
        "meta": {
            "source_subset": subset,
            "source_split": "train",
            "unit": int(unit),
            "cycle": int(cycle),
            "role": "init_fit",
            "event_id": None,
        },
    }


class EngineTreeTest(unittest.TestCase):
    def test_single_cycle_vector_order(self):
        record = _engine_record("FD001", 1, 1, sensors_value=111.0, settings=(7.0, 8.0, 9.0))
        vector = etree.single_cycle_vector(record)
        self.assertEqual(len(vector), etree.SINGLE_FEATURE_COUNT)
        self.assertEqual(vector[0], 111.0)  # sensors 在前
        self.assertEqual(vector[21:], [7.0, 8.0, 9.0])  # settings 在后

    def test_window_summary_dataset_construction(self):
        records = []
        for unit in (1, 2):
            for cycle in range(1, 6):
                records.append(_engine_record("FD001", unit, cycle, sensors_value=float(unit)))
        built = etree.windows_from_records(records, role="init_fit")
        self.assertEqual(built["x"].shape, (10, etree.SUMMARY_FEATURE_COUNT))  # 每周期一窗
        self.assertEqual(len(built["units"]), 2)
        self.assertEqual(built["y"].tolist()[:5], [4.0, 3.0, 2.0, 1.0, 0.0])
        rows = built["rows"]
        self.assertEqual(rows[0]["end_cycle"], 1)
        self.assertEqual(rows[0]["valid_len"], 1)
        self.assertTrue(rows[0]["is_short"])
        self.assertTrue(all(row["subset"] == "FD001" for row in rows))
        # 窗口摘要维度契约与 window.py 一致
        self.assertEqual(etree.SUMMARY_FEATURE_COUNT, wd.SUMMARY_DIM)

    def test_tree_train_predict_and_group_metrics(self):
        rng = np.random.default_rng(13)
        x = rng.normal(size=(40, etree.SUMMARY_FEATURE_COUNT))
        y = np.linspace(5.0, 100.0, len(x))
        trained = etree.train_tree(x, y, params=SMALL_TREE)
        predictions = etree.predict_nonneg(trained["model"], x)
        self.assertTrue(np.all(predictions >= 0))
        groups = ["FD001"] * 20 + ["FD002"] * 20
        table = etree.group_metrics(predictions, y, groups)
        self.assertEqual([row["group"] for row in table], ["FD001", "FD002"])
        self.assertEqual(sum(row["count"] for row in table), 40)
        metrics = etree.metrics(predictions, y)
        self.assertEqual(metrics["target_unit"], "cycles")
        self.assertTrue(etree.determinism_check(x, y, repeats=2)["predictions_equal"])


if __name__ == "__main__":
    unittest.main()
