# -*- coding: utf-8 -*-
"""气体第四轮（r4）离线单测（SYNTHETIC_ONLY；不依赖原始数据）。

覆盖：
1. ``configs/drift/gas_stream_r4.json`` 预注册结构：preset 可执行、菜单引用一致；
   触发/门控/监测/回滚/预算/基线判定与 r1 配置**逐字相同**（r4 只改 fit_rule 预设）；
2. 逐类权重（inverse_sqrt）与先验校准（prior_boost）的数学语义与因果性
   （只从当前拟合池标签计算）；
3. stream driver 的推理校准：只作用于带校准 meta 的候选/晋升冠军；E0 不受影响；
   校准后概率归一、预测由校准后 argmax 决定；
4. 带权重/平滑/焦距的全层续训与官方 ``Model.fit`` 同预算（步数/epoch 相同）、
   mean/scale 冻结、官方 ``Model.load`` 可加载、且与未加权训练结果不同。
"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness.live_stream import ArmModel  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402
from zhixun_engine.tasks.gas import stream_driver as gas_stream_driver  # noqa: E402

BASELINE_DIR = REPO / "outputs" / "d0-1" / "baseline" / "A"
R1_CONFIG = REPO / "configs" / "drift" / "gas_stream_r1.json"
R4_CONFIG = REPO / "configs" / "drift" / "gas_stream_r4.json"
FEATURE_COUNT = 128


def _feature_paths():
    return ["[[\"key\",\"features\"],[\"index\",{}]]".format(index)
            for index in range(FEATURE_COUNT)]


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _strip_notes(value):
    """去掉只作文档说明的 note/source 字段，保留可执行规则语义。"""
    if isinstance(value, dict):
        return {key: _strip_notes(item) for key, item in value.items()
                if key not in ("note", "source", "cost_guard")}
    if isinstance(value, list):
        return [_strip_notes(item) for item in value]
    return value


class R4ConfigPreregistrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r1 = _read(R1_CONFIG)
        cls.r4 = _read(R4_CONFIG)

    def test_identity_and_preregistration(self):
        self.assertEqual(self.r4["config_id"], "gas-stream-r4")
        self.assertEqual(self.r4["task_key"], "A")
        self.assertTrue(self.r4["preregistered"])
        self.assertEqual(self.r4["evidence_class"], "A_SIMULATED")
        self.assertEqual(self.r4["evidence_scope"],
                         "DEV_REPLAY_OBSERVED_BATCHES")
        self.assertEqual(self.r4["source"]["locked_units"],
                         ["gas.batch9", "gas.batch10"])

    def test_rule_semantics_identical_to_r1(self):
        """r4 只允许改 fit_rule/description/config_id；规则语义必须与 r1 一致。"""
        for section in ("trigger_rule", "gate_rule", "monitoring",
                        "rollback_rule", "budget", "baseline_claim",
                        "source"):
            self.assertEqual(_strip_notes(self.r4[section]),
                             _strip_notes(self.r1[section]),
                             "r4 改动了冻结语义段: {}".format(section))
        self.assertEqual(self.r4["decision"]["policy"], "rule")
        self.assertEqual(self.r4["decision"]["menu_actions"],
                         self.r1["decision"]["menu_actions"])
        self.assertTrue(self.r4["qwen"]["enabled"] is False)

    def test_presets_executable_and_menu_consistent(self):
        presets = self.r4["fit_rule"]["presets"]
        self.assertGreaterEqual(len(presets), 2)
        ids = [item["preset_id"] for item in presets]
        self.assertEqual(len(ids), len(set(ids)))
        for item in presets:
            for key in ("preset_id", "description", "epochs", "learning_rate",
                        "batch_size", "seed"):
                self.assertIn(key, item)
            self.assertTrue(item["description"].strip())
            self.assertGreater(int(item["epochs"]), 0)
            self.assertGreater(float(item["learning_rate"]), 0.0)
            if "class_weights" in item:
                spec = item["class_weights"]
                self.assertIn(spec.get("formula"), ("inverse_sqrt", "explicit"))
            if "loss_variant" in item:
                allowed = {"focal_gamma", "label_smoothing"}
                self.assertTrue(set(item["loss_variant"]) <= allowed)
            if "predict_calibration" in item:
                spec = item["predict_calibration"]
                self.assertEqual(spec.get("kind"), "prior_boost")
                self.assertIsInstance(spec.get("tau"), (int, float))
                for value in (spec.get("extra_boost") or {}).values():
                    self.assertGreater(float(value), 0.0)
        menu = self.r4["decision"]["menu_presets"]
        self.assertTrue(set(menu) <= set(ids))
        # 规则路径（trigger→presets[0]）必须与菜单一致
        self.assertEqual(menu[0], ids[0])

    def test_default_preset_has_weights_and_calibration(self):
        preset = self.r4["fit_rule"]["presets"][0]
        self.assertEqual(preset["preset_id"], "ls-invsqrt-calibrated")
        self.assertEqual(preset["class_weights"]["formula"], "inverse_sqrt")
        self.assertEqual(preset["loss_variant"]["label_smoothing"], 0.05)
        self.assertEqual(preset["predict_calibration"]["kind"], "prior_boost")

    def test_fit_rule_sample_scope_unchanged(self):
        """r4 不改变样本规则/容量：max_samples 与 r1 相同。"""
        self.assertEqual(self.r4["fit_rule"]["max_samples"],
                         self.r1["fit_rule"]["max_samples"])
        self.assertEqual(self.r4["fit_rule"]["init_fit_allowed"],
                         self.r1["fit_rule"]["init_fit_allowed"])
        self.assertEqual(self.r4["fit_rule"]["released_events_allowed"],
                         self.r1["fit_rule"]["released_events_allowed"])


class ClassWeightAndCalibrationMathTest(unittest.TestCase):
    def test_balanced_labels_give_unit_weights(self):
        labels = [label for label in gas_stream_driver.GAS_CLASSES for _ in range(50)]
        vector, record = gas_stream_driver._normalized_class_weights(
            {"formula": "inverse_sqrt"}, labels)
        self.assertEqual(len(vector), 6)
        for value in vector:
            self.assertAlmostEqual(value, 1.0, places=9)
        self.assertAlmostEqual(record["mean_normalized"], 1.0)
        self.assertEqual(record["class_counts"],
                         {str(label): 50 for label in gas_stream_driver.GAS_CLASSES})

    def test_minority_class_gets_larger_weight(self):
        labels = ([1] * 100 + [2] * 100 + [3] * 100 + [4] * 100
                  + [5] * 100 + [6] * 10)
        vector, _record = gas_stream_driver._normalized_class_weights(
            {"formula": "inverse_sqrt"}, labels)
        self.assertGreater(vector[5], vector[0])
        self.assertGreater(vector[5], vector[4])
        self.assertAlmostEqual(float(np.mean(vector)), 1.0, places=9)

    def test_multipliers_and_explicit_weights(self):
        labels = [1, 2, 3, 4, 5, 6] * 10
        base, _ = gas_stream_driver._normalized_class_weights(
            {"formula": "inverse_sqrt"}, labels)
        boosted, _ = gas_stream_driver._normalized_class_weights(
            {"formula": "inverse_sqrt", "multipliers": {"6": 3.0}}, labels)
        # 归一化保持逐类均值=1：单类 ×3 后被整体均值吸收，期望 3*6/(5+3)=2.25
        self.assertAlmostEqual(boosted[5] / base[5], 3.0 * 6 / 8, places=9)
        self.assertAlmostEqual(float(np.mean(boosted)), 1.0, places=9)
        explicit, record = gas_stream_driver._normalized_class_weights(
            {"formula": "explicit", "explicit": {"6": 4.0}}, labels)
        self.assertGreater(explicit[5], 1.5)
        self.assertEqual(record["formula"], "explicit")
        # 因果性：同样本只产出同样权重（确定性），与评估批无关
        again, _ = gas_stream_driver._normalized_class_weights(
            {"formula": "inverse_sqrt"}, labels)
        self.assertEqual(base, again)

    def test_prior_boost_formula(self):
        prior = [0.2, 0.2, 0.2, 0.2, 0.2, 0.02]
        boost = gas_stream_driver._prior_boost_vector(
            {"tau": 1.0}, prior)
        for index, value in enumerate(prior):
            self.assertAlmostEqual(boost[index], 1.0 / value, places=9)
        # per_class_tau 覆盖 + extra_boost 乘子
        boosted = gas_stream_driver._prior_boost_vector(
            {"tau": 1.0, "per_class_tau": {"4": 0.0},
             "extra_boost": {"6": 5.0}}, prior)
        self.assertAlmostEqual(boosted[3], 1.0, places=9)
        self.assertAlmostEqual(boosted[5], (1.0 / 0.02) * 5.0, places=9)

    def test_zero_tau_gives_unit_boost(self):
        prior = [0.1, 0.2, 0.3, 0.1, 0.2, 0.1]
        boost = gas_stream_driver._prior_boost_vector({"tau": 0.0}, prior)
        for value in boost:
            self.assertAlmostEqual(value, 1.0, places=12)


class _FakeEngine:
    def __init__(self, probabilities):
        self._probabilities = probabilities

    def predict(self, handle, features, scratch_dir=None):
        return {"probabilities": [list(row) for row in self._probabilities],
                "predictions": [int(np.argmax(row)) + 1
                                for row in self._probabilities]}


class _FakeDriver(gas_stream_driver.GasStreamDriver):
    def __init__(self, probabilities):
        self._fake = _FakeEngine(probabilities)

    def _official_context(self):
        return {"engine": self._fake}

    def load_model(self, model):
        return {"fake": True}


class PredictCalibrationTest(unittest.TestCase):
    def _arm(self, meta):
        return ArmModel(arm_id="E2", artifact_path="unused.npz",
                        sha256="0" * 64, digests={}, meta=meta)

    def test_calibration_boosts_rare_class_and_renormalizes(self):
        driver = _FakeDriver([[0.30, 0.30, 0.05, 0.05, 0.05, 0.25]])
        arm = self._arm({"predict_calibration": {
            "kind": "prior_boost", "tau": 0.3,
            "boost": [1.0, 1.0, 1.0, 1.0, 1.0, 8.0]}})
        prediction = driver.predict(model=arm, features=[[0.0] * FEATURE_COUNT],
                                    sample_ids=["s0"], scratch_dir=".")
        self.assertEqual(prediction.values, [6])
        self.assertAlmostEqual(sum(prediction.probabilities[0]), 1.0, places=12)
        self.assertEqual(prediction.extra["predict_calibration"]["kind"],
                         "prior_boost")

    def test_no_calibration_uses_official_predictions(self):
        driver = _FakeDriver([[0.1, 0.7, 0.05, 0.05, 0.05, 0.05]])
        prediction = driver.predict(model=self._arm({}),
                                    features=[[0.0] * FEATURE_COUNT],
                                    sample_ids=["s0"], scratch_dir=".")
        self.assertEqual(prediction.values, [2])
        self.assertNotIn("predict_calibration", prediction.extra)

    def test_calibration_not_applied_to_uncalibrated_arm(self):
        driver = _FakeDriver([[0.4, 0.2, 0.1, 0.1, 0.1, 0.1]])
        e0 = self._arm({"kind": "E0_STATIC_MLP"})
        e2 = self._arm({"predict_calibration": {
            "kind": "prior_boost", "boost": [1, 1, 1, 1, 1, 20]}})
        first = driver.predict(model=e0, features=[[0.0] * FEATURE_COUNT],
                               sample_ids=["s0"], scratch_dir=".")
        second = driver.predict(model=e2, features=[[0.0] * FEATURE_COUNT],
                                sample_ids=["s0"], scratch_dir=".")
        self.assertEqual(first.values, [1])
        self.assertEqual(second.values, [6])


class WeightedFullLayerTrainingTest(unittest.TestCase):
    def _synthetic_model(self, package, seed=20261112):
        rng = np.random.default_rng(seed)
        n = 360
        x = rng.normal(0.0, 0.5, size=(n, FEATURE_COUNT))
        dims = np.array([1, 2, 3, 4, 5, 0])
        y = np.repeat(dims, n // 6)
        for index in range(n):
            x[index, y[index] % FEATURE_COUNT] += 1.2
        classes = list(mlp_head.CLASS_NAMES)
        model = package.model_class()(
            task="classification", paths=_feature_paths(), classes=classes,
            x=x, y=y, hidden=8, seed=42, learning_rate=0.003, batch_size=128)
        return model, model.params["w1"].copy(), model.mean.copy(), model.scale.copy()

    def test_weighted_fit_same_budget_frozen_scaling_and_loadable(self):
        package = mlp_head.OfficialBaselinePackage(BASELINE_DIR)
        package.require_verified()
        features = [[float(v) for v in row] for row in
                    np.random.default_rng(7).normal(size=(360, FEATURE_COUNT))]
        labels = [label for label in range(1, 7) for _ in range(60)]
        model = package.model_class()(
            task="classification", paths=_feature_paths(),
            classes=list(mlp_head.CLASS_NAMES),
            x=np.asarray(features), y=np.asarray(labels) - 1, hidden=8,
            seed=42, learning_rate=0.003, batch_size=128)
        before = {"steps": int(model.meta["steps"]),
                  "epochs": int(model.meta["epochs"]),
                  "w1": model.params["w1"].copy(),
                  "mean": model.mean.copy(), "scale": model.scale.copy()}
        weights = [0.73, 0.60, 0.91, 0.93, 0.63, 2.19]
        report = mlp_head_strategy.fit_full_layer_weighted(
            model, features, labels, weights, 3,
            focal_gamma=0.0, label_smoothing=0.05)
        self.assertEqual(report["steps_after"],
                         before["steps"] + 3 * math.ceil(360 / 128))
        self.assertEqual(report["epochs_after"], before["epochs"] + 3)
        np.testing.assert_array_equal(model.mean, before["mean"])
        np.testing.assert_array_equal(model.scale, before["scale"])
        for name in ("w1", "b1", "w2", "b2"):
            self.assertFalse(np.array_equal(model.params[name],
                                            np.zeros_like(model.params[name])))
        self.assertFalse(np.array_equal(model.params["w1"], before["w1"]))
        model.validate()
        # 官方 Model.save/load round-trip（cpu-mlp.v1 可加载）
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "candidate.npz"
            model.save(path)
            reloaded = package.model_class().load(path)
            self.assertEqual(int(reloaded.meta["steps"]),
                             int(model.meta["steps"]))
            for name in ("w1", "b1", "w2", "b2"):
                np.testing.assert_array_equal(reloaded.params[name],
                                              model.params[name])

    def test_weighted_and_unweighted_differ(self):
        package = mlp_head.OfficialBaselinePackage(BASELINE_DIR)
        package.require_verified()
        rng = np.random.default_rng(11)
        x = rng.normal(size=(240, FEATURE_COUNT))
        labels = []
        for index in range(240):
            label = (index % 6) + 1
            labels.append(label)
            x[index, label - 1] += 1.5
        weights = [1.0, 1.0, 1.0, 1.0, 1.0, 4.0]

        def _fit(use_weights):
            model = package.model_class()(
                task="classification", paths=_feature_paths(),
                classes=list(mlp_head.CLASS_NAMES),
                x=x, y=np.asarray(labels) - 1, hidden=8, seed=42,
                learning_rate=0.003, batch_size=128)
            mlp_head_strategy.fit_full_layer_weighted(
                model, [list(row) for row in x], labels,
                (weights if use_weights else None), 3)
            return model

        weighted = _fit(True)
        plain = _fit(False)
        self.assertFalse(np.array_equal(weighted.params["w2"],
                                        plain.params["w2"]))
        self.assertEqual(int(weighted.meta["steps"]), int(plain.meta["steps"]))
        self.assertEqual(int(weighted.meta["epochs"]), int(plain.meta["epochs"]))


if __name__ == "__main__":
    unittest.main()
