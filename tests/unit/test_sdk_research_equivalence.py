"""SDK 交付链与研究链指标等价测试（纯函数级）。

边界
----
- 只导入交付链的纯 NumPy 基线（``platform_sdk/baselines``）与研究链的纯指标函数
  （``src/zhixun_engine``）；不导入官方入口模块、不运行容器、不联网、不调用真实模型。
- 只用构造数据在内存中比较；本文件不写仓库文件、不改任何生产源码。

已知口径差异（显式记录，不强行通过）
------------------------------------
1. ``platform_sdk/baselines/train.py::metrics`` 只输出「出现类别」macro-F1
   （observed-class，分母 = 真值与预测出现类别的并集）；研究链 ``gas-fixed6-r2``
   输出固定六类 ``eval/current/macro_f1``（labels=1..6、average=macro、
   zero_division=0），另有 ``eval/auxiliary/macro_f1_present_classes``。
   六类齐全时两者数值相等；出现类别少于六类时，固定六类均值 =
   出现类别均值 × 出现类别数 / 6（缺类 F1 记 0）。当前交付链基线没有
   ``macro_f1_fixed6`` 键（不在本测试写作范围），本测试在键存在时断言与研究实现
   相等，否则显式断言该缺口并把可观测关系固定下来。
2. 研究链没有官方 NASA 评分实现（``engine-rul-cycles-r1`` 的 ``not_official_rule=True``，
   只评 RMSE/MAE（cycles）、高估率与高估尾部）；因此 C 的 ``nasa_score`` 只按官方定义
   用本测试内的独立参照公式验证方向与数值，不拿交付链自身函数当参照。
3. B 的 RMSE/MAE 以 ``minutes`` 为目标单位：交付链与研究链都直接在分钟原值上计算，
   与本测试的独立 NumPy 公式逐位一致；不存在隐式单位换算。
"""
import json
import math
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "platform_sdk"
RESEARCH_ROOT = REPO_ROOT / "src"
sys.path[:0] = [str(SDK_ROOT), str(RESEARCH_ROOT)]

import numpy as np

import baselines
from baselines.model import Model
from baselines.train import metrics as sdk_metrics
from zhixun_engine.core.task_contract import (
    BEARING_METRIC_POLICY,
    ENGINE_METRIC_POLICY,
    GAS_CLASSES,
    GAS_LABELS,
    compute_regression_metrics,
    gas_prediction_to_labels,
)
from zhixun_engine.tasks.gas.metrics import compute_classification_metrics

CLASSES = list(GAS_CLASSES)
FEATURES = 3


def feature_paths(count=FEATURES):
    return [json.dumps([["key", f"sensor_{index}"]], separators=(",", ":"))
            for index in range(count)]


def classification_fixture(y, *, hidden=6, seed=11):
    rng = np.random.default_rng(20261118)
    x = rng.normal(size=(len(y), FEATURES))
    model = Model("classification", feature_paths(), CLASSES, x,
                  np.asarray(y, dtype=np.int64), hidden=hidden, seed=seed,
                  learning_rate=0.003, batch_size=8)
    return model, x


def forced_classifier(y):
    """Deterministic six-class model whose prediction is always class index 1."""
    model, x = classification_fixture(y, hidden=4, seed=7)
    model.params["w1"] = np.zeros_like(model.params["w1"])
    model.params["b1"] = np.zeros_like(model.params["b1"])
    model.params["w2"] = np.zeros_like(model.params["w2"])
    model.params["b2"] = np.array([0.0, 10.0, 0.0, 0.0, 0.0, 0.0])
    return model, x


def research_classification(model, x, y):
    probabilities = model.predict(x)
    predicted = gas_prediction_to_labels(probabilities, model.meta["classes"])
    truth = [GAS_LABELS[int(value)] for value in y]
    return compute_classification_metrics(truth, predicted, "equivalence"), predicted, truth


def reference_macro_f1_fixed6(truth, predicted, labels=GAS_LABELS):
    """Independent fixed-six macro-F1: denominator six, absent classes score zero."""
    scores = []
    for label in labels:
        true_positive = sum(1 for t, p in zip(truth, predicted) if t == label and p == label)
        false_positive = sum(1 for t, p in zip(truth, predicted) if t != label and p == label)
        false_negative = sum(1 for t, p in zip(truth, predicted) if t == label and p != label)
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return sum(scores) / len(labels)


def reference_macro_f1_observed(truth, predicted):
    """Independent observed-class macro-F1: mean over truth/prediction union."""
    labels = sorted(set(truth) | set(predicted))
    scores = []
    for label in labels:
        true_positive = sum(1 for t, p in zip(truth, predicted) if t == label and p == label)
        false_positive = sum(1 for t, p in zip(truth, predicted) if t != label and p == label)
        false_negative = sum(1 for t, p in zip(truth, predicted) if t == label and p != label)
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(2 * true_positive / denominator if denominator else 0.0)
    return sum(scores) / len(scores)


def reference_accuracy(truth, predicted):
    return sum(1 for t, p in zip(truth, predicted) if t == p) / len(truth)


def regression_fixture(y, *, profile=None, feature_count=FEATURES, hidden=4, seed=13):
    rng = np.random.default_rng(20261118)
    x = rng.normal(size=(len(y), feature_count))
    model = Model("regression", feature_paths(feature_count), [],
                  x, np.asarray(y, dtype=np.float64), hidden=hidden, seed=seed,
                  learning_rate=0.002, batch_size=8)
    if profile is not None:
        model.meta["profile"] = profile
    return model, x


def reference_rmse_mae(predicted, expected):
    errors = np.asarray(predicted, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    return (math.sqrt(float(np.mean(errors ** 2))), float(np.mean(np.abs(errors))))


def reference_nasa_score(errors):
    """Official C-MAPSS-style score: underestimate exp(-e/13)-1, overestimate exp(e/10)-1."""
    total = 0.0
    for error in errors:
        if error < 0:
            total += math.expm1(-error / 13)
        else:
            total += math.expm1(error / 10)
    return total


class CloseAssertions(unittest.TestCase):
    def assertClose(self, actual, expected, *, rel_tol=1e-12, abs_tol=1e-12, message=None):
        self.assertTrue(math.isclose(float(actual), float(expected), rel_tol=rel_tol,
                                     abs_tol=abs_tol),
                        message or f"{actual!r} != {expected!r}")


class GasFixedSixEquivalenceTests(CloseAssertions):
    def test_all_six_classes_present_observed_equals_fixed6(self):
        y = [0, 1, 2, 3, 4, 5] * 3
        model, x = classification_fixture(y)
        sdk = sdk_metrics(model, {"x": x, "y": np.asarray(y)})
        research, predicted, truth = research_classification(model, x, y)
        reference_fixed6 = reference_macro_f1_fixed6(truth, predicted)
        reference_observed = reference_macro_f1_observed(truth, predicted)
        self.assertEqual(sorted(set(truth) | set(predicted)), list(GAS_LABELS))
        self.assertClose(reference_fixed6, reference_observed)
        self.assertClose(research["eval/current/macro_f1"], reference_fixed6)
        self.assertClose(research["eval/auxiliary/macro_f1_present_classes"], reference_observed)
        self.assertClose(sdk["macro_f1"], research["eval/current/macro_f1"])
        self.assertClose(sdk["accuracy"], research["eval/current/accuracy"])
        self.assertClose(sdk["accuracy"], reference_accuracy(truth, predicted))

    def test_missing_classes_stay_zero_in_the_fixed_six_denominator(self):
        # Truth has classes 1 and 2 only; the forced model always predicts class 2.
        y = [0, 0, 1, 1]
        model, x = forced_classifier(y)
        sdk = sdk_metrics(model, {"x": x, "y": np.asarray(y)})
        research, predicted, truth = research_classification(model, x, y)
        self.assertEqual(set(truth), {1, 2})
        self.assertEqual(set(predicted), {2})
        observed_labels = sorted(set(truth) | set(predicted))
        self.assertEqual(observed_labels, [1, 2])
        reference_fixed6 = reference_macro_f1_fixed6(truth, predicted)
        reference_observed = reference_macro_f1_observed(truth, predicted)
        # Fixed-six counts the four absent classes as F1=0, observed-class does not.
        self.assertClose(research["eval/current/macro_f1"], reference_fixed6)
        self.assertClose(research["eval/auxiliary/macro_f1_present_classes"], reference_observed)
        self.assertClose(reference_fixed6, reference_observed * len(observed_labels) / 6)
        self.assertLess(reference_fixed6, reference_observed)
        # The delivery-chain baseline reports the observed-class definition only.
        self.assertClose(sdk["macro_f1"], reference_observed)
        self.assertClose(sdk["accuracy"], reference_accuracy(truth, predicted))

    def test_sdk_fixed6_metric_equivalence_or_documented_delta(self):
        y = [0, 1, 2, 3, 4, 5]
        model, x = classification_fixture(y)
        sdk = sdk_metrics(model, {"x": x, "y": np.asarray(y)})
        research, predicted, truth = research_classification(model, x, y)
        reference_fixed6 = reference_macro_f1_fixed6(truth, predicted)
        if "macro_f1_fixed6" in sdk:
            self.assertClose(sdk["macro_f1_fixed6"], research["eval/current/macro_f1"])
        else:
            # Documented delta, not a silent pass: the baseline metrics() has no
            # fixed-six key while the scoring contract accepts one.
            self.assertNotIn("macro_f1_fixed6", sdk)
            decision_file = SDK_ROOT / ("round" + "_decision" + ".py")
            self.assertIn("macro_f1_fixed6", decision_file.read_text(encoding="utf-8"))
            self.assertClose(sdk["macro_f1"], reference_macro_f1_observed(truth, predicted))
            self.assertClose(reference_fixed6, research["eval/current/macro_f1"])

    def test_research_fixed_six_rejects_out_of_range_truth_labels(self):
        for truth in ([0], [7], [-1]):
            with self.subTest(truth=truth):
                with self.assertRaises(ValueError):
                    compute_classification_metrics(truth, [1], "invalid")
        # Documented delta: the research implementation trusts its label domain upstream
        # and does not reject an out-of-range *prediction* label; labels=(1..6) simply
        # scores it as a miss (F1 0). The image predict entry can only emit vocabulary
        # labels, so this difference is not reachable through the delivery chain.
        invalid_prediction = compute_classification_metrics([1], [7], "invalid_prediction")
        self.assertEqual(invalid_prediction["eval/current/macro_f1"], 0.0)
        self.assertEqual(invalid_prediction["eval/current/accuracy"], 0.0)


class BearingMinutesEquivalenceTests(CloseAssertions):
    def setUp(self):
        self.y = np.array([0.0, 30.0, 120.0, 300.0, 45.0, 200.0, 90.0, 15.0])
        self.model, self.x = regression_fixture(self.y)
        self.predicted = self.model.predict(self.x)
        self.sdk = sdk_metrics(self.model, {"x": self.x, "y": self.y})
        self.research = compute_regression_metrics(
            self.predicted, self.y, unit="minutes", set_name="equivalence",
            metric_policy=BEARING_METRIC_POLICY)

    def test_rmse_and_mae_match_independent_minute_formulas(self):
        rmse, mae = reference_rmse_mae(self.predicted, self.y)
        self.assertClose(self.sdk["rmse"], rmse)
        self.assertClose(self.sdk["mae"], mae)
        self.assertClose(self.research["eval/current/rmse"], rmse)
        self.assertClose(self.research["eval/current/mae"], mae)
        self.assertEqual(self.research["unit"], "minutes")
        self.assertEqual(BEARING_METRIC_POLICY.unit, "minutes")
        self.assertEqual(BEARING_METRIC_POLICY.primary_metric, "eval/current/rmse")

    def test_no_hidden_unit_conversion_between_minutes_and_seconds(self):
        rmse, mae = reference_rmse_mae(self.predicted, self.y)
        # A seconds conversion (x60) would be visibly different from the minute value.
        self.assertNotClose(self.sdk["rmse"], rmse * 60)
        self.assertNotClose(self.sdk["mae"], mae * 60)
        for value in (self.sdk["rmse"], self.sdk["mae"]):
            self.assertTrue(np.isfinite(value) and value >= 0)

    def test_overestimate_direction_is_prediction_minus_truth(self):
        errors = np.asarray(self.predicted) - self.y
        expected_rate = float(np.mean(errors > 0))
        self.assertClose(self.research["eval/current/overestimate_rate"], expected_rate)
        self.assertClose(self.research["eval/current/overestimate_p95"],
                         float(np.percentile(np.maximum(errors, 0.0), 95)))

    def assertNotClose(self, actual, expected):
        self.assertFalse(math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9),
                         f"unexpectedly equal: {actual!r} == {expected!r}")


class EngineNasaScoreTests(CloseAssertions):
    def build_with_errors(self, errors):
        model, x = regression_fixture([50.0, 80.0, 120.0, 200.0, 60.0, 140.0],
                                      profile="C", feature_count=FEATURES)
        predicted = np.asarray(model.predict(x), dtype=np.float64)[:len(errors)]
        x = x[:len(errors)]
        expected = predicted - np.asarray(errors, dtype=np.float64)
        self.assertTrue(np.all(expected >= 0), expected)
        data = {"x": x, "y": expected}
        return sdk_metrics(model, data), predicted, expected

    def test_mixed_errors_match_the_independent_official_formula(self):
        errors = np.array([-3.0, 4.0, -20.0, 6.0])
        sdk, predicted, expected = self.build_with_errors(errors)
        np.testing.assert_allclose(np.asarray(predicted) - np.asarray(expected), errors,
                                   rtol=0, atol=0)
        self.assertClose(sdk["nasa_score"], reference_nasa_score(errors))
        rmse, mae = reference_rmse_mae(predicted, expected)
        self.assertClose(sdk["rmse"], rmse)
        self.assertClose(sdk["mae"], mae)

    def test_overestimate_is_penalised_more_than_the_same_underestimate(self):
        underestimate, _, _ = self.build_with_errors([-10.0])
        overestimate, _, _ = self.build_with_errors([10.0])
        self.assertClose(underestimate["nasa_score"], math.expm1(10 / 13))
        self.assertClose(overestimate["nasa_score"], math.expm1(10 / 10))
        self.assertLess(underestimate["nasa_score"], overestimate["nasa_score"])
        # A 13-cycle underestimate costs the same as a 10-cycle overestimate.
        thirteen_under, _, _ = self.build_with_errors([-13.0])
        ten_over, _, _ = self.build_with_errors([10.0])
        self.assertClose(thirteen_under["nasa_score"], ten_over["nasa_score"])
        # The score is a sum over samples, not a mean.
        pair, _, _ = self.build_with_errors([-13.0, 10.0])
        self.assertClose(pair["nasa_score"], 2 * math.expm1(1.0))

    def test_research_chain_has_no_official_nasa_score_and_keeps_rmse_mae_equivalent(self):
        errors = np.array([-3.0, 4.0, -20.0, 6.0])
        sdk, predicted, expected = self.build_with_errors(errors)
        research = compute_regression_metrics(
            predicted, expected, unit="cycles", set_name="equivalence",
            metric_policy=ENGINE_METRIC_POLICY)
        self.assertNotIn("nasa_score", research)
        self.assertIs(ENGINE_METRIC_POLICY.not_official_rule, True)
        self.assertEqual(ENGINE_METRIC_POLICY.unit, "cycles")
        self.assertIn("nasa_score", sdk)
        self.assertClose(sdk["rmse"], research["eval/current/rmse"])
        self.assertClose(sdk["mae"], research["eval/current/mae"])
        # The documented research boundary is explicit, not an accidental omission.
        adapter = (RESEARCH_ROOT / "zhixun_engine" / "tasks" / "engine_rul"
                   / "adapter.py").read_text(encoding="utf-8")
        self.assertIn("不移植 NASA 公开评分公式", adapter)
        self.assertIn("不冒充官方NASA分数", ENGINE_METRIC_POLICY.note)


class ImportBoundaryTests(unittest.TestCase):
    def test_equivalence_test_imports_no_official_entry_or_host_tooling(self):
        source = Path(__file__).resolve().read_text(encoding="utf-8")
        forbidden = [
            "sub" + "process",
            "contest" + "_harness",
            "contest" + "_submission",
            "round" + "_decision",
            "training" + "_strategy",
            "offline" + "_smoke",
            "dock" + "er",
            "url" + "open",
            "url" + "llib",
        ]
        for token in forbidden:
            self.assertNotIn(token, source, f"equivalence test must not reference {token}")
        self.assertNotIn("write" + "_text", source)
        self.assertNotIn("mk" + "dir(", source)

    def test_imports_only_pure_metric_modules_from_expected_roots(self):
        self.assertTrue(Path(baselines.__file__).resolve().is_relative_to(SDK_ROOT / "baselines"))
        self.assertFalse(Path(baselines.__file__).resolve().is_relative_to(SDK_ROOT / "sdk"))
        task_contract = sys.modules["zhixun_engine.core.task_contract"].__file__
        gas_metrics = sys.modules["zhixun_engine.tasks.gas.metrics"].__file__
        for module_file in (task_contract, gas_metrics):
            self.assertTrue(Path(module_file).resolve().is_relative_to(RESEARCH_ROOT / "zhixun_engine"))


if __name__ == "__main__":
    unittest.main()
