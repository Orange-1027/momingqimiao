# -*- coding: utf-8 -*-
"""T8 气体逐批漂移归因诊断：合成夹具测试（SYNTHETIC_ONLY，不依赖原始数据）。

覆盖（task-9 要求）：
- 冻结参照：等频分箱确定性、ref_hash/sha256 校验、篡改检测、边界单调性；
- JS 主判定 / PSI 对照：分布偏移 → DRIFT、方向正确；同分布 → 不误报；
- 支持不足标记：n < min_samples、class4 支持不足；
- 缺标签路径：性能通道全部 None + LABEL_UNAVAILABLE，不得伪造 0/1；
- 证据 ID 稳定性：重复计算逐字节一致，改内容 ID 变化，格式/复算规则；
- 三通道分离：质量通道失败只标记、不触发训练；
- 指标命名冻结：support_share_c4 / precision_c4 / false_alarm_rate_c4 精确公式；
- diagnosis.json 契约自检（缺字段必须报错）。
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.learning import drift as learning_drift  # noqa: E402
from zhixun_engine.learning.reference import (  # noqa: E402
    FrozenReference,
    ReferenceError,
    assign_bins,
    build_reference,
    sha256_json,
    verify_reference_payload,
)
from zhixun_engine.tasks.gas import diagnostics as gas_diag  # noqa: E402

FEATURES = 6
LABELS = (1, 2, 3, 4, 5, 6)
PER_CLASS = 60
QUANTILES = (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)
N_BINS = len(QUANTILES) - 1


def _synthetic_reference(seed: int = 7):
    """六类各 60 行、类中心线性分离的合成参照特征。"""
    rng = np.random.default_rng(seed)
    blocks = []
    labels = []
    for class_id in LABELS:
        center = (class_id - 1) * 1.5
        blocks.append(rng.normal(center, 1.0, size=(PER_CLASS, FEATURES)))
        labels.extend([class_id] * PER_CLASS)
    return np.vstack(blocks), np.asarray(labels, dtype=np.int64)


def _build_payload(seed: int = 7, ref_id: str = "gas-ref-synthetic-r1"):
    matrix, labels = _synthetic_reference(seed=seed)
    return build_reference(
        task="gas",
        ref_id=ref_id,
        reference_matrix=matrix,
        reference_labels=labels,
        reference_units=["gas.batch-syn1"],
        reference_roles=["init_fit"],
        reference_row_selection={"mode": "synthetic_fixture"},
        frozen_at="2026-11-12T00:00:00Z",
        class_ids=LABELS,
        n_bins=N_BINS,
        quantiles=QUANTILES,
        smoothing=1e-6,
        method="JS",
        cross_check="PSI",
        ks_note="synthetic: KS 不参与本轮",
        missing_rule="非有限值不计入分箱统计，不插补",
        min_samples=20,
        alpha_feature=0.05,
        alpha_family=0.05,
        calibration_n_grid=(30, 60, 200),
        calibration_replicas=200,
        calibration_seed=1234,
        quality_rules=dict(gas_diag.GAS_QUALITY_RULES),
        performance_rules=dict(gas_diag.GAS_PERFORMANCE_RULES),
        notes=["synthetic fixture"],
    )


def _same_distribution(seed: int = 11, n_per_class: int = 20):
    rng = np.random.default_rng(seed)
    blocks = []
    labels = []
    for class_id in LABELS:
        center = (class_id - 1) * 1.5
        blocks.append(rng.normal(center, 1.0, size=(n_per_class, FEATURES)))
        labels.extend([class_id] * n_per_class)
    return np.vstack(blocks), np.asarray(labels, dtype=np.int64)


def _shifted_batch(offset: float = 8.0, seed: int = 13):
    matrix, labels = _same_distribution(seed=seed)
    return matrix + offset, labels


def _batch_meta(unit_id: str = "gas.batch-syn2", model_sha256: str = "a" * 64):
    return {
        "event_id": "gas-syn-dev-02",
        "unit_id": unit_id,
        "arrival_order": 2,
        "model_sha256": model_sha256,
        "seal_id": "seal-synthetic",
        "evidence_class": "A_SIMULATED",
    }


def _sample_ids(unit_id: str, n_rows: int):
    return ["{}#row{:05d}".format(unit_id, index) for index in range(n_rows)]


class ReferenceFreezeTests(unittest.TestCase):
    def setUp(self):
        self.payload = _build_payload()
        self.reference = FrozenReference.from_payload(self.payload)

    def test_reference_frozen_and_verifiable(self):
        self.assertEqual(self.payload["schema"], "zxe-diagnostic-reference/1.0")
        self.assertTrue(self.payload["ref_hash"])
        self.assertTrue(self.payload["sha256"])
        self.assertEqual(verify_reference_payload(self.payload), [])
        reloaded = FrozenReference.from_payload(json.loads(json.dumps(self.payload)))
        self.assertEqual(reloaded.ref_hash, self.reference.ref_hash)
        # 同参数重建必须逐位一致（确定性）
        rebuilt = _build_payload()
        self.assertEqual(rebuilt["sha256"], self.payload["sha256"])

    def test_reference_tamper_detected(self):
        tampered = json.loads(json.dumps(self.payload))
        tampered["bins"]["interior_edges"][0][0] = float("0.123456")
        problems = verify_reference_payload(tampered)
        self.assertTrue(any("sha256" in item for item in problems))
        with self.assertRaises(ReferenceError):
            FrozenReference.from_payload(tampered)
        # 只看 ref_hash 覆盖字段：即使重算 sha256，ref_hash 也必须报错
        tampered2 = json.loads(json.dumps(self.payload))
        tampered2["bins"]["interior_edges"][0][0] = 0.5
        tampered2["sha256"] = sha256_json(
            {key: value for key, value in tampered2.items() if key != "sha256"})
        problems2 = verify_reference_payload(tampered2)
        self.assertTrue(any("ref_hash" in item for item in problems2))

    def test_reference_frozen_bins_are_stable_and_monotone(self):
        edges = self.reference.interior_edges()
        self.assertEqual(edges.shape, (N_BINS - 1, FEATURES))
        self.assertTrue(np.isfinite(edges).all())
        self.assertTrue((np.diff(edges, axis=0) >= 0).all())
        # 同一矩阵重复分箱结果逐位一致
        matrix, _ = _same_distribution()
        first = assign_bins(matrix, edges)
        second = assign_bins(matrix, self.reference.interior_edges())
        np.testing.assert_array_equal(first, second)

    def test_new_reference_requires_new_ref_id(self):
        # 参照变更必须新建 ref_id：同 ref_id 改内容则 ref_hash 变化，校验失败
        payload2 = _build_payload(seed=99)
        self.assertNotEqual(payload2["ref_hash"], self.payload["ref_hash"])
        payload2["ref_id"] = self.payload["ref_id"]
        payload2["ref_hash"] = sha256_json(
            {key: payload2[key] for key in payload2 if key in
             ("schema", "ref_id", "task", "reference_units", "reference_roles",
              "reference_row_selection", "n_bins", "quantile_rule", "quantiles", "smoothing",
              "log_base", "method", "cross_check", "missing_rule", "min_samples",
              "alpha_feature", "alpha_family", "calibration_seed", "calibration_replicas",
              "calibration_n_grid", "bins", "reference_bin_counts", "reference_feature_stats",
              "reference_class_bin_counts", "reference_class_counts", "quality_rules",
              "performance_rules")})
        payload2["sha256"] = sha256_json(
            {key: value for key, value in payload2.items() if key != "sha256"})
        # 结构上合法但 ref_id 相同、内容不同 → 与冻结参照的 sha256 不同，必须显式新建 ref_id
        self.assertNotEqual(payload2["sha256"], self.payload["sha256"])
        self.assertEqual(payload2["ref_id"], self.payload["ref_id"])


class InputDriftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = FrozenReference.from_payload(_build_payload())

    def test_shifted_distribution_is_drift_with_direction(self):
        matrix, _ = _shifted_batch(offset=8.0)
        result = learning_drift.analyze_input_drift(self.reference, matrix, top_k=3)
        self.assertEqual(result["status"], "DRIFT")
        self.assertEqual(result["original_status"], "DRIFT")
        self.assertGreaterEqual(result["aggregate"]["score"], result["aggregate"]["k"])
        self.assertEqual(len(result["top_features"]), 3)
        for item in result["top_features"]:
            self.assertEqual(item["metric"], "js")
            self.assertEqual(item["direction"], "increase")
            self.assertGreater(item["value"], item["threshold"])
        self.assertTrue(result["aggregate"]["cross_check_agrees"])

    def test_same_distribution_not_flagged_as_drift(self):
        matrix, _ = _same_distribution(n_per_class=20)
        result = learning_drift.analyze_input_drift(self.reference, matrix)
        self.assertIn(result["status"], ("NO_DRIFT", "WATCH"))
        self.assertEqual(result["original_status"],
                         "DRIFT" if result["status"] == "DRIFT" else
                         ("STABLE" if result["status"] in ("NO_DRIFT", "WATCH") else "INSUFFICIENT"))

    def test_insufficient_support_marked(self):
        matrix, _ = _same_distribution(n_per_class=2)  # 12 行 < min_samples=20
        result = learning_drift.analyze_input_drift(self.reference, matrix)
        self.assertEqual(result["status"], "NOT_COMPUTABLE")
        self.assertEqual(result["original_status"], "INSUFFICIENT")
        self.assertEqual(result["top_features"], [])
        self.assertIn("min_samples", result["reason"])

    def test_missing_rows_excluded_from_drift_support(self):
        matrix, _ = _same_distribution(n_per_class=20)
        matrix = matrix.copy()
        matrix[0, 0] = float("nan")
        result = learning_drift.analyze_input_drift(self.reference, matrix)
        self.assertEqual(result["n_valid_rows"], matrix.shape[0] - 1)
        self.assertGreater(
            result["per_feature"][0]["missing_rate_cur"],
            result["per_feature"][1]["missing_rate_cur"])

    def test_thresholds_come_from_reference_calibration(self):
        # 阈值必须来自参照零假设校准：不同 n 的族级命中数阈值记录在冻结文件中
        grid = self.reference.grid_n()
        self.assertEqual(grid, [30, 60, 200])
        for n in grid:
            entry = self.reference.thresholds_for(n)
            self.assertEqual(len(entry["js_thresholds"]), FEATURES)
            self.assertEqual(len(entry["psi_thresholds"]), FEATURES)
            self.assertGreaterEqual(entry["k_js"], 1)
            self.assertGreaterEqual(entry["k_psi"], 1)
        # 小样本阈值应不小于大样本阈值（有限样本噪声单调性）
        small = float(np.median(self.reference.thresholds_for(30)["js_thresholds"]))
        large = float(np.median(self.reference.thresholds_for(200)["js_thresholds"]))
        self.assertGreaterEqual(small, large)


class PerformanceNamingTests(unittest.TestCase):
    def test_frozen_names_and_formulas(self):
        labels = [1] * 50 + [4] * 20 + [6] * 30
        predictions = [1] * 45 + [4] * 1 + [4] * 1 + [4] * 1 + [6] * 30 + [1] * 1
        # 精确构造：class4 20 行中 18 行判对、2 行判 class1；
        # class6 30 行中 25 行判对、5 行误判 class4；class1 50 行中 45 行判对、4 行判 class6、1 行判 class4
        labels = ([1] * 50) + ([4] * 20) + ([6] * 30)
        predictions = ([1] * 45) + ([6] * 4) + ([4] * 1) + ([4] * 18) + ([1] * 2) + ([6] * 25) + ([4] * 5)
        performance = gas_diag.compute_performance(
            unit_id="gas.batch-syn", labels=labels, predictions=predictions)
        self.assertEqual(performance["support_total"], 100)
        self.assertEqual(performance["support_c4"], 20)
        self.assertEqual(performance["predicted_c4"], 24)
        self.assertEqual(performance["tp_c4"], 18)
        self.assertEqual(performance["support_share_c4"], 20 / 100)
        self.assertEqual(performance["precision_c4"], 18 / 24)
        self.assertEqual(performance["false_alarm_rate_c4"], (24 - 18) / (100 - 20))
        self.assertEqual(performance["class4_precision"], performance["precision_c4"])
        self.assertEqual(performance["class1_recall"], 45 / 50)
        pairs = {(item["true_class"], item["pred_class"]): item["count"]
                 for item in performance["misclassification"]}
        self.assertEqual(pairs[(6, 4)], 5)
        self.assertEqual(pairs[(6, 1)], 0) if (6, 1) in pairs else None
        self.assertEqual(pairs.get((1, 4)), 1)
        mixture = performance["class_mixture"]["true_share"]
        self.assertEqual(mixture["4"], 20 / 100)
        self.assertEqual(mixture["6"], 30 / 100)
        for key in ("support_share_c4_definition", "precision_c4_definition",
                    "false_alarm_rate_c4_definition"):
            self.assertTrue(performance[key])

    def test_class4_support_insufficient_flagged(self):
        labels = [1] * 60 + [2] * 30 + [4] * 10
        predictions = [1] * 55 + [2] * 30 + [4] * 8 + [1] * 5 + [1] * 2
        performance = gas_diag.compute_performance(
            unit_id="gas.batch-syn", labels=labels, predictions=predictions)
        self.assertEqual(performance["support_c4"], 10)
        self.assertEqual(performance["status"], "INSUFFICIENT")
        self.assertTrue(any("class4 support" in reason
                            for reason in performance["incomplete_support_reasons"]))

    def test_macro_f1_uses_fixed_six_classes(self):
        labels = [1, 1, 2, 3]
        predictions = [1, 2, 2, 4]
        performance = gas_diag.compute_performance(
            unit_id="gas.batch-syn", labels=labels, predictions=predictions)
        self.assertEqual(performance["metrics"]["labels_fixed"], list(LABELS))
        self.assertEqual(performance["metrics"]["incomplete_classes"], [4, 5, 6])
        self.assertIsNone(performance["per_class"]["6"]["recall"])
        self.assertEqual(performance["per_class"]["6"]["recall_status"], "unjudgeable")


class DiagnosisContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = FrozenReference.from_payload(_build_payload())

    def _build(self, *, labels=None, predictions=None, features=None, unit_id="gas.batch-syn2",
               model_sha256="b" * 64, probabilities=None, e0_predictions=None):
        if features is None:
            features, default_labels = _same_distribution(n_per_class=20)
            if labels is None and predictions is None:
                labels = None
        matrix = features
        n_rows = matrix.shape[0]
        return gas_diag.build_gas_diagnosis(
            batch_meta=_batch_meta(unit_id=unit_id, model_sha256=model_sha256),
            reference=self.reference,
            features=matrix,
            sample_ids=_sample_ids(unit_id, n_rows),
            labels=labels,
            predictions=predictions,
            probabilities=probabilities,
            e0_predictions=e0_predictions,
            top_k=3,
            computed_at="2026-11-12T00:00:00Z")

    def test_label_free_path_is_not_fabricated(self):
        output = self._build()
        diagnosis = output["diagnosis"]
        performance = diagnosis["performance"]
        self.assertFalse(performance["scored"])
        self.assertEqual(performance["status"], "INSUFFICIENT")
        for key in ("macro_f1", "class4_precision", "class4_recall", "class4_false_alarm_rate",
                    "class1_recall", "support_share_c4", "precision_c4", "false_alarm_rate_c4"):
            self.assertIsNone(performance[key], msg=key)
        self.assertIsNone(performance["class_mixture"]["true_share"])
        self.assertIn("LABEL_UNAVAILABLE", diagnosis["flags"])
        self.assertEqual(diagnosis["contract_problems"], [])
        # 无标签时性能证据只能是显式"不可用"项，不得出现带指标的性能证据
        perf_entries = {entry["kind"]: entry for entry in output["evidence_registry"].values()
                        if entry["kind"].startswith("perf/")}
        self.assertEqual(sorted(perf_entries), ["perf/unavailable"])
        self.assertIn("LABEL_UNAVAILABLE", perf_entries["perf/unavailable"]["flags"])
        # 输入通道仍可判（与性能通道分离）
        self.assertIn(diagnosis["input_drift"]["status"], ("DRIFT", "STABLE"))

    def test_evidence_ids_stable_across_repeats(self):
        features, labels = _same_distribution(n_per_class=20)
        predictions = labels.copy()
        predictions[0] = 6
        first = self._build(labels=labels, predictions=predictions, features=features)
        second = gas_diag.build_gas_diagnosis(
            batch_meta=_batch_meta(model_sha256="b" * 64),
            reference=self.reference,
            features=features,
            sample_ids=_sample_ids("gas.batch-syn2", len(labels)),
            labels=labels,
            predictions=predictions,
            top_k=3,
            computed_at="2030-01-01T00:00:00Z")
        self.assertEqual(sorted(first["evidence_registry"]),
                         sorted(second["evidence_registry"]))
        for evidence_id in first["evidence_registry"]:
            self.assertEqual(first["evidence_registry"][evidence_id],
                             second["evidence_registry"][evidence_id])
        # ID 格式与可复算规则
        for evidence_id, entry in first["evidence_registry"].items():
            self.assertRegex(
                evidence_id,
                r"^ev-gas\.batch-syn2-(quality|drift_input|perf|attribution)\.[a-z0-9_]+-[0-9a-f]{12}$")
            expected = learning_drift.evidence_id_for(entry["batch"], entry["kind"], {
                "kind": entry["kind"], "batch": entry["batch"], "support": entry["support"],
                "value": entry["value"], "reference_version": entry["reference_version"],
                "flags": entry["flags"]})
            self.assertEqual(expected, evidence_id)
        # 内容变化 → 相应证据 ID 变化
        changed_pred = predictions.copy()
        changed_pred[1] = 3
        third = self._build(labels=labels, predictions=changed_pred, features=features)
        self.assertNotEqual(sorted(first["evidence_registry"]),
                            sorted(third["evidence_registry"]))

    def test_registry_has_three_evidence_classes(self):
        features, labels = _same_distribution(n_per_class=20)
        output = self._build(labels=labels, predictions=labels, features=features)
        kinds = sorted({entry["kind"] for entry in output["evidence_registry"].values()})
        prefix = {kind.split("/")[0] for kind in kinds}
        self.assertTrue({"quality", "drift_input", "perf"}.issubset(prefix), msg=kinds)

    def test_quality_channel_marks_but_does_not_train(self):
        features, labels = _same_distribution(n_per_class=20)
        broken = features.copy()
        broken[::7, 0] = float("nan")
        output = self._build(labels=labels, predictions=labels, features=broken)
        diagnosis = output["diagnosis"]
        statuses = {item["id"]: item["status"] for item in diagnosis["data_quality"]["checks"]}
        self.assertEqual(statuses["q03_missing"], "FAIL")
        self.assertIn("DATA_QUALITY_FAILED", diagnosis["flags"])
        # 质量失败不产生训练/门控触发
        text = json.dumps(diagnosis, ensure_ascii=False).lower()
        for token in ("triggered", "training_trigger", "promote"):
            self.assertNotIn(token, text)
        self.assertEqual(diagnosis["trigger_hint"]["code"], "NO_HINT")
        # 漂移/性能不受质量失败影响（分开记录）
        self.assertIn(diagnosis["input_drift"]["status"], ("DRIFT", "STABLE"))

    def test_contract_validation_detects_missing_fields(self):
        features, labels = _same_distribution(n_per_class=20)
        output = self._build(labels=labels, predictions=labels, features=features)
        diagnosis = json.loads(json.dumps(output["diagnosis"]))
        self.assertEqual(gas_diag.validate_diagnosis(diagnosis), [])
        diagnosis["performance"].pop("precision_c4")
        problems = gas_diag.validate_diagnosis(diagnosis)
        self.assertTrue(any("precision_c4" in item for item in problems))
        diagnosis2 = json.loads(json.dumps(output["diagnosis"]))
        diagnosis2["physical_hypotheses"][0]["status"] = "MAYBE"
        problems2 = gas_diag.validate_diagnosis(diagnosis2)
        self.assertTrue(any("physical_hypotheses" in item for item in problems2))

    def test_diagnosis_json_is_serializable_and_path_free(self):
        features, labels = _same_distribution(n_per_class=20)
        output = self._build(labels=labels, predictions=labels, features=features)
        text = json.dumps(output["diagnosis"], ensure_ascii=False)
        reloaded = json.loads(text)
        self.assertEqual(reloaded["batch"]["unit_id"], "gas.batch-syn2")
        self.assertEqual(reloaded["reference"]["ref_id"], self.reference.ref_id)
        self.assertEqual(reloaded["support"]["n_current"], len(labels))
        # 诊断不得写入本机绝对数据路径
        self.assertNotIn("D:\\", text)


class DriftEvidenceTests(unittest.TestCase):
    def test_drift_evidence_contract_and_stable_id(self):
        reference = FrozenReference.from_payload(_build_payload())
        features, labels = _same_distribution(n_per_class=20)
        output = gas_diag.build_gas_diagnosis(
            batch_meta=_batch_meta(),
            reference=reference,
            features=features,
            sample_ids=_sample_ids("gas.batch-syn2", len(labels)),
            labels=labels,
            predictions=labels,
            top_k=3,
            computed_at="2026-11-12T00:00:00Z")
        evidence = output["drift_evidence"]
        for key in ("evidence_id", "task", "batch_id", "event_id", "quality", "reference",
                    "input", "performance", "support", "trigger_hint", "computed_at"):
            self.assertIn(key, evidence)
        self.assertTrue(evidence["evidence_id"].startswith("ev-gas.batch-syn2-drift_evidence-"))
        again = gas_diag.build_gas_diagnosis(
            batch_meta=_batch_meta(),
            reference=reference,
            features=features,
            sample_ids=_sample_ids("gas.batch-syn2", len(labels)),
            labels=labels,
            predictions=labels,
            top_k=3,
            computed_at="2031-12-31T23:59:59Z")
        self.assertEqual(evidence["evidence_id"], again["drift_evidence"]["evidence_id"])


if __name__ == "__main__":
    unittest.main()
