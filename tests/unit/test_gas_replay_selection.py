# -*- coding: utf-8 -*-
"""T12 气体回放样本选择：合成夹具（SYNTHETIC_ONLY，不依赖原始数据）。

覆盖任务要求：
1. 样本配额守恒：两臂总样本数与逐类配额完全一致（单变量要求）；
2. 确定性：同一输入重复构建选择结果 sha 一致；
3. 只看已获准样本：固定顺序过滤（授权→时点→排斥→去重→分层→容量截断）逐步生效；
4. 类别覆盖保留：六类均出现，class4/class1 的选中集合与 baseline 相同，
   class6/其它类优先覆盖历史误报样本；
5. 冻结指标键与分母定义（support_share_c4 / precision_c4 / false_alarm_rate_c4 等）；
6. 容量截断三项上限（样本/字节/元数据）与门控逐条件输出。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.tasks.gas import replay_selection as replay  # noqa: E402

LABELS = [1, 2, 3, 4, 5, 6]
SALT = "zxe-gas-replay-select-2026-11-12"
BASELINE_SALT = "zxe-mlp-e0e2-classcap-2026-11-12"
FEATURES = tuple(float(index) / 128.0 for index in range(128))


def _sample(sample_id: str, event_id: str, order: int, label: int,
            role: str = "dev_stream") -> dict:
    return {"sample_id": sample_id, "event_id": event_id, "order": order,
            "role": role, "label": label, "features": FEATURES}


def build_superset(*, init_per_class: int = 250, events: int = 4,
                   event_per_class: int = 100) -> list:
    samples = []
    for label in LABELS:
        for index in range(init_per_class):
            samples.append(_sample("init#row{:05d}".format(label * 10000 + index),
                                   "init_fit", 0, label, role="init_fit"))
    for order in range(1, events + 1):
        event_id = "gas-mlp-dev-{:02d}".format(order)
        for label in LABELS:
            for index in range(event_per_class):
                samples.append(_sample(
                    "{}#row{:05d}".format(event_id.replace("gas-mlp-dev-", "b"),
                                          label * 10000 + index),
                    event_id, order, label))
    # 未授权角色样本（必须被授权过滤剔除）
    samples.append(_sample("gas.batch9#row00000", "gas-mlp-final-01", 7, 4,
                           role="locked_final"))
    samples.append(_sample("old#row00000", "old_domain", 0, 1,
                           role="old_domain_audit"))
    # 重复 sample_id（必须被去重）
    samples.append(dict(samples[0]))
    return samples


def _misreports(samples: list) -> list:
    records = []
    for sample in samples:
        if sample["event_id"] != "gas-mlp-dev-04":
            continue
        if sample["label"] == 6:
            records.append({
                "sample_id": sample["sample_id"], "event_id": sample["event_id"],
                "true_label": 6, "predicted_label": 4,
                "evidence_id": "ev-" + sample["sample_id"][-8:]})
        if sample["label"] == 5 and len([r for r in records
                                         if r["true_label"] == 5]) < 5:
            records.append({
                "sample_id": sample["sample_id"], "event_id": sample["event_id"],
                "true_label": 5, "predicted_label": 4,
                "evidence_id": "ev-" + sample["sample_id"][-8:]})
    return records


class ReplaySelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.superset = build_superset()
        cls.pipeline = replay.filter_pipeline(
            cls.superset, k=4, gate_order=5, evaluation_orders=[5, 6])
        cls.filtered = cls.pipeline["filtered"]
        cls.baseline = replay.select_baseline(
            cls.filtered, per_class_cap=400, salt=BASELINE_SALT)
        cls.misreports = _misreports(cls.filtered)
        cls.recent = ["gas-mlp-dev-02", "gas-mlp-dev-03", "gas-mlp-dev-04"]
        cls.treatment = replay.select_treatment(
            cls.filtered, baseline_selection=cls.baseline,
            misreports=cls.misreports, recent_window_events=cls.recent, salt=SALT)

    # -- 配额守恒 --------------------------------------------------------
    def test_quota_conservation(self):
        baseline_n = len(self.baseline["selected_sample_ids"])
        treatment_n = len(self.treatment["selected_sample_ids"])
        self.assertEqual(baseline_n, treatment_n)
        self.assertEqual(baseline_n, 2400)  # 6 类 × cap 400（pool 足够）
        self.assertEqual(self.treatment["per_class_selected"],
                         {str(label): 400 for label in LABELS})
        self.assertEqual(self.treatment["quota_alignment_with_baseline"]["equal_total"],
                         True)
        self.assertEqual(self.treatment["quota_alignment_with_baseline"]
                         ["baseline_per_class"],
                         self.treatment["quota_alignment_with_baseline"]
                         ["treatment_per_class"])
        self.assertTrue(any(self.treatment["class_records"][label].get(
            "priority_selected", 0) > 0 for label in ("5", "6")))

    # -- 确定性 ----------------------------------------------------------
    def test_deterministic_selection(self):
        first = replay.selection_fingerprint(
            self.treatment["selected_sample_ids"])
        second_selection = replay.select_treatment(
            self.filtered, baseline_selection=self.baseline,
            misreports=self.misreports, recent_window_events=self.recent, salt=SALT)
        second = replay.selection_fingerprint(
            second_selection["selected_sample_ids"])
        self.assertEqual(first, second)
        baseline_again = replay.select_baseline(
            self.filtered, per_class_cap=400, salt=BASELINE_SALT)
        self.assertEqual(
            replay.selection_fingerprint(self.baseline["selected_sample_ids"]),
            replay.selection_fingerprint(baseline_again["selected_sample_ids"]))

    # -- 只看已获准样本 + 固定顺序过滤 -----------------------------------
    def test_only_approved_samples_and_pipeline_order(self):
        allowed_roles = {"init_fit", "dev_stream", "init_valid"}
        filtered_ids = {sample["sample_id"] for sample in self.filtered}
        for sample in self.filtered:
            self.assertIn(sample["role"], allowed_roles)
            self.assertIn(int(sample["order"]), (0, 1, 2, 3, 4))
        # 未授权角色、未来批、门控批、重复样本均被剔除
        self.assertNotIn("gas.batch9#row00000", filtered_ids)
        self.assertNotIn("old#row00000", filtered_ids)
        orders = {int(sample["order"]) for sample in self.filtered}
        self.assertNotIn(5, orders)
        self.assertNotIn(6, orders)
        ids = [sample["sample_id"] for sample in self.filtered]
        self.assertEqual(len(ids), len(set(ids)))
        # 固定顺序与逐步计数
        stage_ids = [stage["id"] for stage in self.pipeline["stages"]]
        self.assertEqual(stage_ids, [
            "authorization_filter", "time_point_filter",
            "fit_validation_exclusion", "dedup", "task_stratification"])
        totals = [stage["remaining_total"] for stage in self.pipeline["stages"]]
        self.assertEqual(totals, sorted(totals, reverse=True))
        self.assertEqual(self.pipeline["stages"][0]["order"], 1)
        # 两臂选中样本全部来自过滤后授权池
        for sample_id in (self.baseline["selected_sample_ids"]
                          + self.treatment["selected_sample_ids"]):
            self.assertIn(sample_id, filtered_ids)

    # -- 类别覆盖保留 ----------------------------------------------------
    def test_class_coverage_and_priority(self):
        baseline_by_class = {str(label): set() for label in LABELS}
        for sample_id in self.baseline["selected_sample_ids"]:
            label = next(str(sample["label"]) for sample in self.filtered
                         if sample["sample_id"] == sample_id)
            baseline_by_class[label].add(sample_id)
        treatment_by_class = {str(label): set() for label in LABELS}
        for sample_id in self.treatment["selected_sample_ids"]:
            label = next(str(sample["label"]) for sample in self.filtered
                         if sample["sample_id"] == sample_id)
            treatment_by_class[label].add(sample_id)
        # 六类均出现且逐类配额相同
        for label in LABELS:
            self.assertEqual(len(treatment_by_class[str(label)]), 400)
        # class4 / class1 保留 baseline 选中集合
        self.assertEqual(treatment_by_class["4"], baseline_by_class["4"])
        self.assertEqual(treatment_by_class["1"], baseline_by_class["1"])
        # 历史误报的 class6 样本全部进入处理臂（配额足够）
        class6_misreports = {record["sample_id"] for record in self.misreports
                             if record["true_label"] == 6}
        self.assertTrue(class6_misreports)
        self.assertTrue(class6_misreports.issubset(treatment_by_class["6"]))
        class5_misreports = {record["sample_id"] for record in self.misreports
                             if record["true_label"] == 5}
        self.assertTrue(class5_misreports.issubset(treatment_by_class["5"]))
        # 历史份额（最近 3 批）目标 25%：处理臂记录存在
        self.assertGreater(self.treatment["history_selected_total"], 0)
        for label in ("2", "3", "5", "6"):
            self.assertIn("history_target", self.treatment["class_records"][label])

    # -- 容量截断三项上限 -------------------------------------------------
    def test_capacity_limits(self):
        treatment_items = self.treatment["selected_items"]
        limits = {
            "sample_count_max": len(treatment_items),
            "feature_label_bytes_max": (len(treatment_items) * 128 * 8
                                        + len(treatment_items) * 8),
            "metadata_limits": {"max_distinct_source_events": 6,
                                "max_selection_records": 3000,
                                "max_selection_metadata_bytes": 262144},
        }
        report = replay.capacity_report(treatment_items, limits=limits)
        self.assertTrue(report["sample_count_ok"])
        self.assertTrue(report["feature_label_bytes_ok"])
        self.assertTrue(report["metadata"]["ok"])
        self.assertEqual(report["feature_bytes"], len(treatment_items) * 128 * 8)
        tighter = replay.capacity_report(treatment_items, limits={
            "sample_count_max": len(treatment_items) - 1,
            "feature_label_bytes_max": 1,
            "metadata_limits": {"max_distinct_source_events": 1,
                                "max_selection_records": 1,
                                "max_selection_metadata_bytes": 1}})
        self.assertFalse(tighter["sample_count_ok"])
        self.assertFalse(tighter["feature_label_bytes_ok"])
        self.assertFalse(tighter["metadata"]["ok"])

    # -- 冻结指标键与分母 -------------------------------------------------
    def test_frozen_metric_keys_and_denominators(self):
        # 构造：真实 class4 2 条（1 条判对），非 class4 4 条（其中 1 条被误报为 class4）
        y_true = [4, 4, 1, 2, 3, 5]
        y_pred = [4, 1, 4, 2, 3, 5]
        bundle = replay.compute_metric_bundle(y_true, y_pred)
        for key in ("support_share_c4", "precision_c4", "false_alarm_rate_c4",
                    "recall_c4", "class1_recall", "macro_f1"):
            self.assertIn(key, bundle)
        self.assertAlmostEqual(bundle["support_share_c4"], 2 / 6)
        self.assertAlmostEqual(bundle["recall_c4"], 1 / 2)
        self.assertAlmostEqual(bundle["precision_c4"], 1 / 2)  # 预测 class4 共 2 条
        self.assertAlmostEqual(bundle["false_alarm_rate_c4"], 1 / 4)  # 非 class4 4 条
        self.assertAlmostEqual(bundle["class1_recall"], 0.0)
        self.assertEqual(bundle["false_alarm_count_c4"], 1)
        self.assertEqual(bundle["cm_6_4"], 0)
        # 无 class4 预测：precision 记 0（零分母），recall 正常
        bundle_zero = replay.compute_metric_bundle([4, 1], [1, 1])
        self.assertEqual(bundle_zero["precision_c4"], 0.0)
        self.assertEqual(bundle_zero["recall_c4"], 0.0)
        self.assertAlmostEqual(bundle_zero["false_alarm_rate_c4"], 0.0)  # 非乙醛样本未被误报
        # support_c4=0：不可判（null + 不按 0 补齐）
        bundle_missing = replay.compute_metric_bundle([1, 2, 3], [1, 2, 3])
        self.assertIsNone(bundle_missing["recall_c4"])  # support=0 => 召回不可判
        self.assertEqual(bundle_missing["false_alarm_rate_c4"], 0.0)  # 分母 3 仍可判，无误报
        self.assertEqual(bundle_missing["support_share_c4"], 0.0)

    def test_aggregate_and_gate_rule(self):
        batch_a = replay.compute_metric_bundle([4, 4, 1, 2], [4, 1, 4, 2])
        batch_b = replay.compute_metric_bundle([4, 1, 2, 3], [4, 1, 2, 3])
        aggregate = replay.aggregate_metrics([batch_a, batch_b])
        self.assertEqual(aggregate["n_batches"], 2)
        total_n = 8
        total_support4 = 3
        total_pred4 = 3
        total_tp4 = 2
        false_alarms = 1
        self.assertAlmostEqual(aggregate["false_alarm_rate_c4_pooled"],
                               false_alarms / (total_n - total_support4))
        self.assertAlmostEqual(aggregate["precision_c4_pooled"],
                               total_tp4 / total_pred4)
        rule = {
            "rule_id": "test-gate", "conditions": [
                {"id": "delta_false_alarm_rate_c4", "threshold": -0.05,
                 "compare": "<=", "unit": "rate"},
                {"id": "delta_macro_f1_mean", "threshold": 0.0,
                 "compare": ">=", "unit": "macro_f1"},
                {"id": "delta_recall_c4_mean", "threshold": -0.05,
                 "compare": ">=", "unit": "recall"},
                {"id": "delta_worst_batch_macro_f1", "threshold": 0.0,
                 "compare": ">=", "unit": "macro_f1"}]}
        baseline = {"macro_f1_mean": 0.5, "macro_f1_min": 0.4,
                    "recall_c4_mean": 0.8,
                    "false_alarm_rate_c4_pooled": 0.10}
        treatment_pass = {"macro_f1_mean": 0.5, "macro_f1_min": 0.4,
                          "recall_c4_mean": 0.8,
                          "false_alarm_rate_c4_pooled": 0.04}
        gate = replay.evaluate_gate_rule(rule, baseline, treatment_pass)
        self.assertEqual(gate["decision"], "PASS")
        self.assertIsNone(gate["first_failed"])
        treatment_fail = {"macro_f1_mean": 0.49, "macro_f1_min": 0.4,
                          "recall_c4_mean": 0.7,
                          "false_alarm_rate_c4_pooled": 0.04}
        gate_fail = replay.evaluate_gate_rule(rule, baseline, treatment_fail)
        self.assertEqual(gate_fail["decision"], "REJECT")
        self.assertEqual(gate_fail["first_failed"], "delta_macro_f1_mean")
        for condition in gate_fail["conditions"]:
            self.assertIn("actual", condition)
            self.assertIn("threshold", condition)
            self.assertIn("satisfied", condition)

    # -- 证据 ID ---------------------------------------------------------
    def test_evidence_id_deterministic(self):
        first = replay.make_evidence_id(
            r2_run_id="run-x", event_id="ev-1", seal_id="seal-1",
            seal_file_sha256="a" * 64, sample_id="sample-1")
        second = replay.make_evidence_id(
            r2_run_id="run-x", event_id="ev-1", seal_id="seal-1",
            seal_file_sha256="a" * 64, sample_id="sample-1")
        changed = replay.make_evidence_id(
            r2_run_id="run-x", event_id="ev-1", seal_id="seal-1",
            seal_file_sha256="a" * 64, sample_id="sample-2")
        self.assertEqual(first, second)
        self.assertNotEqual(first, changed)
        self.assertTrue(first.startswith("ev-"))


if __name__ == "__main__":
    unittest.main()
