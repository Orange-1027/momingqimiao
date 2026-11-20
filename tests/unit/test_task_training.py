"""T3 训练对照的最小可运行验证（合成小样本，不依赖原始数据）。

覆盖：
- B-RUL 34 维特征重建的核心公式（含频谱峭度/RMS 的精确口径）；
- B/C 训练作业构造（官方 checkpoint 续训语义、步数增量、单位与特征数量）；
- 回归指标与 data_protocol.evaluation.rul 口径（高估率 / 正误差 P95）；
- D0-3 已登记判定规则（IMPROVED/REGRESSED/NO_MATERIAL_CHANGE、关键组、风险旗标）；
- 原始设备/事件角色隔离：锁定轴承拒绝、事件整机范围、包内公开行的标签公式核验；
- 封存预测对齐与逐整机指标。

运行：python -m unittest tests.unit.test_task_training -q
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.bearing import training as bt  # noqa: E402
from zhixun_engine.tasks.engine_rul import training as et  # noqa: E402


class BearingFeatureTest(unittest.TestCase):
    def test_sine_wave_features(self):
        fs = bt.FS_HZ
        points = bt.POINTS_PER_SNAPSHOT
        t = np.arange(points, dtype=np.float64) / fs
        signal = np.sin(2.0 * math.pi * 1000.0 * t)
        features = bt.extract_channel_features(signal)
        self.assertAlmostEqual(features["rms"], 1.0 / math.sqrt(2.0), places=12)
        self.assertAlmostEqual(features["crest_factor"], math.sqrt(2.0), places=12)
        self.assertAlmostEqual(features["dominant_freq"], 1000.0, places=9)
        self.assertAlmostEqual(features["band1_energy_0_2k"], 0.25, places=9)
        self.assertLess(abs(features["band2_energy_2k_6k"]), 1e-20)
        self.assertLess(abs(features["band3_energy_6k_12k"]), 1e-20)
        self.assertGreater(features["spectral_kurtosis"], 1.0)
        self.assertAlmostEqual(
            features["spectral_rms"],
            math.sqrt(np.mean((np.abs(np.fft.rfft(signal - signal.mean())) / points) ** 2)),
            places=15,
        )

    def test_constant_or_bad_snapshot_rejected(self):
        with self.assertRaises(ValueError):
            bt.extract_channel_features(np.ones(bt.POINTS_PER_SNAPSHOT))
        with self.assertRaises(ValueError):
            bt.extract_channel_features(np.zeros(bl := bt.POINTS_PER_SNAPSHOT - 1))

    def test_feature_paths_match_official_order(self):
        record = {
            "features": {
                channel: {field: 0.0 for field in bt.BEARING_FIELDS}
                for channel in bt.BEARING_CHANNELS
            }
        }
        paths = bt.flatten_paths(record)
        self.assertEqual(len(paths), bt.FEATURE_COUNT)
        expected_first = json.dumps(
            [["key", "features"], ["key", "horizontal"], ["key", "band1_energy_0_2k"]],
            ensure_ascii=False, separators=(",", ":"),
        )
        expected_last = json.dumps(
            [["key", "features"], ["key", "vertical"], ["key", "spectral_rms"]],
            ensure_ascii=False, separators=(",", ":"),
        )
        self.assertEqual(paths[0], expected_first)
        self.assertEqual(paths[-1], expected_last)

    def test_locked_bearing_and_unknown_roles_refused(self):
        with self.assertRaises(Exception):
            bt.build_raw_device_records(
                data_root=Path("."),
                bearing=bt.LOCKED_BEARING,
                role_spec={"role": "audit_only", "condition": "40Hz10kN", "expected_snapshots": 114},
            )
        with self.assertRaises(Exception):
            bt.build_raw_device_records(
                data_root=Path("."),
                bearing="Bearing1_1",
                role_spec={"role": "audit_only", "condition": "35Hz12kN", "expected_snapshots": 123},
            )
        self.assertEqual(bt.LOCKED_BEARING, "Bearing3_5")
        self.assertEqual(sorted(bt.RAW_DEVICE_ROLES), ["Bearing1_5", "Bearing2_5"])


class RegressionMetricTest(unittest.TestCase):
    def test_protocol_metric_definitions(self):
        predictions = [10.0, 5.0, 7.0, 20.0]
        truths = [8.0, 6.0, 9.0, 15.0]
        metrics = bt.regression_metrics(predictions, truths)
        errors = np.asarray(predictions) - np.asarray(truths)
        self.assertAlmostEqual(metrics["rmse"], float(np.sqrt(np.mean(errors ** 2))), places=15)
        self.assertAlmostEqual(metrics["mae"], float(np.mean(np.abs(errors))), places=15)
        self.assertAlmostEqual(metrics["overestimate_rate"], 0.5, places=15)
        self.assertAlmostEqual(
            metrics["positive_error_p95"],
            float(np.percentile(np.maximum(errors, 0.0), 95)),
            places=15,
        )
        self.assertEqual(metrics["target_unit"], "minutes")

    def test_cycle_metric_unit(self):
        metrics = et.regression_metrics([3.0, 1.0], [2.0, 2.0])
        self.assertEqual(metrics["target_unit"], "cycles")
        self.assertAlmostEqual(metrics["overestimate_rate"], 0.5, places=15)
        self.assertAlmostEqual(metrics["positive_error_p95"], 0.95, places=12)


class DecisionRuleTest(unittest.TestCase):
    def _groups(self, relative_list, counts=None):
        counts = counts or [1000] * len(relative_list)
        rows = []
        for index, relative in enumerate(relative_list):
            rows.append(
                {
                    "group": "g{}".format(index),
                    "count": counts[index],
                    "reference": {"rmse": 100.0},
                    "candidate": {"rmse": 100.0 * (1.0 + relative)},
                    "delta": {"rmse_relative": relative},
                }
            )
        return rows

    def _metrics(self, rmse, over=0.2, p95=50.0):
        return {
            "rmse": rmse,
            "mae": rmse * 0.8,
            "overestimate_rate": over,
            "positive_error_p95": p95,
            "n_samples": 500,
        }

    def test_improved(self):
        decision = bt.decide_candidate(
            "c", self._metrics(100.0), self._metrics(95.0),
            self._groups([0.0, -0.05]), bt.THRESHOLDS, "a" * 64,
        )
        self.assertEqual(decision["status"], "IMPROVED")
        self.assertEqual(decision["conclusion"], "CANDIDATE_BETTER_RETAIN_FOR_NEXT_ROUND")

    def test_key_group_regression_overrides_improvement(self):
        decision = bt.decide_candidate(
            "c", self._metrics(100.0), self._metrics(90.0),
            self._groups([0.05]), bt.THRESHOLDS, "a" * 64,
        )
        self.assertEqual(decision["status"], "REGRESSED")
        self.assertEqual(decision["flags"]["key_group_regressions"][0]["group"], "g0")

    def test_overestimate_risk_flag_regresses(self):
        decision = bt.decide_candidate(
            "c", self._metrics(100.0, over=0.2), self._metrics(95.0, over=0.24),
            self._groups([0.0]), bt.THRESHOLDS, "a" * 64,
        )
        self.assertEqual(decision["status"], "REGRESSED")
        self.assertTrue(decision["flags"]["risk_flags"])

    def test_no_material_change(self):
        decision = bt.decide_candidate(
            "c", self._metrics(100.0), self._metrics(99.5),
            self._groups([0.0]), bt.THRESHOLDS, "a" * 64,
        )
        self.assertEqual(decision["status"], "NO_MATERIAL_CHANGE")

    def test_evidence_insufficient_group_reported(self):
        rows = self._groups([0.0], counts=[42])
        decision = bt.decide_candidate(
            "c", self._metrics(100.0), self._metrics(95.0), rows, bt.THRESHOLDS, "a" * 64,
        )
        self.assertEqual(decision["flags"]["evidence_insufficient"][0]["count"], 42)

    def test_gate_verdicts(self):
        reference = self._metrics(100.0, over=0.3, p95=40.0)
        candidate = self._metrics(95.0, over=0.29, p95=38.0)
        verdict = bt.gate_verdict(
            "gate", reference, candidate, [], min_samples=200, thresholds=bt.THRESHOLDS
        )
        self.assertEqual(verdict["verdict"], "PASS")
        defer = bt.gate_verdict(
            "gate", reference, candidate, [], min_samples=600, thresholds=bt.THRESHOLDS
        )
        self.assertEqual(defer["verdict"], "DEFER")
        reject = bt.gate_verdict(
            "gate", reference, self._metrics(105.0), [], min_samples=200,
            thresholds=bt.THRESHOLDS,
        )
        self.assertEqual(reject["verdict"], "REJECT")


class JobConstructionTest(unittest.TestCase):
    def _facts(self, module, task):
        verified = SimpleNamespace(
            baseline_dir=Path("pkg-root"),
            source_sha256={name: "a" * 64 for name in
                           ("model.py", "data.py", "train.py", "predict.py")},
        )
        return {
            "verified": verified,
            "task_type": "regression",
            "unit": task,
            "classes": [],
            "train": {"path": "public/train.jsonl", "rows": 7032 if task == "minutes" else 113089,
                      "sha256": "sha256:" + "1" * 64},
            "validation": {"path": "public/validation.jsonl",
                           "rows": 1679 if task == "minutes" else 23049,
                           "sha256": "sha256:" + "2" * 64},
            "checkpoint": {"path": "pkg-root/checkpoint.npz", "sha256": "sha256:" + "3" * 64},
            "profile": {"path": "pkg-root/baselines/configs/x.json", "sha256": "sha256:" + "4" * 64},
            "steps": 825 if task == "minutes" else 6630,
            "epochs": 15,
            "seed": 42,
            "hidden": 24 if task == "minutes" else 32,
            "parameter_count": 865 if task == "minutes" else 833,
            "batch_size": 128 if task == "minutes" else 256,
            "feature_paths": ["p"] * (34 if task == "minutes" else 24),
            "source_sha256": {name: "a" * 64 for name in
                              ("model.py", "data.py", "train.py", "predict.py")},
        }

    def test_bearing_steps_and_expected(self):
        self.assertEqual(bt.expected_step_increment(7032, 128), 55)
        facts = self._facts(bt, "minutes")
        job = bt.build_train_job(
            facts=facts, learning_rate=0.0003, epochs=1, output=Path("out"),
            stage_id="s", label_provenance_path=Path("prov.json"),
            report_path=Path("rep.json"),
        )
        self.assertTrue(job["continuation"])
        self.assertEqual(job["expected"]["steps"], 880)
        self.assertEqual(job["expected"]["epochs"], 16)
        self.assertEqual(job["expected"]["batch_size"], 128)
        self.assertEqual(len(job["feature_paths"]), 34)
        self.assertEqual(job["label_provenance"], "prov.json")

    def test_engine_steps_and_expected(self):
        self.assertEqual(et.expected_step_increment(113089, 256), 442)
        facts = self._facts(et, "cycles")
        job = et.build_train_job(
            facts=facts, learning_rate=0.0002, epochs=1, output=Path("out"),
            stage_id="s", report_path=Path("rep.json"),
        )
        self.assertEqual(job["expected"]["steps"], 7072)
        self.assertEqual(job["expected"]["epochs"], 16)
        self.assertEqual(len(job["feature_paths"]), 24)
        self.assertEqual(job["task_slug"], "engine")

    def test_predict_job_binds_checkpoint_digest(self):
        facts = self._facts(et, "cycles")
        job = et.build_predict_job(
            facts=facts,
            checkpoint_path=Path("c.npz"),
            checkpoint_sha256="a" * 64,
            requests_path=Path("req.jsonl"),
            predictions_out=Path("out.jsonl"),
            report_path=Path("rep.json"),
            request_rows=3,
            steps=7072,
            epochs=16,
        )
        self.assertEqual(job["expected"]["checkpoint_sha256"], "a" * 64)
        self.assertEqual(job["expected"]["steps"], 7072)
        self.assertEqual(job["task_slug"], "engine")


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class BearingPublicDataScanTest(unittest.TestCase):
    def _rows(self, bearing, total, split="train", tamper=None):
        rows = []
        for index in range(1, total + 1):
            answer = (total - index)
            if tamper is not None and index == tamper[0]:
                answer = answer + tamper[1]
            rows.append(
                {
                    "id": "xjtu_{}_s{:06d}".format(bearing, index),
                    "inputs": {"features": {"horizontal": {"rms": float(index)},
                                            "vertical": {"rms": float(index)}}},
                    "answer": answer,
                    "meta": {"bearing": bearing, "snapshot": index},
                }
            )
        return rows

    def test_scan_detects_label_formula(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "train.jsonl"
            _write_jsonl(path, self._rows("Bearing1_1", 5))
            facts = bt.scan_public_split(path)
            self.assertEqual(facts["rows"], 5)
            self.assertTrue(facts["label_definition_verified"])
            self.assertEqual(facts["groups"]["Bearing1_1"]["answer_max"], 4.0)
            _write_jsonl(path, self._rows("Bearing1_1", 5, tamper=(3, 2)))
            facts = bt.scan_public_split(path)
            self.assertFalse(facts["label_definition_verified"])


class EnginePublicDataScanTest(unittest.TestCase):
    def _rows(self, subset, units, split="train", tamper=None):
        rows = []
        for unit in units:
            last = 10 + unit
            for cycle in range(1, last + 1):
                answer = last - cycle
                if tamper is not None and (unit, cycle) == tamper[0]:
                    answer = answer + tamper[1]
                rows.append(
                    {
                        "id": "{}_{}_u{:04d}_c{:05d}".format(subset.lower(), split, unit, cycle),
                        "inputs": {"settings": [0.0, 0.0, 100.0],
                                   "sensors": [float(cycle)] * 21},
                        "answer": answer,
                        "meta": {"source_subset": subset, "source_split": split,
                                 "unit": unit, "cycle": cycle},
                    }
                )
        return rows

    def test_scan_and_label_formula(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "validation.jsonl"
            _write_jsonl(path, self._rows("FD001", [71, 72]))
            facts = et.scan_public_split(path)
            self.assertEqual(facts["rows"], (10 + 71) + (10 + 72))
            self.assertTrue(facts["label_definition_verified"])
            self.assertEqual(facts["feature_count"], 24)
            self.assertEqual(facts["per_subset"]["FD001"]["units"], 2)
            with self.assertRaises(Exception):
                _write_jsonl(path, [{"id": "bad", "answer": 1, "inputs": {}}])
                et.scan_public_split(path)

    def test_records_from_raw_whole_engines(self):
        matrix = np.array(
            [[1.0, 1.0, 0.1, 0.2, 100.0] + [1.0] * 21,
             [1.0, 2.0, 0.1, 0.2, 100.0] + [2.0] * 21,
             [2.0, 1.0, 0.1, 0.2, 100.0] + [3.0] * 21],
            dtype=np.float64,
        )
        records = et.records_from_raw(matrix, subset="FD001", units=[1, 2], role="dev_stream")
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0]["answer"], 1)
        self.assertEqual(records[1]["answer"], 0)
        self.assertEqual(records[2]["answer"], 0)
        self.assertEqual(records[0]["id"], "fd001_train_u0001_c00001")
        self.assertEqual(len(records[0]["inputs"]["sensors"]), 21)
        self.assertEqual(records[0]["inputs"]["settings"], [0.1, 0.2, 100.0])

    def test_noncontiguous_cycles_rejected(self):
        matrix = np.array(
            [[1.0, 1.0, 0.0, 0.0, 100.0] + [0.0] * 21,
             [1.0, 3.0, 0.0, 0.0, 100.0] + [0.0] * 21],
            dtype=np.float64,
        )
        with self.assertRaises(Exception):
            et.records_from_raw(matrix, subset="FD001", units=[1], role="dev_stream")

    def test_event_ranges_match_frozen_plan(self):
        ranges = {(item["event"], item["subset"]): (item["first_unit"], item["last_unit"])
                  for item in et.SIMULATED_EVENTS}
        self.assertEqual(ranges[("D1", "FD002")], (222, 231))
        self.assertEqual(ranges[("D4", "FD002")], (252, 260))
        self.assertEqual(ranges[("D5", "FD004")], (212, 221))
        self.assertEqual(ranges[("D8", "FD004")], (241, 249))
        self.assertEqual(et.AUDIT_ROLE["first_unit"], 86)
        self.assertEqual(et.GATE_ROLE["subset"], "FD003")
        self.assertIn("test", et.LOCKED_NOTE)


class SealedEvaluationTest(unittest.TestCase):
    def test_bearing_group_metrics_from_sealed(self):
        records = [
            {"id": "a1", "answer": 10.0, "meta": {"bearing": "Bearing1_1"}},
            {"id": "a2", "answer": 20.0, "meta": {"bearing": "Bearing1_1"}},
            {"id": "b1", "answer": 30.0, "meta": {"bearing": "Bearing2_1"}},
        ]
        sealed = [
            {"id": "a1", "outputs": {"value": 9.0}},
            {"id": "a2", "outputs": {"value": 21.0}},
            {"id": "b1", "outputs": {"value": 33.0}},
        ]
        result = bt.evaluate_arm_from_sealed(records=records, sealed=sealed, group_key="bearing")
        self.assertEqual(result["overall"]["n_samples"], 3)
        self.assertEqual([row["group"] for row in result["groups"]],
                         ["Bearing1_1", "Bearing2_1"])
        self.assertAlmostEqual(result["groups"][0]["rmse"], 1.0, places=12)

    def test_engine_unit_groups_from_sealed(self):
        records = [
            {"id": "u1", "answer": 5.0, "meta": {"source_subset": "FD002", "unit": 222}},
            {"id": "u2", "answer": 5.0, "meta": {"source_subset": "FD002", "unit": 223}},
        ]
        sealed = [
            {"id": "u1", "outputs": {"value": 5.0}},
            {"id": "u2", "outputs": {"value": 7.0}},
        ]
        result = et.evaluate_arm_from_sealed(records=records, sealed=sealed, group_key="unit")
        self.assertEqual([row["group"] for row in result["groups"]],
                         ["FD002_u222", "FD002_u223"])

    def test_continuation_checks_detect_tampering(self):
        facts = {
            "checkpoint": {"sha256": "sha256:" + "a" * 64},
            "steps": 825,
            "epochs": 15,
            "seed": 42,
            "batch_size": 128,
        }
        state = {
            "mean_sha256": "m", "scale_sha256": "s",
            "target_mean": 1.0, "target_scale": 2.0,
            "adam_first_abs_sum": 0.5, "adam_second_abs_sum": 0.01,
        }
        report = {
            "report": {"final_steps": 880, "final_epochs": 16, "seed": 42,
                       "batch_size": 128, "learning_rate": 0.0003},
            "parent": {"state": dict(state), "used": True,
                       "sha256": "sha256:" + "a" * 64},
            "candidate_state": dict(state),
            "reload": {"loaded": True, "meta": {"steps": 880, "epochs": 16}},
            "continuation": True,
            "label_provenance": {"status": "approved"},
        }
        checks = bt.continuation_checks(
            facts=facts, train_report=report,
            parent_sha_before="a" * 64, parent_sha_after="a" * 64,
            expected_increment=55, epochs=1, learning_rate=0.0003,
        )
        self.assertTrue(checks["steps_increment_exact"])
        self.assertTrue(checks["normalization_preserved"])
        self.assertTrue(checks["parent_unchanged_after"])
        tampered = dict(report)
        tampered["candidate_state"] = dict(state, mean_sha256="different")
        checks = bt.continuation_checks(
            facts=facts, train_report=tampered,
            parent_sha_before="a" * 64, parent_sha_after="a" * 64,
            expected_increment=55, epochs=1, learning_rate=0.0003,
        )
        self.assertFalse(checks["normalization_preserved"])


if __name__ == "__main__":
    unittest.main()
