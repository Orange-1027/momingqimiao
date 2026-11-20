"""T10 历史窗口与趋势诊断的合成单测（不依赖原始数据）。

覆盖：
- 发动机 30 周期因果窗：宽度/stride/min_prefix、短前缀不填未来值、no_cross_unit；
- 跨批状态：只保留最多 29 周期尾部 + hash、流式与完整历史一致；
- 断点恢复：保存/加载状态后继续，与连续运行结果/状态 hash 一致；
- 单周期输入 vs 30 周期摘要的维度与口径；
- 轴承跨快照趋势：线性趋势/秩相关/漂移、按整根分组、工况内聚合、支持不足标记、
  锁定轴承拒绝。

运行：python -m unittest tests.unit.test_windows -q
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.bearing import trend as bt  # noqa: E402
from zhixun_engine.tasks.engine_rul import window as wd  # noqa: E402


def make_cycles(count, *, unit_offset=0.0, start=1):
    return [
        wd.EngineCycle(
            cycle=cycle,
            features=tuple(float(cycle + unit_offset + index * 0.01) for index in range(24)),
            settings=(0.0, 0.0, 100.0),
        )
        for cycle in range(start, start + count)
    ]


def make_batches(count, sizes):
    cycles = make_cycles(count)
    batches = []
    position = 0
    for size in sizes:
        if position >= count:
            break
        chunk = cycles[position:position + size]
        batches.append(("rul.FD002.train.unit222", chunk))
        position += size
    if position < count:
        batches.append(("rul.FD002.train.unit222", cycles[position:]))
    return batches


class EngineWindowTest(unittest.TestCase):
    def test_window_count_width_and_short_prefix(self):
        cycles = make_cycles(40)
        windows = wd.build_windows_full("rul.FD002.train.unit222", cycles)
        self.assertEqual(len(windows), 40)
        self.assertEqual([window.valid_len for window in windows[:3]], [1, 2, 3])
        self.assertEqual(windows[29].valid_len, 30)
        self.assertTrue(windows[28].is_short)
        self.assertFalse(windows[29].is_short)
        self.assertEqual(sum(1 for window in windows if window.is_short), 29)
        self.assertEqual(windows[0].start_cycle, 1)
        self.assertEqual(windows[-1].end_cycle, 40)
        self.assertEqual(windows[-1].start_cycle, 11)
        self.assertEqual(windows[-1].matrix.shape, (30, 24))
        # no fill for short prefixes
        self.assertEqual(windows[0].matrix.shape, (1, 24))
        self.assertEqual(windows[0].matrix[0].tolist(), list(cycles[0].features))

    def test_causal_no_future_cycles(self):
        cycles = make_cycles(35)
        windows = wd.build_windows_full("rul.FD002.train.unit222", cycles)
        for window in windows:
            self.assertEqual(window.end_cycle, window.cycles[-1])
            self.assertTrue(all(cycle <= window.end_cycle for cycle in window.cycles))
            self.assertEqual(list(window.cycles), list(range(window.start_cycle, window.end_cycle + 1)))

    def test_stride_semantics(self):
        cycles = make_cycles(6)
        windows = wd.build_windows_full("u", cycles, stride=2)
        self.assertEqual([window.end_cycle for window in windows], [1, 3, 5])

    def test_summary_stats_and_dimensions(self):
        cycles = make_cycles(2)
        windows = wd.build_windows_full("u", cycles)
        summary = wd.window_summary(windows[-1])
        self.assertAlmostEqual(summary["0"]["mean"], 1.5, places=12)
        self.assertAlmostEqual(summary["0"]["std"], 0.5, places=12)
        self.assertAlmostEqual(summary["0"]["slope"], 1.0, places=12)
        self.assertAlmostEqual(summary["0"]["delta_first_last"], 1.0, places=12)
        vector = wd.summary_vector(windows[-1])
        self.assertEqual(len(vector), wd.SUMMARY_DIM)
        self.assertEqual(wd.SUMMARY_DIM, 24 * 7 + 2)
        self.assertEqual(vector[-2], 2.0)
        self.assertEqual(vector[-1], 1.0)  # short flag
        single = wd.single_cycle_vector(windows[-1])
        self.assertEqual(len(single), 24)
        self.assertEqual(single, list(cycles[-1].features))

    def test_state_tail_bound_and_hash(self):
        manager = wd.WindowStateManager()
        manager.append("u", make_cycles(100))
        self.assertEqual(manager.tail_length("u"), wd.STATE_TAIL_CYCLES)
        self.assertEqual(manager.last_cycle("u"), 100)
        self.assertEqual([cycle.cycle for cycle in manager.tail("u")],
                         list(range(100 - 28, 101)))
        payload = manager.state_json()
        self.assertEqual(payload["format"], wd.STATE_FORMAT)
        self.assertEqual(payload["tail_cycles"], 29)
        self.assertEqual(payload["width"], 30)
        first_hash = manager.state_hash()
        self.assertEqual(first_hash, manager.state_hash())
        self.assertEqual(len(first_hash), 64)

    def test_streaming_equals_full_history(self):
        count = 75
        batches = make_batches(count, [10, 25, 40])
        streamed, manager = wd.windows_from_batches(batches)
        full = wd.build_windows_full("rul.FD002.train.unit222", make_cycles(count))
        self.assertEqual(len(streamed), len(full))
        self.assertEqual(wd.windows_signature(streamed), wd.windows_signature(full))
        expected_tail_hash = wd.tail_hash_from_full_history(
            "rul.FD002.train.unit222", make_cycles(count)
        )
        self.assertEqual(manager.state_hash(), expected_tail_hash)

    def test_recovery_save_load_equals_continuous_run(self):
        count = 80
        cycles = make_cycles(count)
        key = "rul.FD004.train.unit241"
        continuous_manager = wd.WindowStateManager()
        continuous = []
        for start, size in ((0, 20), (20, 30), (50, 30)):
            continuous.extend(continuous_manager.append(key, cycles[start:start + size]))
        with tempfile.TemporaryDirectory() as temporary:
            state_path = Path(temporary) / "state.json"
            partial_manager = wd.WindowStateManager()
            partial = []
            partial.extend(partial_manager.append(key, cycles[:20]))
            partial.extend(partial_manager.append(key, cycles[20:50]))
            saved_hash = partial_manager.save_state(state_path)
            self.assertEqual(saved_hash, partial_manager.state_hash())
            restored = wd.WindowStateManager.load_state(state_path)
            self.assertEqual(restored.state_hash(), saved_hash)
            self.assertEqual(restored.tail_length(key), 29)
            partial.extend(restored.append(key, cycles[50:]))
            self.assertEqual(wd.windows_signature(partial), wd.windows_signature(continuous))
            self.assertEqual(restored.state_hash(), continuous_manager.state_hash())
            # tampered state must be rejected
            payload = json.loads(state_path.read_text(encoding="utf-8"))
            payload["units"][key]["last_cycle"] += 1
            state_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(wd.WindowError):
                wd.WindowStateManager.load_state(state_path)

    def test_state_rejects_gap_or_duplicate(self):
        manager = wd.WindowStateManager()
        manager.append("u", make_cycles(5))
        with self.assertRaises(wd.WindowError):
            manager.append("u", make_cycles(3, start=8))
        with self.assertRaises(wd.WindowError):
            manager.append("v", make_cycles(3, start=2))
        # duplicate replay of the same first batch is also refused
        with self.assertRaises(wd.WindowError):
            manager.append("u", make_cycles(2, start=1))

    def test_no_cross_unit_windows(self):
        manager = wd.WindowStateManager()
        windows_a = manager.append("rul.FD002.train.unit222", make_cycles(35))
        windows_b = manager.append("rul.FD004.train.unit241", make_cycles(35, unit_offset=100.0))
        self.assertEqual(manager.tail_length("rul.FD002.train.unit222"), 29)
        self.assertEqual(manager.tail_length("rul.FD004.train.unit241"), 29)
        self.assertEqual({window.unit_key for window in windows_a}, {"rul.FD002.train.unit222"})
        self.assertEqual({window.unit_key for window in windows_b}, {"rul.FD004.train.unit241"})
        self.assertNotEqual(
            wd.summary_vector(windows_a[-1]), wd.summary_vector(windows_b[-1])
        )


def _bearing_rows(bearing, count, *, intercept=1.0, slope=0.1, condition="35Hz12kN"):
    rows = []
    for snapshot in range(1, count + 1):
        features = {}
        for channel in bt.BEARING_CHANNELS:
            features[channel] = {
                field: float(intercept + slope * snapshot + (0.01 if field == "kurtosis" else 0.0))
                for field in bt.BEARING_FIELDS
            }
        rows.append(
            {
                "id": "xjtu_{}_s{:06d}".format(bearing, snapshot),
                "inputs": {"features": features},
                "answer": float(count - snapshot),
                "meta": {
                    "bearing": bearing,
                    "snapshot": snapshot,
                    "source": "XJTU-SY_Bearing_Datasets/{}/{}/{}.csv".format(
                        condition, bearing, snapshot
                    ),
                },
            }
        )
    return rows


class BearingTrendTest(unittest.TestCase):
    def test_linear_trend_exact(self):
        snapshots = list(range(1, 101))
        values = [3.0 + 2.0 * snapshot for snapshot in snapshots]
        metrics = bt.linear_trend(snapshots, values)
        self.assertAlmostEqual(metrics["ols_slope_per_snapshot"], 2.0, places=12)
        self.assertAlmostEqual(metrics["ols_r2"], 1.0, places=12)
        self.assertAlmostEqual(metrics["drift"], 2.0 * (100 - 1), places=12)
        self.assertAlmostEqual(metrics["spearman_tau"], 1.0, places=12)
        self.assertEqual(metrics["support"], "OK")
        self.assertEqual(metrics["direction"], "UP")
        self.assertAlmostEqual(metrics["non_decreasing_fraction"], 1.0, places=12)

    def test_declining_trend_and_short_support(self):
        snapshots = list(range(1, 11))
        values = [10.0 - 0.5 * snapshot for snapshot in snapshots]
        metrics = bt.linear_trend(snapshots, values)
        self.assertEqual(metrics["direction"], "DOWN")
        self.assertEqual(metrics["support"], "INSUFFICIENT_SUPPORT")
        self.assertAlmostEqual(metrics["spearman_tau"], -1.0, places=12)

    def test_per_bearing_grouping_and_condition_aggregation(self):
        rows = _bearing_rows("Bearing1_1", 60, intercept=1.0, slope=0.1)
        rows += _bearing_rows("Bearing1_2", 60, intercept=5.0, slope=0.3)
        rows += _bearing_rows("Bearing2_1", 30, intercept=2.0, slope=0.2,
                              condition="37.5Hz11kN")
        table = bt.compute_trends(rows)
        self.assertEqual(sorted(table), ["Bearing1_1", "Bearing1_2", "Bearing2_1"])
        self.assertAlmostEqual(
            table["Bearing1_1"]["series"]["horizontal.rms"]["ols_slope_per_snapshot"],
            0.1, places=12,
        )
        self.assertAlmostEqual(
            table["Bearing1_2"]["series"]["horizontal.rms"]["ols_slope_per_snapshot"],
            0.3, places=12,
        )
        self.assertEqual(table["Bearing2_1"]["series"]["horizontal.rms"]["support"],
                         "INSUFFICIENT_SUPPORT")
        aggregates = bt.aggregate_by_condition(table)
        self.assertEqual(sorted(aggregates), ["35Hz12kN", "37.5Hz11kN"])
        # insufficient-support bearing must not be pooled into condition medians
        self.assertEqual(
            aggregates["37.5Hz11kN"]["series"]["horizontal.rms"]["drift"]["count"], 0
        )
        self.assertEqual(
            aggregates["35Hz12kN"]["series"]["horizontal.rms"]["bearings_with_trend_support"],
            2,
        )
        facts = bt.trend_summary_facts(table)
        self.assertEqual(facts["bearing_count"], 3)
        self.assertEqual(facts["insufficient_support_bearings"], ["Bearing2_1"])

    def test_series_refuses_cross_bearing_mix(self):
        rows = _bearing_rows("Bearing1_1", 5) + _bearing_rows("Bearing1_2", 5)
        with self.assertRaises(bt.TrendError):
            bt.bearing_series(rows, "horizontal", "rms")

    def test_locked_bearing_refused(self):
        with self.assertRaises(bt.TrendError):
            bt.condition_for_bearing("Bearing3_5")
        with self.assertRaises(bt.TrendError):
            bt.condition_for_bearing("Bearing9_9")
        self.assertEqual(bt.condition_for_bearing("Bearing2_4"), "37.5Hz11kN")

    def test_envelope_proxy_is_marked(self):
        rows = _bearing_rows("Bearing1_1", 60)
        table = bt.compute_trends(rows)
        series = table["Bearing1_1"]["series"]
        self.assertTrue(series["horizontal.spectral_rms"]["envelope_proxy"])
        self.assertTrue(series["vertical.band3_energy_6k_12k"]["envelope_proxy"])
        self.assertFalse(series["horizontal.rms"]["envelope_proxy"])


if __name__ == "__main__":
    unittest.main()
