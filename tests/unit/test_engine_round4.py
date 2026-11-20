"""第四轮发动机 C-RUL 候选族与 stream 扩展钩子的离线单测（不依赖原始数据）。

覆盖：
- 30 周期因果摘要与 ``tasks/engine_rul/window.py`` 参考实现数值一致、因果、维度 170；
- 整机相对特征（早期寿命基线差分）因果性；
- 残差 Ridge / 时序 Ridge 的拟合-预测闭环与非负性；
- 制品 npz 自包含读写、sha256、manifest、预测可复现；
- 官方 MLP 前向 numpy 复算与 ``OfficialMlpArtifact.predict`` 数值一致；
- stream 扩展钩子（``train_candidate`` / ``predict``）端到端可跑（合成 checkpoint）；
- r4 预注册配置一致性（preset/kind/模块/角色/锁定文件）；
- 对照脚本的判定/门控模拟纯函数。

运行：``python -m unittest tests.unit.test_engine_round4 -q``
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

from zhixun_engine.core.task_contract import (  # noqa: E402
    OfficialMlpArtifact,
    sha256_file,
)
from zhixun_engine.harness.live_stream import (  # noqa: E402
    ArmModel,
    CandidateArtifact,
    FitSample,
)
from zhixun_engine.tasks.engine_rul import round4  # noqa: E402
from zhixun_engine.tasks.engine_rul import window as wd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO / "configs" / "drift" / "engine_stream_r4.json"
RUL_SPLIT = REPO / "configs" / "data_splits" / "rul.json"


def synthetic_unit(sample_prefix: str, unit: int, cycles: int,
                   seed: int = 0, start_cycle: int = 1) -> tuple:
    """完整合成整机轨迹：24 维特征随周期线性退化（含确定性噪声）。"""

    rng = np.random.default_rng(seed)
    features = []
    sample_ids = []
    for cycle in range(start_cycle, start_cycle + cycles):
        row = (np.arange(24, dtype=np.float64) * 0.5 +
               float(cycle) * (1.0 + 0.1 * np.arange(24)) +
               rng.normal(0.0, 0.01, size=24))
        features.append(row)
        sample_ids.append("{}_u{:04d}_c{:05d}".format(
            sample_prefix, unit, cycle))
    labels = [float(cycles - (cycle - start_cycle + 1))
              for cycle in range(start_cycle, start_cycle + cycles)]
    return (np.asarray(features, dtype=np.float64),
            np.asarray(labels, dtype=np.float64), sample_ids)


def reference_summary(features, sample_ids) -> np.ndarray:
    grouped = {}
    for index, sample_id in enumerate(sample_ids):
        unit, cycle = sample_id.rsplit("_c", 1)
        grouped.setdefault(unit, []).append((int(cycle), index))
    output = np.empty((len(features), round4.SUMMARY_DIM))
    for unit in sorted(grouped):
        items = sorted(grouped[unit])
        cycles = [wd.EngineCycle(
            cycle=cycle,
            features=tuple(float(v) for v in features[index]),
            settings=tuple(float(v) for v in features[index][21:24]))
            for cycle, index in items]
        windows = wd.build_windows_full(unit, cycles)
        matrix = np.asarray([wd.summary_vector(window) for window in windows])
        indices = [index for _, index in items]
        output[indices] = matrix
    return output


def make_official_checkpoint(path: Path, *, hidden: int = 4,
                             feature_count: int = 24) -> OfficialMlpArtifact:
    rng = np.random.default_rng(7)
    paths = ['[["key", "sensors"], ["index", {}]]'.format(index)
             for index in range(feature_count - 3)] + \
            ['[["key", "settings"], ["index", {}]]'.format(index)
             for index in range(3)]
    meta = {
        "format": OfficialMlpArtifact.FORMAT,
        "device": "cpu",
        "task": "regression",
        "seed": 42,
        "epochs": 1,
        "steps": 3,
        "hidden": hidden,
        "batch_size": 16,
        "parameter_count": feature_count * hidden + hidden + hidden + 1,
        "paths": paths,
        "classes": [],
        "learning_rate": 0.01,
        "target_mean": 50.0,
        "target_scale": 100.0,
    }
    from zhixun_engine.core.task_contract import TASK_CONTRACTS  # noqa: F401

    params = {"w1": rng.normal(0, 0.1, (feature_count, hidden)),
              "b1": rng.normal(0, 0.1, (hidden,)),
              "w2": rng.normal(0, 0.1, (hidden, 1)),
              "b2": rng.normal(0, 0.1, (1,))}
    first = {key: np.zeros_like(value) for key, value in params.items()}
    second = {key: np.ones_like(value) for key, value in params.items()}
    artifact = OfficialMlpArtifact(
        meta, params, first, second,
        np.zeros(feature_count), np.ones(feature_count))
    artifact.save(path)
    return artifact


class FakeEngineDriver:
    """最小 stream driver 事实接口（只暴露 round4 钩子需要的公开字段）。"""

    task_key = "C"
    task_type = "regression"
    unit_label = "cycles"
    metric_primary = "rmse"

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self._facts = {
            "checkpoint": {
                "path": str(self.checkpoint_path),
                "sha256": "sha256:" + sha256_file(self.checkpoint_path)},
        }

    def facts(self):
        return self._facts


class SummaryMatrixTest(unittest.TestCase):
    def test_matches_window_reference(self):
        f1, _, ids1 = synthetic_unit("fd001_train", 1, 40, seed=1)
        f2, _, ids2 = synthetic_unit("fd002_train", 2, 25, seed=2)
        features = np.vstack([f1, f2])
        ids = ids1 + ids2
        ours = round4.summary_matrix(features, ids)
        reference = reference_summary(features, ids)
        self.assertEqual(ours.shape, (65, 170))
        self.assertLess(float(np.abs(ours - reference).max()), 1e-9)

    def test_causal_future_edit_does_not_change_earlier_windows(self):
        features, _, ids = synthetic_unit("fd001_train", 3, 40, seed=3)
        baseline = round4.summary_matrix(features, ids)
        modified = features.copy()
        modified[25:] += 1000.0  # 只改 cycle 26 及以后
        changed = round4.summary_matrix(modified, ids)
        # cycle<=25 的窗口只依赖 cycle<=25 的行
        self.assertLess(float(np.abs(baseline[:25] - changed[:25]).max()), 1e-12)
        self.assertGreater(float(np.abs(baseline[25:] - changed[25:]).max()), 1.0)

    def test_short_prefix_dimensions(self):
        features, _, ids = synthetic_unit("fd001_train", 4, 3, seed=4)
        summary = round4.summary_matrix(features, ids)
        self.assertEqual(summary.shape, (3, round4.SUMMARY_DIM))
        valid_len = summary[:, 7 * round4.FEATURE_COUNT]
        is_short = summary[:, 7 * round4.FEATURE_COUNT + 1]
        self.assertEqual(list(valid_len), [1.0, 2.0, 3.0])
        self.assertEqual(list(is_short), [1.0, 1.0, 1.0])

    def test_requires_consecutive_trajectory(self):
        features, _, ids = synthetic_unit("fd001_train", 5, 12, seed=5)
        with self.assertRaises(round4.Round4Error):
            round4.summary_matrix(features[2:], ids[2:])


class UnitRelativeFeatureTest(unittest.TestCase):
    def test_baseline_is_causal_early_life_mean(self):
        features = np.zeros((30, 24))
        features[:, 0] = np.arange(30, dtype=np.float64)  # cycle t 值 = t-1
        ids = ["fd001_train_u0001_c{:05d}".format(t) for t in range(1, 31)]
        relative = round4.unit_relative_features(features, ids, baseline_cycles=10)
        # cycle t(<=10) 基线 = mean(0..t-1)；cycle t(>10) 基线 = mean(0..9)=4.5
        for t in range(1, 11):
            expected = float(t - 1) - float(np.mean(np.arange(t)))
            self.assertAlmostEqual(relative[t - 1, 0], expected, places=9)
        for t in range(11, 31):
            self.assertAlmostEqual(relative[t - 1, 0], float(t - 1) - 4.5, places=9)

    def test_future_edit_does_not_change_early_rows(self):
        features, _, ids = synthetic_unit("fd001_train", 6, 20, seed=6)
        baseline = round4.unit_relative_features(features, ids)
        modified = features.copy()
        modified[12:] += 100.0
        changed = round4.unit_relative_features(modified, ids)
        self.assertLess(float(np.abs(baseline[:11] - changed[:11]).max()), 1e-12)

    def test_design_dimension(self):
        features, _, ids = synthetic_unit("fd001_train", 7, 5, seed=7)
        predictions = np.linspace(10, 50, len(features))
        design = round4.unitrel_design(features, ids, predictions)
        self.assertEqual(design.shape, (len(features), 25))


class ModelFittingTest(unittest.TestCase):
    def _official(self) -> tuple:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "checkpoint.npz"
        artifact = make_official_checkpoint(path)
        return artifact, path

    def test_residual_ridge_recovers_linear_residual(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=(200, 24))
        truth = x @ rng.normal(size=24) + 3.0
        model = round4.fit_residual_model(
            kind=round4.KIND_RESIDUAL_RIDGE, features=x, residual=truth,
            params={"alpha": 1e-6})
        recovered = round4.residual_correction(model, x)
        self.assertLess(float(np.abs(recovered - truth).max()), 1e-4)

    def test_unitrel_predict_clips_and_nonnegative(self):
        official, _ = self._official()
        payload = dict(round4._official_arrays(official))
        payload["kind"] = np.asarray([round4.KIND_RESIDUAL_UNITREL])
        payload["res_mu"] = np.zeros(25)
        payload["res_scale"] = np.ones(25)
        payload["res_coef"] = np.ones(26) * 1000.0
        payload["shrink"] = np.asarray([1.0])
        payload["clip_cycles"] = np.asarray([5.0])
        payload["baseline_cycles"] = np.asarray([10.0])
        features, _, ids = synthetic_unit("fd001_train", 8, 15, seed=8)
        base = round4.mlp_predict_from_arrays(payload, features)
        values = round4.unitrel_predict(payload, features, ids)
        self.assertTrue(np.all(values >= 0.0))
        self.assertTrue(np.all(values <= base + 5.0 + 1e-9))
        self.assertTrue(np.any(values > base))  # 校正被裁剪后仍生效

    def test_temporal_ridge_deterministic(self):
        features, labels, ids = synthetic_unit("fd001_train", 9, 30, seed=9)
        params = dict(round4.DEFAULT_PARAMS[round4.KIND_TEMPORAL_RIDGE])
        first = round4.fit_temporal_model(
            kind=round4.KIND_TEMPORAL_RIDGE, features=features, labels=labels,
            sample_ids=ids, params=params)
        second = round4.fit_temporal_model(
            kind=round4.KIND_TEMPORAL_RIDGE, features=features, labels=labels,
            sample_ids=ids, params=params)
        predicted_first = round4.temporal_predict(first, features, ids)
        predicted_second = round4.temporal_predict(second, features, ids)
        np.testing.assert_array_equal(predicted_first, predicted_second)
        self.assertTrue(np.all(predicted_first >= 0.0))

    def test_artifact_roundtrip_and_manifest(self):
        official, _ = self._official()
        features, labels, ids = synthetic_unit("fd001_train", 10, 20, seed=10)
        payload = dict(round4._official_arrays(official))
        payload["kind"] = np.asarray([round4.KIND_RESIDUAL_RIDGE])
        payload.update(round4.fit_residual_model(
            kind=round4.KIND_RESIDUAL_RIDGE, features=features,
            residual=labels - official.predict(features),
            params={"alpha": 10.0}))
        payload["shrink"] = np.asarray([1.0])
        payload["manifest_json"] = np.asarray([round4._manifest_json(
            round4.KIND_RESIDUAL_RIDGE, official=official,
            official_checkpoint_sha256="sha256:" + "a" * 64,
            preset={"preset_id": "unit-test"}, params={"alpha": 10.0})])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model" / "candidate.npz"
            digest = round4.save_artifact(path, payload)
            self.assertEqual(digest, sha256_file(path))
            self.assertEqual(round4.artifact_kind(path), round4.KIND_RESIDUAL_RIDGE)
            manifest = round4.artifact_manifest(path)
            self.assertEqual(manifest["module"], round4.MODULE)
            self.assertEqual(manifest["kind"], round4.KIND_RESIDUAL_RIDGE)
            direct = round4.residual_predict(payload, features)
            via_artifact = round4.predict_with_artifact(path, features, ids)
            np.testing.assert_array_equal(direct, via_artifact)

    def test_official_forward_matches_artifact_predict(self):
        official, _ = self._official()
        rng = np.random.default_rng(12)
        x = rng.normal(size=(32, 24)) * 50.0
        expected = official.predict(x)
        actual = round4.mlp_predict_from_arrays(round4._official_arrays(official), x)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


class StreamHookTest(unittest.TestCase):
    def _setup(self) -> tuple:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        checkpoint = root / "checkpoint.npz"
        make_official_checkpoint(checkpoint)
        driver = FakeEngineDriver(checkpoint)
        return driver, root

    def _fit_samples(self) -> list:
        samples = []
        for unit in range(1, 3):
            features, labels, ids = synthetic_unit("fd001_train", unit, 12,
                                                   seed=unit)
            for feature, label, sample_id in zip(features, labels, ids):
                samples.append(FitSample(
                    sample_id=sample_id,
                    features=[float(v) for v in feature],
                    label=float(label), source_event_id="init_fit"))
        return samples

    def test_train_and_predict_each_kind(self):
        driver, root = self._setup()
        for index, kind in enumerate(round4.KINDS):
            preset = {"preset_id": "unit-{}".format(kind), "kind": kind,
                      "custom_trainer_module": round4.MODULE,
                      "params": {}}
            base = ArmModel(arm_id="E2",
                            artifact_path=str(driver.checkpoint_path),
                            sha256=sha256_file(driver.checkpoint_path),
                            digests={}, meta={})
            candidate = round4.train_candidate(
                driver, base=base, fit_samples=self._fit_samples(),
                preset=preset, out_dir=root / "candidates",
                candidate_id="cand-{}".format(index), round_index=1)
            self.assertIsInstance(candidate, CandidateArtifact)
            self.assertTrue(Path(candidate.artifact_path).is_file())
            self.assertEqual(candidate.sha256,
                             sha256_file(Path(candidate.artifact_path)))
            self.assertEqual(candidate.meta["custom_predictor_module"],
                             round4.MODULE)
            self.assertEqual(candidate.meta["kind"], kind)
            model = ArmModel(arm_id=candidate.candidate_id,
                             artifact_path=candidate.artifact_path,
                             sha256=candidate.sha256,
                             digests=dict(candidate.digests),
                             meta=dict(candidate.meta))
            features, _, ids = synthetic_unit("fd002_train", 9, 10, seed=9)
            prediction = round4.predict(
                driver, model=model, features=features, sample_ids=ids,
                scratch_dir=root / "scratch")
            self.assertEqual(len(prediction.values), len(features))
            self.assertTrue(all(value >= 0.0 for value in prediction.values))
            self.assertEqual(prediction.extra["round4_kind"], kind)

    def test_predict_rejects_tampered_artifact(self):
        driver, root = self._setup()
        preset = {"preset_id": "unit-tamper",
                  "kind": round4.KIND_RESIDUAL_RIDGE, "params": {}}
        base = ArmModel(arm_id="E2",
                        artifact_path=str(driver.checkpoint_path),
                        sha256=sha256_file(driver.checkpoint_path),
                        digests={}, meta={})
        candidate = round4.train_candidate(
            driver, base=base, fit_samples=self._fit_samples(), preset=preset,
            out_dir=root / "candidates", candidate_id="cand-t", round_index=1)
        model = ArmModel(arm_id="cand-t", artifact_path=candidate.artifact_path,
                         sha256="b" * 64, digests={}, meta=dict(candidate.meta))
        features, _, ids = synthetic_unit("fd002_train", 10, 8, seed=10)
        with self.assertRaises(round4.Round4Error):
            round4.predict(driver, model=model, features=features,
                           sample_ids=ids, scratch_dir=root / "scratch")

    def test_preset_kind_validation(self):
        with self.assertRaises(round4.Round4Error):
            round4._preset_kind({"preset_id": "bad", "kind": "not-a-kind"})
        self.assertEqual(round4._preset_kind(
            {"preset_id": "ok", "kind": round4.KIND_TEMPORAL_RIDGE}),
            round4.KIND_TEMPORAL_RIDGE)
        for kind in round4.KINDS:
            self.assertIn(kind, round4.DEFAULT_PARAMS)


class ConfigAndDecisionTest(unittest.TestCase):
    def test_r4_config_matches_frozen_split(self):
        self.assertTrue(CONFIG_PATH.is_file(), CONFIG_PATH)
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        rul = json.loads(RUL_SPLIT.read_text(encoding="utf-8"))
        self.assertEqual(config["schema"], "zxe-drift-stream-config/1.0")
        self.assertEqual(config["task_key"], "C")
        self.assertTrue(config["preregistered"])
        self.assertEqual(config["source"]["kind"], "engine_two_phase")
        self.assertEqual(config["source"]["split_config"],
                         "configs/data_splits/rul.json")
        init_fit = config["source"]["init_fit"]
        expected = rul["roles"]["init_fit"]["unit_ranges"][0]
        self.assertEqual((init_fit["subset"], init_fit["units"]),
                         (expected["subset"], [expected["start"], expected["end"]]))
        presets = config["fit_rule"]["presets"]
        ids = [preset["preset_id"] for preset in presets]
        self.assertEqual(len(ids), len(set(ids)))
        for preset in presets:
            if "custom_trainer_module" in preset:
                self.assertEqual(preset["custom_trainer_module"], round4.MODULE)
                self.assertIn(preset["kind"], round4.KINDS)
            else:  # 全层续训 control（官方 worker 路径，无自定义 trainer）
                self.assertEqual(preset["preset_id"], "continuation-lr0.0002")
        menu = config["decision"]["menu_presets"]
        self.assertTrue(set(menu).issubset(set(ids)))
        released = config["fit_rule"]["released_events_allowed"]
        self.assertTrue(released)
        budget = config["budget"]
        self.assertLessEqual(budget["max_total_candidates"], 3)
        self.assertLessEqual(budget["max_promotions"], 2)
        self.assertEqual(budget["max_qwen_calls"], 0)
        locked = config["source"]["locked_files"]
        for name in ("test_FD001.txt", "test_FD004.txt", "RUL_FD001.txt",
                     "RUL_FD004.txt"):
            self.assertIn(name, locked)
        self.assertNotIn("test_FD001", json.dumps(
            config["source"].get("features", "")))
        self.assertFalse(config["qwen"]["enabled"])

    def test_thresholds_verdict_logic(self):
        comparison = {
            "overall_rmse_relative": -0.02,
            "clean_holdout_rmse_relative": -0.01,
            "overestimate_rate_delta": 0.0,
            "positive_error_p95_relative": 0.0,
            "subset_relative": {"FD002": -0.02, "FD004": -0.01},
        }
        verdict = thresholds_verdict_stub(comparison)
        self.assertTrue(verdict["eligible"])
        regressed = dict(comparison, subset_relative={"FD002": 0.05})
        verdict = thresholds_verdict_stub(regressed)
        self.assertFalse(verdict["eligible"])
        self.assertIn("FD002", verdict["key_group_regressions"])
        weak = dict(comparison, overall_rmse_relative=-0.005)
        self.assertFalse(thresholds_verdict_stub(weak)["eligible"])

    def test_stream_gate_simulation_logic(self):
        comparison = {
            "event_relative": {
                "rul-dev-02": -0.03, "rul-dev-03": 0.005,
                "rul-dev-07": 0.01, "rul-dev-08": 0.001,
                "gate": 0.012,
            },
            "overestimate_rate_delta": -0.01,
        }
        simulation = stream_gate_simulation_stub(comparison)
        self.assertTrue(simulation["forward_gate_would_pass"])
        self.assertTrue(simulation["no_monitor_alert"])
        alerted = dict(comparison, event_relative={
            "rul-dev-02": -0.03, "rul-dev-07": 0.05})
        self.assertFalse(stream_gate_simulation_stub(alerted)["no_monitor_alert"])


def thresholds_verdict_stub(comparison):
    """复用对照脚本的阈值判定（避免重复实现规则）。"""

    import importlib.util

    path = REPO / "scripts" / "run_engine_round4_comparison.py"
    spec = importlib.util.spec_from_file_location("engine_round4_compare", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.thresholds_verdict(comparison)


def stream_gate_simulation_stub(comparison):
    import importlib.util

    path = REPO / "scripts" / "run_engine_round4_comparison.py"
    spec = importlib.util.spec_from_file_location(
        "engine_round4_compare_gate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.stream_gate_simulation(comparison)


if __name__ == "__main__":
    unittest.main()
