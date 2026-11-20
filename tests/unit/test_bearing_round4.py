"""Bearing round-4 offline unit tests (task-3).

Covers:
- ``zhixun_engine.tasks.bearing.round4`` gate substitute-evidence logic
  (PASS_SUBSTITUTE_LOO / DEFER fallback / REJECT regressions / sha guard);
- calibration predictor math (affine scale, Ridge residual);
- ``aggregate_fold_rows`` pre-registered eligibility rule from the LOO script;
- the r4 stream config preselection constraints (when the config exists).

No raw data, no official worker, no network: fully synthetic fixtures.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

from zhixun_engine.harness.live_stream import ArmPrediction  # noqa: E402
from zhixun_engine.tasks.bearing import round4  # noqa: E402


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _fold(
    unit: str,
    condition: str,
    rmse_relative: float,
    *,
    over_pp: float = 0.0,
    p95_relative: float = 0.0,
    n: int = 400,
) -> Dict[str, Any]:
    return {
        "fold_id": "loo-{}".format(unit),
        "unit_id": unit,
        "condition": condition,
        "n_samples": n,
        "delta": {
            "rmse_relative": rmse_relative,
            "overestimate_rate_pp": over_pp,
            "positive_error_p95_relative": p95_relative,
        },
    }


def _loo_report(
    *,
    candidate_id: str = "diff-candidate",
    fold_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if fold_rows is None:
        fold_rows = []
        for condition, units in (
            ("35Hz12kN", ["Bearing1_1", "Bearing1_2", "Bearing1_3"]),
            ("37.5Hz11kN", ["Bearing2_1", "Bearing2_2", "Bearing2_3"]),
            ("40Hz10kN", ["Bearing3_1", "Bearing3_2", "Bearing3_3"]),
        ):
            for unit in units:
                fold_rows.append(
                    _fold(unit, condition, -0.03, over_pp=-0.2, p95_relative=-0.02)
                )
    deltas = [row["delta"]["rmse_relative"] for row in fold_rows]
    conditions: Dict[str, Any] = {}
    for row in fold_rows:
        entry = conditions.setdefault(
            row["condition"], {"n_folds": 0, "n_improved": 0, "consistent": True}
        )
        entry["n_folds"] += 1
        if row["delta"]["rmse_relative"] < 0:
            entry["n_improved"] += 1
    for condition, entry in conditions.items():
        entry["consistent"] = entry["n_improved"] >= 2
    summary = {
        "candidate_id": candidate_id,
        "family": "test_family",
        "folds": fold_rows,
        "mean_rmse_relative": sum(deltas) / len(deltas),
        "worst_fold_rmse_relative": max(deltas),
        "n_folds_improved_1pct": len(
            [value for value in deltas if value <= -0.01]
        ),
        "mean_overestimate_rate_delta_pp": sum(
            row["delta"]["overestimate_rate_pp"] for row in fold_rows
        )
        / len(fold_rows),
        "max_fold_p95_relative": max(
            row["delta"]["positive_error_p95_relative"] for row in fold_rows
        ),
        "condition_consistency": conditions,
        "condition_consistent_all": all(
            entry["consistent"] for entry in conditions.values()
        ),
        "eligible": True,
    }
    return {
        "schema": "zxe-bearing-loo-result/1.0",
        "candidates": {candidate_id: summary},
        "control": {},
    }


def _write_loo_report(directory: Path, report: Mapping[str, Any]) -> Path:
    path = directory / "loo-result.json"
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    return path


def _gate_rule(
    *,
    loo_path: Path,
    candidate_id: str = "diff-candidate",
    enabled: bool = True,
) -> Dict[str, Any]:
    return {
        "custom_gate_module": "zhixun_engine.tasks.bearing.round4",
        "min_support_samples": 200,
        "min_independent_units": 2,
        "improve_rmse_relative": -0.01,
        "reject_rmse_relative": 0.01,
        "reject_overestimate_rate_delta": 0.02,
        "substitute_evidence": {
            "enabled": enabled,
            "loo_report_path": str(loo_path),
            "loo_report_sha256": _sha256(loo_path),
            "loo_candidate_id": candidate_id,
            "required_held_out_units": 2,
            "min_conditions": 2,
            "worst_device_rmse_worsen_limit_relative": 0.02,
            "overestimate_rate_increase_limit_pp": 2.0,
            "positive_error_p95_relative_increase_limit": 0.05,
            "require_loo_eligible": True,
            "forward_guard": {
                "rmse_relative_max": 0.01,
                "overestimate_rate_delta_max": 0.02,
            },
        },
    }


def _metrics(
    *,
    rmse: float,
    overestimate_rate: float,
    p95: float,
    n: int = 533,
    units: int = 1,
) -> Dict[str, Any]:
    return {
        "rmse": rmse,
        "n_samples": n,
        "display": {
            "primary": rmse,
            "overestimate_rate": overestimate_rate,
            "overestimate_p95": p95,
            "support": n,
            "n_groups": units,
        },
        "groups": [{"group": "Bearing2_3", "count": n, "rmse": rmse}],
    }


class FakeGateDriver:
    def __init__(self, repo: Path) -> None:
        self.repo = repo


class FakePredictDriver:
    """Fake driver that returns a fixed official MLP output for custom predictors."""

    unit_label = "minutes"
    repo = Path(".")

    def __init__(self, values: Sequence[float]) -> None:
        self.values = [float(value) for value in values]
        self.calls = 0

    def _official_predict(self, *, model, features, sample_ids, scratch_dir):
        self.calls += 1
        return ArmPrediction(
            task_type="regression",
            values=list(self.values[: len(features)]),
            unit=self.unit_label,
            extra={"rows": len(features), "sample_ids": list(sample_ids)},
        )


class GateSubstituteEvidenceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tempdir = tempfile.TemporaryDirectory()
        self.repo = Path(self.tempdir.name)
        self.loo_path = _write_loo_report(self.repo, _loo_report())
        self.driver = FakeGateDriver(self.repo)
        self.candidate = _metrics(rmse=470.0, overestimate_rate=0.80, p95=640.0)
        self.incumbent = _metrics(rmse=480.0, overestimate_rate=0.79, p95=630.0)

    def tearDown(self) -> None:
        self.tempdir.cleanup()

    def test_pass_substitute_loo(self) -> None:
        verdict = round4.gate(
            self.driver,
            candidate=self.candidate,
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 533, "units": 1},
            gate_rule=_gate_rule(loo_path=self.loo_path),
        )
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict.decision, "PASS")
        self.assertEqual(verdict.reason_code, "PASS_SUBSTITUTE_LOO")
        detail = dict(verdict.detail)
        self.assertEqual(detail["certifying_evidence"], "pre_registered_whole_bearing_loo")
        self.assertTrue(detail["forward_guard"]["pass"])
        self.assertTrue(detail["loo_evidence"]["ok"])
        self.assertEqual(
            detail["loo_evidence"]["report_sha256_actual"], _sha256(self.loo_path)
        )
        self.assertEqual(len(detail["loo_evidence"]["held_out_units"]), 9)
        self.assertEqual(len(detail["loo_evidence"]["conditions"]), 3)

    def test_disable_returns_none(self) -> None:
        verdict = round4.gate(
            self.driver,
            candidate=self.candidate,
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 533, "units": 1},
            gate_rule=_gate_rule(loo_path=self.loo_path, enabled=False),
        )
        self.assertIsNone(verdict)

    def test_support_too_low_returns_none(self) -> None:
        verdict = round4.gate(
            self.driver,
            candidate=_metrics(rmse=470.0, overestimate_rate=0.8, p95=640.0, n=161),
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 161, "units": 1},
            gate_rule=_gate_rule(loo_path=self.loo_path),
        )
        self.assertIsNone(verdict)

    def test_sha_mismatch_returns_defer(self) -> None:
        rule = _gate_rule(loo_path=self.loo_path)
        rule["substitute_evidence"]["loo_report_sha256"] = "0" * 64
        verdict = round4.gate(
            self.driver,
            candidate=self.candidate,
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 533, "units": 1},
            gate_rule=rule,
        )
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict.decision, "DEFER")
        self.assertEqual(
            verdict.reason_code, "GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET"
        )
        self.assertFalse(
            verdict.detail["loo_evidence"]["checks"][
                "report_sha_matches_preregistration"
            ]
        )

    def test_regressed_candidate_rejected(self) -> None:
        verdict = round4.gate(
            self.driver,
            candidate=_metrics(rmse=530.0, overestimate_rate=0.81, p95=650.0),
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 533, "units": 1},
            gate_rule=_gate_rule(loo_path=self.loo_path),
        )
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict.decision, "REJECT")
        self.assertEqual(verdict.reason_code, "GATE_REGRESSED")

    def test_forward_guard_failure_returns_defer(self) -> None:
        # LOO evidence passes but the in-stream event shows > +1% RMSE: DEFER, not PASS.
        rule = _gate_rule(loo_path=self.loo_path)
        rule["substitute_evidence"]["forward_guard"]["rmse_relative_max"] = -0.05
        verdict = round4.gate(
            self.driver,
            candidate=self.candidate,
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 533, "units": 1},
            gate_rule=rule,
        )
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict.decision, "DEFER")
        self.assertEqual(
            verdict.reason_code, "GATE_SUBSTITUTE_FORWARD_GUARD_FAILED"
        )
        self.assertFalse(verdict.detail["forward_guard"]["pass"])

    def test_loo_evidence_not_eligible_returns_defer(self) -> None:
        report = _loo_report(
            fold_rows=[
                _fold("Bearing1_1", "35Hz12kN", 0.05),
                _fold("Bearing1_2", "35Hz12kN", 0.06),
                _fold("Bearing1_3", "35Hz12kN", 0.07),
                _fold("Bearing2_1", "37.5Hz11kN", 0.08),
                _fold("Bearing2_2", "37.5Hz11kN", 0.09),
                _fold("Bearing2_3", "37.5Hz11kN", 0.10),
                _fold("Bearing3_1", "40Hz10kN", 0.11),
                _fold("Bearing3_2", "40Hz10kN", 0.12),
                _fold("Bearing3_3", "40Hz10kN", 0.13),
            ]
        )
        path = _write_loo_report(self.repo, report)
        verdict = round4.gate(
            self.driver,
            candidate=self.candidate,
            incumbent=self.incumbent,
            static=self.incumbent,
            support={"n": 533, "units": 1},
            gate_rule=_gate_rule(loo_path=path),
        )
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict.decision, "DEFER")
        self.assertEqual(
            verdict.reason_code, "GATE_SUBSTITUTE_LOO_EVIDENCE_NOT_MET"
        )
        self.assertFalse(verdict.detail["loo_evidence"]["ok"])
        self.assertFalse(
            verdict.detail["loo_evidence"]["checks"][
                "direction_consistent_units_at_least_required"
            ]
        )


class CalibrationPredictorTest(unittest.TestCase):
    def test_affine_predictor(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        try:
            repo = Path(tempdir.name)
            artifact = {
                "schema": round4.ARTIFACT_SCHEMA,
                "candidate_id": "cand-affine",
                "family": "affine_scale",
                "base": {
                    "checkpoint_path": "base/checkpoint.npz",
                    "sha256": "a" * 64,
                    "steps": 825,
                    "epochs": 15,
                },
                "calibration": {"kind": "output_scale", "affine_scale": 0.5},
            }
            path = repo / "calibration.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            driver = FakePredictDriver([100.0, 200.0, 0.0])

            class Model:
                artifact_path = str(path)
                sha256 = "b" * 64
                meta = {"custom_predictor": "affine_scale", "steps": 825, "epochs": 15}

            prediction = round4.predict(
                driver,
                model=Model(),
                features=[[0.0] * 34, [1.0] * 34, [2.0] * 34],
                sample_ids=["s1", "s2", "s3"],
                scratch_dir=repo / "scratch",
            )
            self.assertIsNotNone(prediction)
            self.assertEqual(prediction.values, [50.0, 100.0, 0.0])
            self.assertEqual(driver.calls, 1)
            self.assertEqual(prediction.extra["custom_predictor"], "affine_scale")

            # ordinary official model (no custom meta) -> hook must return None
            class OfficialModel:
                artifact_path = str(repo / "official.npz")
                sha256 = "c" * 64
                meta = {"steps": 825, "epochs": 15}

            self.assertIsNone(
                round4.predict(
                    driver,
                    model=OfficialModel(),
                    features=[[0.0] * 34],
                    sample_ids=["s1"],
                    scratch_dir=repo / "scratch2",
                )
            )
        finally:
            tempdir.cleanup()

    def test_ridge_predictor_math(self) -> None:
        tempdir = tempfile.TemporaryDirectory()
        try:
            repo = Path(tempdir.name)
            artifact = {
                "schema": round4.ARTIFACT_SCHEMA,
                "candidate_id": "cand-ridge",
                "family": "ridge_residual",
                "base": {
                    "checkpoint_path": "base/checkpoint.npz",
                    "sha256": "d" * 64,
                    "steps": 825,
                    "epochs": 15,
                },
                "calibration": {
                    "kind": "ridge_residual",
                    "coefficients": [1.0] + [0.0] * 33,
                    "intercept": -2.0,
                    "scaler_mean": [10.0] * 34,
                    "scaler_scale": [2.0] * 34,
                    "alpha": 10.0,
                },
            }
            path = repo / "calibration.json"
            path.write_text(json.dumps(artifact), encoding="utf-8")
            driver = FakePredictDriver([100.0, 100.0])
            feature_a = [10.0] * 34
            feature_b = [12.0] * 34

            class Model:
                artifact_path = str(path)
                sha256 = "e" * 64
                meta = {
                    "custom_predictor": "ridge_residual",
                    "steps": 825,
                    "epochs": 15,
                }

            prediction = round4.predict(
                driver,
                model=Model(),
                features=[feature_a, feature_b],
                sample_ids=["s1", "s2"],
                scratch_dir=repo / "scratch",
            )
            self.assertIsNotNone(prediction)
            # correction: z = (x-mean)/scale; a -> 0; b -> 1; corr = z - 2
            self.assertAlmostEqual(prediction.values[0], 98.0, places=9)
            self.assertAlmostEqual(prediction.values[1], 99.0, places=9)
        finally:
            tempdir.cleanup()

    def test_fit_affine_scale(self) -> None:
        scale = round4.fit_affine_scale([100.0, 200.0], [50.0, 100.0])
        self.assertAlmostEqual(scale, 0.5, places=12)
        # degenerate all-zero predictions fall back to identity
        self.assertEqual(round4.fit_affine_scale([0.0, 0.0], [10.0, 20.0]), 1.0)


class TrainCandidateHookTest(unittest.TestCase):
    def test_official_preset_returns_none(self) -> None:
        class Driver:
            repo = Path(".")

        class Base:
            artifact_path = "base.npz"
            sha256 = "a" * 64
            meta = {"steps": 825, "epochs": 15}

        self.assertIsNone(
            round4.train_candidate(
                Driver(),
                base=Base(),
                fit_samples=[],
                preset={"preset_id": "continuation", "epochs": 1},
                out_dir=Path("."),
                candidate_id="cand-1",
                round_index=1,
            )
        )


def _load_loo_module():
    path = REPO_ROOT / "scripts" / "run_bearing_loo_r4.py"
    spec = importlib.util.spec_from_file_location("bearing_loo_r4_script", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class LooAggregationTest(unittest.TestCase):
    def _thresholds(self) -> Dict[str, Any]:
        return {
            "min_relative_improvement": 0.01,
            "key_group_rmse_worsen_limit_relative": 0.02,
            "overestimate_rate_increase_limit_pp": 2.0,
            "positive_error_p95_relative_increase_limit": 0.05,
            "min_folds_improved_1pct": 5,
        }

    def _fold(self, unit, condition, rmse_relative, over_pp=0.0, p95=0.0):
        return {
            "condition": condition,
            "delta": {
                "rmse_relative": rmse_relative,
                "overestimate_rate_pp": over_pp,
                "positive_error_p95_relative": p95,
            },
        }

    def test_passing_candidate(self) -> None:
        module = _load_loo_module()
        folds = []
        for condition, units in (
            ("35Hz12kN", ["Bearing1_1", "Bearing1_2", "Bearing1_3"]),
            ("37.5Hz11kN", ["Bearing2_1", "Bearing2_2", "Bearing2_3"]),
            ("40Hz10kN", ["Bearing3_1", "Bearing3_2", "Bearing3_3"]),
        ):
            for unit in units:
                folds.append(self._fold(unit, condition, -0.03, over_pp=-0.1))
        summary = module.aggregate_fold_rows(folds, self._thresholds())
        self.assertTrue(summary["eligible"])
        self.assertAlmostEqual(summary["mean_rmse_relative"], -0.03, places=12)
        self.assertTrue(summary["condition_consistent_all"])

    def test_worst_device_guard_rejects(self) -> None:
        module = _load_loo_module()
        folds = []
        for condition, units in (
            ("35Hz12kN", ["Bearing1_1", "Bearing1_2", "Bearing1_3"]),
            ("37.5Hz11kN", ["Bearing2_1", "Bearing2_2", "Bearing2_3"]),
            ("40Hz10kN", ["Bearing3_1", "Bearing3_2", "Bearing3_3"]),
        ):
            for index, unit in enumerate(units):
                value = -0.05
                if condition == "40Hz10kN" and index == 0:
                    value = 0.10
                folds.append(self._fold(unit, condition, value))
        summary = module.aggregate_fold_rows(folds, self._thresholds())
        self.assertFalse(summary["eligible"])
        self.assertFalse(
            summary["eligible_criteria"]["worst_fold_rmse_relative"]["pass"]
        )

    def test_overestimate_risk_rejects(self) -> None:
        module = _load_loo_module()
        folds = [
            self._fold("Bearing{}".format(index), condition, -0.03, over_pp=3.0)
            for index, condition in enumerate(
                ["35Hz12kN"] * 3 + ["37.5Hz11kN"] * 3 + ["40Hz10kN"] * 3
            )
        ]
        summary = module.aggregate_fold_rows(folds, self._thresholds())
        self.assertFalse(summary["eligible"])
        self.assertFalse(
            summary["eligible_criteria"]["mean_overestimate_rate_delta_pp"][
                "pass"
            ]
        )

    def test_condition_disagreement_rejects(self) -> None:
        module = _load_loo_module()
        folds = []
        for condition, units in (
            ("35Hz12kN", ["Bearing1_1", "Bearing1_2", "Bearing1_3"]),
            ("37.5Hz11kN", ["Bearing2_1", "Bearing2_2", "Bearing2_3"]),
            ("40Hz10kN", ["Bearing3_1", "Bearing3_2", "Bearing3_3"]),
        ):
            for index, unit in enumerate(units):
                value = -0.05 if index < 2 else 0.0
                if condition == "40Hz10kN":
                    value = 0.05 if index < 2 else 0.0
                folds.append(self._fold(unit, condition, value))
        summary = module.aggregate_fold_rows(folds, self._thresholds())
        self.assertFalse(summary["eligible"])
        self.assertFalse(summary["condition_consistent_all"])


class Round4ConfigTest(unittest.TestCase):
    """Guard the pre-registered r4 stream config (skipped until it exists)."""

    CONFIG = REPO_ROOT / "configs" / "drift" / "bearing_stream_r4.json"

    def setUp(self) -> None:
        if not self.CONFIG.is_file():
            self.skipTest("bearing_stream_r4.json not written yet")
        self.config = json.loads(self.CONFIG.read_text(encoding="utf-8"))

    def test_task_and_preregistration(self) -> None:
        self.assertEqual(self.config["task_key"], "B")
        self.assertTrue(self.config.get("preregistered"))
        self.assertEqual(self.config["evidence_class"], "A_SIMULATED")

    def test_locked_bearing_untouched(self) -> None:
        roles = dict(self.config["source"]["roles"])
        locked = [str(item) for item in roles["locked_units"]]
        self.assertTrue(any("Bearing3_5" in item for item in locked))
        for group in ("dev_units", "gate_units"):
            for item in roles[group]:
                self.assertNotIn("Bearing3_5", str(item["unit_id"]))
        audit = [str(item) for item in roles.get("audit_units") or []]
        self.assertTrue(any("Bearing1_5" in item for item in audit))

    def test_e0_e2_and_rollback_semantics_preserved(self) -> None:
        self.assertIn("maintain", self.config["baseline_claim"])
        self.assertIn("improve", self.config["baseline_claim"])
        self.assertIn("insufficient_support_rule", self.config["baseline_claim"])
        self.assertIn("monitoring", self.config)
        self.assertIn("rollback_rule", self.config)
        self.assertIn("budget", self.config)
        self.assertEqual(self.config["decision"]["policy"], "rule")

    def test_presets_are_executable(self) -> None:
        presets = self.config["fit_rule"]["presets"]
        self.assertGreaterEqual(len(presets), 1)
        for preset in presets:
            self.assertIn("preset_id", preset)
            self.assertTrue(str(preset.get("description") or "").strip())
            custom_trainer = preset.get("custom_trainer_module")
            if custom_trainer:
                self.assertEqual(
                    custom_trainer, "zhixun_engine.tasks.bearing.round4"
                )
                self.assertIn(
                    preset.get("custom_family"),
                    round4.CUSTOM_FAMILIES,
                )
            else:
                self.assertIn("epochs", preset)
                self.assertIn("learning_rate", preset)
        menu = self.config["decision"].get("menu_presets") or []
        preset_ids = {preset["preset_id"] for preset in presets}
        for preset_id in menu:
            self.assertIn(preset_id, preset_ids)

    def test_gate_substitute_evidence_registered(self) -> None:
        gate_rule = dict(self.config["gate_rule"])
        substitute = dict(gate_rule.get("substitute_evidence") or {})
        if not substitute:
            return
        self.assertTrue(substitute.get("enabled"))
        self.assertEqual(substitute.get("loo_report_path") is not None, True)
        sha = str(substitute.get("loo_report_sha256") or "")
        self.assertEqual(len(sha), 64)
        self.assertIn(substitute.get("loo_candidate_id"),
                      {"", None} | {str(substitute.get("loo_candidate_id"))})
        self.assertIn(
            gate_rule.get("custom_gate_module"),
            {None, "zhixun_engine.tasks.bearing.round4"},
        )
        forward = dict(substitute.get("forward_guard") or {})
        self.assertLessEqual(float(forward.get("rmse_relative_max", 0.01)), 0.02)
        self.assertLessEqual(
            float(forward.get("overestimate_rate_delta_max", 0.02)), 0.05
        )
        # evidence integrity must not be relaxed
        self.assertGreaterEqual(int(gate_rule.get("min_support_samples", 0)), 200)


class ConditionAwareCalibrationTest(unittest.TestCase):
    def _fit(self):
        rng = np.random.default_rng(7)
        features = np.vstack(
            [rng.normal(0.0, 0.1, size=(40, 6)), rng.normal(10.0, 0.1, size=(40, 6))]
        )
        conditions = ["35Hz12kN"] * 40 + ["37.5Hz11kN"] * 40
        # condition A: official prediction is 2x the truth -> a_A = 0.5
        # condition B: official prediction equals the truth -> a_B = 1.0
        truths = np.concatenate([np.full(40, 100.0), np.full(40, 80.0)])
        predictions = np.concatenate([np.full(40, 200.0), np.full(40, 80.0)])
        params = round4.fit_condition_affine(
            features=features,
            predictions=predictions,
            truths=truths,
            unit_conditions=conditions,
        )
        return params, features, predictions

    def test_per_condition_scales(self) -> None:
        params, features, predictions = self._fit()
        self.assertAlmostEqual(params["a_by_condition"]["35Hz12kN"], 0.5, places=9)
        self.assertAlmostEqual(
            params["a_by_condition"]["37.5Hz11kN"], 1.0, places=9
        )
        adjusted = round4.apply_condition_affine(
            params, features=features, predictions=predictions
        )
        self.assertAlmostEqual(adjusted[0], 100.0, places=6)
        self.assertAlmostEqual(adjusted[-1], 80.0, places=6)

    def test_out_of_distribution_falls_back_to_identity(self) -> None:
        params, _features, predictions = self._fit()
        far = np.full((2, 6), 1000.0)
        adjusted = round4.apply_condition_affine(
            params, features=far, predictions=[120.0, 120.0]
        )
        self.assertEqual(adjusted, [120.0, 120.0])

    def test_segmented_affine(self) -> None:
        params = round4.fit_segmented_affine(
            predictions=[100.0, 100.0, 200.0, 200.0],
            truths=[50.0, 50.0, 200.0, 200.0],
        )
        self.assertAlmostEqual(params["threshold"], 150.0, places=9)
        self.assertAlmostEqual(params["a_low"], 0.5, places=9)
        self.assertAlmostEqual(params["a_high"], 1.0, places=9)
        adjusted = round4.apply_segmented_affine(
            params, predictions=[100.0, 150.0, 300.0]
        )
        self.assertEqual(adjusted, [50.0, 75.0, 300.0])

    def test_condition_affine_requires_fit_pool(self) -> None:
        with self.assertRaises(ValueError):
            round4.fit_condition_affine(
                features=np.zeros((0, 4)),
                predictions=[],
                truths=[],
                unit_conditions=[],
            )


if __name__ == "__main__":
    unittest.main()
