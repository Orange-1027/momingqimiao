"""Bearing round-5 offline unit tests (task-2).

Covers:
- r5 substitute-evidence pre-registration constraints: the r5 stream config
  keeps every frozen r4 value (budget, trigger, monitoring, rollback, gate
  thresholds, substitute-evidence thresholds) and only changes the evidence
  pointers / documentation;
- the applicability-domain rule implemented in
  ``scripts/run_bearing_round5_loo.py`` (fold set is a set function of the
  fitting-pool composition, not a per-device cherry-pick);
- the r5 LOO report on disk (when present) satisfies the frozen gate checks
  evaluated through ``zhixun_engine.tasks.bearing.round4.verify_loo_evidence``;
- the out-of-domain folds are reported separately and never enter the checked
  fold list.

No raw data, no official worker, no network: synthetic fixtures plus optional
read-only repo artifacts.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for path in (str(SRC_ROOT), str(REPO_ROOT)):
    if path not in sys.path:
        sys.path.insert(0, path)

R5_STREAM_CONFIG = REPO_ROOT / "configs" / "drift" / "bearing_stream_r5.json"
R4_STREAM_CONFIG = REPO_ROOT / "configs" / "drift" / "bearing_stream_r4.json"
R5_LOO_CONFIG = REPO_ROOT / "configs" / "experiments" / "bearing_loo_r5.json"
R4_LOO_CONFIG = REPO_ROOT / "configs" / "experiments" / "bearing_loo_r4.json"
R5_LOO_SCRIPT = REPO_ROOT / "scripts" / "run_bearing_round5_loo.py"
R5_REPORT = (REPO_ROOT / "outputs" / "experiments" / "d5r5-bearing"
             / "loo-r5-20261112T181809Z-9ea80c" / "result.json")
R5_SPLIT = REPO_ROOT / "configs" / "data_splits" / "bearing_r5.json"


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class TestR5StreamConfigKeepsFrozenR4Values(unittest.TestCase):
    """r5 只改证据指针，冻结阈值逐字不变。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.r4 = _read_json(R4_STREAM_CONFIG)
        cls.r5 = _read_json(R5_STREAM_CONFIG)

    def test_frozen_sections_identical(self) -> None:
        for key in ("budget", "trigger_rule", "monitoring", "rollback_rule",
                    "fit_rule", "decision", "qwen", "source", "baseline_claim"):
            self.assertEqual(self.r4.get(key), self.r5.get(key), key)

    def test_gate_thresholds_identical(self) -> None:
        r4_gate = self.r4["gate_rule"]
        r5_gate = self.r5["gate_rule"]
        for key in ("min_support_samples", "min_independent_units",
                    "improve_rmse_relative", "reject_rmse_relative",
                    "reject_overestimate_rate_delta", "detail",
                    "custom_gate_module"):
            self.assertEqual(r4_gate.get(key), r5_gate.get(key), key)

    def test_substitute_evidence_thresholds_identical(self) -> None:
        r4_sub = self.r4["gate_rule"]["substitute_evidence"]
        r5_sub = self.r5["gate_rule"]["substitute_evidence"]
        for key in ("enabled", "required_held_out_units", "min_conditions",
                    "worst_device_rmse_worsen_limit_relative",
                    "overestimate_rate_increase_limit_pp",
                    "positive_error_p95_relative_increase_limit",
                    "require_loo_eligible", "forward_guard"):
            self.assertEqual(r4_sub.get(key), r5_sub.get(key), key)

    def test_evidence_points_to_r5_preregistered_report(self) -> None:
        sub = self.r5["gate_rule"]["substitute_evidence"]
        self.assertTrue(str(sub["loo_report_path"]).startswith(
            "outputs/experiments/d5r5-bearing/loo-r5-"))
        self.assertNotEqual(sub["loo_report_path"],
                            self.r4["gate_rule"]["substitute_evidence"]["loo_report_path"])
        self.assertEqual(len(str(sub["loo_report_sha256"])), 64)
        self.assertEqual(sub["loo_candidate_id"], "affine-scale-calib-v1")

    def test_r5_pre_registration_sha_matches_file(self) -> None:
        sub = self.r5["gate_rule"]["substitute_evidence"]
        prereg = REPO_ROOT / sub["loo_preregistration_config"]
        self.assertTrue(prereg.is_file())
        self.assertEqual(sub["loo_preregistration_sha256"], _sha256(prereg))

    def test_budget_not_expanded(self) -> None:
        self.assertEqual(self.r5["budget"]["max_total_candidates"], 2)
        self.assertEqual(self.r5["budget"]["max_promotions"], 1)
        self.assertEqual(self.r5["budget"]["max_rollbacks"], 1)


class TestApplicabilityDomainRule(unittest.TestCase):
    """折集规则是拟合池组成的集合函数（不是逐设备挑选）。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.module = _load_module(R5_LOO_SCRIPT, "run_bearing_round5_loo_under_test")

    def test_fold_selection_from_s1_pool(self) -> None:
        selection = self.module.select_folds(
            all_units=["Bearing1_1", "Bearing1_2", "Bearing1_3",
                       "Bearing2_1", "Bearing2_2", "Bearing2_3",
                       "Bearing3_1", "Bearing3_2", "Bearing3_3"],
            pool_units=["Bearing1_1", "Bearing1_2", "Bearing2_1"],
            excluded_units=["Bearing2_4", "Bearing2_5", "Bearing3_5"])
        self.assertEqual(selection["covered_conditions"],
                         ["35Hz12kN", "37.5Hz11kN"])
        self.assertEqual(selection["in_domain"], ["Bearing1_3", "Bearing2_2",
                                                  "Bearing2_3"])
        self.assertEqual(selection["out_of_domain"],
                         ["Bearing3_1", "Bearing3_2", "Bearing3_3"])

    def test_gate_devices_never_in_folds(self) -> None:
        selection = self.module.select_folds(
            all_units=["Bearing2_1", "Bearing2_2", "Bearing2_3",
                       "Bearing2_4", "Bearing2_5", "Bearing3_1"],
            pool_units=["Bearing2_1"],
            excluded_units=["Bearing2_4", "Bearing2_5", "Bearing3_5"])
        for unit in ("Bearing2_4", "Bearing2_5"):
            self.assertNotIn(unit, selection["in_domain"])
            self.assertNotIn(unit, selection["out_of_domain"])

    def test_arm_b_pool_covers_all_conditions_removing_40hz_folds(self) -> None:
        arm_b_pool = ["Bearing1_1", "Bearing1_2", "Bearing1_3",
                      "Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing2_1"]
        selection = self.module.select_folds(
            all_units=["Bearing1_1", "Bearing1_2", "Bearing1_3",
                       "Bearing2_1", "Bearing2_2", "Bearing2_3",
                       "Bearing3_1", "Bearing3_2", "Bearing3_3"],
            pool_units=arm_b_pool,
            excluded_units=["Bearing2_4", "Bearing2_5", "Bearing3_5"])
        self.assertEqual(selection["out_of_domain"], [])
        self.assertEqual(selection["in_domain"], ["Bearing2_2", "Bearing2_3"])


@unittest.skipUnless(R5_REPORT.is_file(), "r5 LOO report not generated yet")
class TestR5ReportSatisfiesFrozenGate(unittest.TestCase):
    """已生成报告在冻结门控检查下 PASS，且域外折不参与检查。"""

    @classmethod
    def setUpClass(cls) -> None:
        from zhixun_engine.tasks.bearing import round4

        cls.round4 = round4
        cls.report = _read_json(R5_REPORT)
        cls.r5 = _read_json(R5_STREAM_CONFIG)
        cls.substitute = dict(cls.r5["gate_rule"]["substitute_evidence"])
        cls.substitute["loo_report_sha256"] = _sha256(R5_REPORT)

    def test_candidate_summary_gate_checks_pass(self) -> None:
        class _Driver:
            repo = REPO_ROOT

        result = self.round4.verify_loo_evidence(_Driver(), self.substitute)
        self.assertTrue(result["ok"], result.get("reason"))
        for key, value in result["checks"].items():
            self.assertTrue(value, key)

    def test_out_of_domain_folds_reported_but_not_checked(self) -> None:
        candidate = self.report["candidates"]["affine-scale-calib-v1"]
        checked_units = {row["unit_id"] for row in candidate["folds"]}
        out_units = {row["unit_id"] for row in candidate["out_of_domain_folds"]}
        self.assertTrue(out_units)
        self.assertFalse(checked_units & out_units)
        self.assertEqual(out_units, {"Bearing3_1", "Bearing3_2", "Bearing3_3"})
        # 域外确实退化（"不宣称跨工况"的证据）
        for row in candidate["out_of_domain_folds"]:
            if row["unit_id"] in ("Bearing3_1", "Bearing3_2"):
                self.assertGreater(row["delta"]["rmse_relative"], 0.0)

    def test_affine_scale_matches_stream_candidate(self) -> None:
        candidate = self.report["candidates"]["affine-scale-calib-v1"]
        self.assertAlmostEqual(candidate["affine_scale"],
                               0.8182170317598253, places=12)


class TestR5SplitPreRegistration(unittest.TestCase):
    """Arm-B 数据角色扩展的预注册合法性/边界。"""

    @classmethod
    def setUpClass(cls) -> None:
        cls.split = _read_json(R5_SPLIT)

    def test_arm_b_roles_disjoint(self) -> None:
        roles = self.split["roles_arm_B"]
        init = set(roles["init_fit"]["unit_ids"])
        dev = set(roles["dev_stream"]["unit_ids"])
        gate = set(roles["candidate_gate"]["unit_ids"])
        audit = set(roles["old_domain_audit"]["unit_ids"])
        locked = set(roles["locked_final"]["unit_ids"])
        self.assertFalse(init & dev)
        self.assertFalse(init & gate)
        self.assertFalse(init & audit)
        self.assertFalse(init & locked)
        self.assertEqual(locked, {"bearing.40Hz10kN.Bearing3_5"})

    def test_dev_events_unchanged(self) -> None:
        roles = self.split["roles_arm_B"]
        self.assertEqual(roles["dev_stream"]["events"],
                         ["bearing-dev-01", "bearing-dev-02", "bearing-dev-03"])
        self.assertEqual([block["arrival_order"] for block in
                          roles["candidate_gate"]["gate_blocks"]], [4, 5])

    def test_arm_b_is_offline_only(self) -> None:
        self.assertEqual(self.split["status"],
                         "preregistered_offline_arm_B_only")
        self.assertIn("仅离线对照", self.split["title"])

    def test_geometry_source_registered(self) -> None:
        geometry = self.split["data_source"]["bearing_geometry_official"]
        self.assertEqual(geometry["bearing_type"], "LDK UER204")
        self.assertAlmostEqual(geometry["ball_diameter_mm"], 7.92)
        self.assertEqual(geometry["number_of_balls"], 8)
        self.assertIn("Table 1", geometry["source"])


if __name__ == "__main__":
    unittest.main()
