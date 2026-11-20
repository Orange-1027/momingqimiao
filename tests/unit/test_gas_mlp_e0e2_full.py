# -*- coding: utf-8 -*-
"""Cycle r2（气体全层续训 E0/E2）合成夹具（SYNTHETIC_ONLY；不依赖原始数据）。

覆盖 Lead 对 r2 的夹具要求：
1. 全层候选改变 w1/b1/w2/b2（与 head-only 的"只改头"相反），mean/scale 冻结为父值；
2. 候选为官方 contest.cpu-mlp.v1 且可由官方 Model.load 加载；
3. 门控 PASS 后晋升只从下一到达批次生效（门控批仍用旧现役封存模型）；
4. 回退必触发路径：晋升目标事件上 E2 < E0-阈值 → 回滚上一 stable champion，
   从下一批生效；同事件 PASS 候选被 PROMOTION_BLOCKED_BY_ROLLBACK 阻止；
5. r2 计划与 r1 冻结规则等价（合成模式只比对数据无关规则段）、r1 未被修改；
6. batch9/10 不打开、无 Qwen/云端；shadow 分与晋升后实际分分列。

夹具数据刻意模拟 T1 真实故事：init_fit 中 class4 与 class1 共享原型维度（历史混淆），
dev 事件中 class4 使用独立原型维度（漂移后可分辨），使全层续训在门控批上产生正向收益。
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness import mlp_e0e2_full  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head  # noqa: E402

BASELINE_DIR = REPO / "outputs" / "d0-1" / "baseline" / "A"
R1_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp.json"
R2_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
FEATURE_COUNT = 128
CLASS_NAMES = list(mlp_head.CLASS_NAMES)
LABELS = list(mlp_head.LABELS)
INIT_COUNTS = {1: 100, 2: 100, 3: 100, 4: 40, 5: 100, 6: 100}
EVENT_PER_CLASS = 40
INIT_MODEL_EPOCHS = 8
EVENTS = tuple(("gas-full-syn-{:02d}".format(index),
                "gas.syn.full{}".format(index), index) for index in range(1, 7))


def _feature_paths():
    return ["[[\"key\",\"features\"],[\"index\",{}]]".format(index)
            for index in range(FEATURE_COUNT)]


def _make_row(rng: random.Random, dim: int) -> list:
    row = [0.0] * FEATURE_COUNT
    row[dim] = 1.0
    for other in range(6):
        row[other] += (rng.random() - 0.5) * 0.04
    for other in range(6, FEATURE_COUNT):
        row[other] = (rng.random() - 0.5) * 0.02
    return row


class SyntheticFullSource:
    mode = "synthetic"

    def __init__(self, seed: int = 20261112) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self._init_fit = self._make_init_fit()
        self._old_domain = self._make_old_domain()
        self._events = [self._make_event(event_id, unit_id, order)
                        for event_id, unit_id, order in EVENTS]
        self.feature_reads = []
        self.label_reads = []

    def _make_init_fit(self) -> list:
        items = []
        for label in LABELS:
            for _ in range(INIT_COUNTS[label]):
                dim = 0 if label in (1, 4) else label - 1
                index = len(items)
                items.append({"sample_id": "gas.syn.init#row{:05d}".format(index),
                              "event_id": "init_fit",
                              "unit_id": "gas.syn.init", "label": label,
                              "features": tuple(_make_row(self.rng, dim))})
        return items

    def _make_old_domain(self) -> list:
        items = []
        for index, label in enumerate([label for label in LABELS for _ in range(10)]):
            dim = 0 if label in (1, 4) else label - 1
            items.append({"sample_id": "gas.syn.old#row{:05d}".format(index),
                          "event_id": "old_domain",
                          "unit_id": "gas.syn.old", "label": label,
                          "features": tuple(_make_row(self.rng, dim))})
        return items

    def _make_event(self, event_id: str, unit_id: str, order: int) -> dict:
        samples = []
        for label in LABELS:
            for _ in range(EVENT_PER_CLASS):
                dim = 3 if label == 4 else label - 1
                index = len(samples)
                samples.append({
                    "sample_id": "{}#row{:05d}".format(unit_id, index),
                    "event_id": event_id, "unit_id": unit_id, "label": label,
                    "features": tuple(_make_row(self.rng, dim))})
        return {"event_id": event_id, "unit_id": unit_id, "order": order,
                "samples": samples}

    def load_init_and_audit(self):
        return {"init_fit": [dict(item) for item in self._init_fit],
                "old_domain_audit": [dict(item) for item in self._old_domain]}

    def begin_event(self, event):
        unit_id = event["unit_id"]
        data = next(item for item in self._events if item["unit_id"] == unit_id)
        digest = mlp_head.sha256_bytes(json.dumps(
            [list(sample["features"]) for sample in data["samples"]],
            ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.feature_reads.append({"unit_id": unit_id, "phase": "features_only",
                                   "file_sha256": digest,
                                   "rows": len(data["samples"])})
        return {"unit_id": unit_id,
                "sample_ids": [sample["sample_id"] for sample in data["samples"]],
                "features": [sample["features"] for sample in data["samples"]],
                "file_sha256": digest, "n_rows": len(data["samples"])}

    def read_labels(self, unit_id):
        data = next(item for item in self._events if item["unit_id"] == unit_id)
        digest = mlp_head.sha256_bytes(json.dumps(
            [list(sample["features"]) for sample in data["samples"]],
            ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.label_reads.append({"unit_id": unit_id, "phase": "labels_after_seal",
                                 "file_sha256": digest,
                                 "rows": len(data["samples"])})
        return {"labels": [sample["label"] for sample in data["samples"]],
                "file_sha256": digest}


def _build_fixture(root: Path) -> dict:
    import numpy as np

    source = SyntheticFullSource()
    package = mlp_head.OfficialBaselinePackage(BASELINE_DIR)
    package.require_verified()
    Model = package.model_class()
    loaded = source.load_init_and_audit()
    init_fit = loaded["init_fit"]
    x = np.asarray([item["features"] for item in init_fit], dtype=np.float64)
    y = np.asarray([item["label"] - 1 for item in init_fit], dtype=np.int64)
    model = Model("classification", _feature_paths(), CLASS_NAMES, x, y,
                  hidden=32, seed=42)
    model.fit(x, y, INIT_MODEL_EPOCHS)  # 夹具的历史官方格式模型（合成构造）
    scratch = root / "scratch"
    scratch.mkdir(parents=True)
    raw = package.save_model_bytes(model, scratch)
    artifact_path = root / "initial-checkpoint.npz"
    artifact_path.write_bytes(raw)
    initial_sha = mlp_head.sha256_bytes(raw)
    profile_path = BASELINE_DIR / "baselines" / "configs" / "A.json"
    engine = mlp_head.OfficialMlpEngine(
        baseline_dir=BASELINE_DIR, package=package, worker_python=None,
        repo_root=REPO, feature_paths=_feature_paths(), classes=CLASS_NAMES,
        profile_path=profile_path,
        profile_sha256=mlp_head.sha256_file(profile_path), use_worker=False)
    plan = copy.deepcopy(json.loads(R2_PLAN.read_text(encoding="utf-8")))
    plan["initial_artifact"] = {"path": str(artifact_path),
                                "sha256": "sha256:" + initial_sha,
                                "format": mlp_head.OFFICIAL_FORMAT}
    plan["event_rounds"]["dev_events"] = [
        {"event_id": event["event_id"], "unit_id": event["unit_id"],
         "order": event["order"], "role": "dev_stream",
         "fit_eligible_from_round": event["order"],
         "prediction_seal": "before_label_release",
         "label_release": "after_verified_seal"}
        for event in source._events]
    plan["roles"] = {
        "init_fit": {"unit_ids": ["gas.syn.init"],
                     "expected_rows": len(loaded["init_fit"])},
        "dev_stream": {"unit_ids": [event["unit_id"] for event in source._events],
                       "expected_rows": sum(len(event["samples"])
                                            for event in source._events)},
        "locked_final": {"unit_ids": [], "expected_rows": 0,
                         "expected_rows_by_unit": {}},
        "old_domain_audit": {"unit_ids": ["gas.syn.old"],
                             "expected_rows": len(loaded["old_domain_audit"])},
        "candidate_gate": {"unit_ids": []},
    }
    plan["streams"] = {"final": {"purpose": "synthetic", "events": []}}
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    return {"source": source, "engine": engine, "package": package,
            "plan_path": plan_path, "plan": plan,
            "artifact_path": artifact_path, "initial_sha": initial_sha}


class GasMlpE0E2FullSyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BASELINE_DIR.is_dir():
            raise unittest.SkipTest("缺少工程内官方 baselines/model.py（{}）".format(
                BASELINE_DIR))
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls._tmp.name)
        cls.fixture = _build_fixture(cls.root / "fixture")
        cls.r1_snapshot = {
            "r1_plan_sha256": mlp_head.sha256_file(R1_PLAN),
            "r1_result_sha256": None,
        }
        r1_result = (REPO / "outputs" / "experiments" / "d1-mlp-e0e2"
                     / "gas-mlp-e0e2-20261111T200003Z-95c2f762" / "result.json")
        if r1_result.is_file():
            cls.r1_snapshot["r1_result_sha256"] = mlp_head.sha256_file(r1_result)
        cls.result = mlp_e0e2_full.run_mlp_e0e2_full(
            plan_path=cls.fixture["plan_path"], data_root=None,
            out_root=cls.root / "runs", experiment_id="synthetic-r2-full",
            operator="unittest", swanlab_mode="none", mode="synthetic",
            engine=cls.fixture["engine"], source=cls.fixture["source"],
            package=cls.fixture["package"], feature_paths=_feature_paths(),
            classes=CLASS_NAMES, repo_root=REPO)
        cls.exp_dir = Path(cls.result["paths"]["experiment_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # -- 全局 ------------------------------------------------------------
    def test_status_checks_and_evidence_scope(self):
        self.assertEqual(self.result["status"], "COMPLETED",
                         [item for item in self.result["checks"]
                          if item["status"] == "FAIL"])
        self.assertEqual(self.result["cycle"], "r2")
        self.assertEqual(self.result["evidence_class"], "SYNTHETIC_ONLY")
        self.assertEqual(self.result["evidence_scope"],
                         "DEV_REPLAY_OBSERVED_BATCHES")
        self.assertFalse(self.result["independent_evidence"])
        failed = [item["id"] for item in self.result["checks"]
                  if item["status"] != "PASS"]
        self.assertEqual(failed, [])
        check = next(item for item in self.result["checks"]
                     if item["id"] == "plan_equivalent_to_r1_frozen_rules")
        self.assertEqual(check["status"], "PASS")
        self.assertEqual(check["evidence"]["mode"], "synthetic_rule_subset")
        check = next(item for item in self.result["checks"]
                     if item["id"] == "r1_untouched")
        self.assertEqual(check["status"], "PASS")
        # r1 计划与 r1 正式运行结果在夹具运行前后未变
        self.assertEqual(mlp_head.sha256_file(R1_PLAN),
                         self.r1_snapshot["r1_plan_sha256"])
        r1_result = (REPO / "outputs" / "experiments" / "d1-mlp-e0e2"
                     / "gas-mlp-e0e2-20261111T200003Z-95c2f762" / "result.json")
        if self.r1_snapshot["r1_result_sha256"] is not None:
            self.assertEqual(mlp_head.sha256_file(r1_result),
                             self.r1_snapshot["r1_result_sha256"])

    # -- 夹具要求 1：全层候选改变 w1/b1，mean/scale 冻结 -------------------
    def test_full_layer_candidates_change_all_weights_and_freeze_norm(self):
        self.assertTrue(self.result["candidates"], "夹具应至少训练出 1 个全层候选")
        for candidate in self.result["candidates"]:
            change = candidate["comparison"]
            self.assertFalse(change["only_head_changed"], change)
            self.assertTrue(change["mean_equal"])
            self.assertTrue(change["scale_equal"])
            for name in ("w1", "b1", "w2", "b2"):
                self.assertTrue(change["tensors"][name]["changed"], name)
            self.assertEqual(candidate["training_scope"], "full_layer_r2")
            # 同步数预算（r2 与 r1 一致：5 epoch × ceil(n/128)）
            self.assertEqual(
                candidate["training"]["steps_after"],
                candidate["training"]["steps_before"]
                + 5 * candidate["training"]["steps_per_epoch"])
            self.assertEqual(candidate["training"]["epochs_after"],
                             candidate["training"]["epochs_before"] + 5)
        check = next(item for item in self.result["checks"]
                     if item["id"] == "candidate_full_layer_update")
        self.assertEqual(check["status"], "PASS")

    # -- 夹具要求 2：官方格式可加载 --------------------------------------
    def test_official_format_loadable(self):
        for candidate in self.result["candidates"]:
            model = self.fixture["package"].load_model(Path(candidate["path"]))
            self.assertEqual(model.meta["format"], mlp_head.OFFICIAL_FORMAT)
            self.assertEqual(candidate["candidate_summary"]["format"],
                             mlp_head.OFFICIAL_FORMAT)
            self.assertEqual(candidate["candidate_summary"]["classes"],
                             CLASS_NAMES)
            evidence = (self.exp_dir / "candidates" / candidate["candidate_id"]
                        / "checkpoint.npz")
            self.assertTrue(evidence.is_file())
            self.assertEqual(mlp_head.sha256_file(evidence),
                             candidate["artifact_sha256"])

    # -- 夹具要求 3：门控 PASS 后只从下一批生效 --------------------------
    def test_promotion_effective_from_next_arrival_only(self):
        promoted = [item for item in self.result["promotions"]
                    if item.get("promoted")]
        self.assertTrue(promoted, "夹具应至少发生一次门控 PASS 晋升")
        rows = {row["event_id"]: row for row in self.result["per_batch"]}
        for promotion in promoted:
            gate_event_id = promotion["gate_batch_event_id"]
            effective_event_id = promotion["effective_event_id"]
            self.assertEqual(rows[gate_event_id]["sealed_model_sha256"]["E2"],
                             promotion["previous_champion_sha256"])
            self.assertEqual(rows[effective_event_id]["sealed_model_sha256"]["E2"],
                             promotion["new_champion_sha256"])
            actual = rows[effective_event_id]["post_promotion_actual_scores"]
            self.assertIsNotNone(actual)
            self.assertEqual(actual["candidate_id"], promotion["candidate_id"])
            self.assertEqual(actual["sealed_model_sha256"],
                             promotion["new_champion_sha256"])
            self.assertEqual(actual["source"], "封存预测评分（非事后反事实）")
        # shadow 分与 actual 分分列
        gate_rows = [row for row in self.result["per_batch"]
                     if row["gate_shadow_scores"]]
        self.assertTrue(gate_rows)
        for row in gate_rows:
            self.assertIn("candidate_macro_f1", row["gate_shadow_scores"])
        check = next(item for item in self.result["checks"]
                     if item["id"] == "promotion_effective_from_next_arrival_only")
        self.assertEqual(check["status"], "PASS")
        self.assertTrue(self.result["post_promotion_scoring"])

    # -- 夹具要求 4：回退必触发路径 --------------------------------------
    def test_rollback_forced_path(self):
        fixture = _build_fixture(Path(self.root) / "rollback-fixture")
        plan = copy.deepcopy(json.loads(
            Path(fixture["plan_path"]).read_text(encoding="utf-8")))
        plan["rollback_rule"]["drop_threshold"] = -10.0  # 必触发
        plan["rollback_rule"]["max_rollbacks"] = 1
        plan_path = Path(self.root) / "rollback-plan.json"
        plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                             encoding="utf-8")
        result = mlp_e0e2_full.run_mlp_e0e2_full(
            plan_path=plan_path, data_root=None,
            out_root=Path(self.root) / "rollback-runs",
            experiment_id="synthetic-r2-rollback", operator="unittest",
            swanlab_mode="none", mode="synthetic", engine=fixture["engine"],
            source=SyntheticFullSource(), package=fixture["package"],
            feature_paths=_feature_paths(), classes=CLASS_NAMES, repo_root=REPO,
            skip_plan_equivalence=True)
        self.assertEqual(result["status"], "COMPLETED",
                         [item for item in result["checks"]
                          if item["status"] != "PASS"])
        triggered = [item for item in result["rollbacks"]
                     if item.get("triggered")]
        self.assertEqual(len(triggered), 1, result["rollbacks"])
        rollback = triggered[0]
        self.assertEqual(rollback["restored_sha256"], fixture["initial_sha"])
        rows = {row["event_id"]: row for row in result["per_batch"]}
        self.assertEqual(
            rows[rollback["effective_from_event_id"]]["sealed_model_sha256"]["E2"],
            rollback["restored_sha256"])
        self.assertEqual(rows[rollback["event_id"]]["rollback_this_event"]["code"],
                         "ROLLBACK_TRIGGERED")
        # 回退记录前后 sha 与回退候选
        self.assertNotEqual(rollback["rolled_from_sha256"],
                            rollback["restored_sha256"])
        self.assertTrue(rollback["rolled_back_candidate"])
        check = next(item for item in result["checks"]
                     if item["id"] == "rollback_rule_evidence")
        self.assertEqual(check["status"], "PASS")

    # -- 夹具要求 5：batch9/10 不打开、无 Qwen/云端 ----------------------
    def test_locked_final_and_no_cloud(self):
        self.assertEqual(self.result["locked_final"]["file_open_counts"], {})
        self.assertFalse(self.result["locked_final"]["loaded_features"])
        self.assertEqual(self.result["qwen_calls"], 0)
        self.assertEqual(self.result["cloud_writes"], 0)
        check = next(item for item in self.result["checks"]
                     if item["id"] == "locked_final_files_not_opened")
        self.assertEqual(check["status"], "PASS")
        check = next(item for item in self.result["checks"]
                     if item["id"] == "no_qwen_no_cloud")
        self.assertEqual(check["status"], "PASS")

    # -- 交付物 ----------------------------------------------------------
    def test_evidence_files(self):
        exp_dir = self.exp_dir
        for name in ("result.json", "per_batch.json", "per_batch_table.md",
                     "checks.json", "code_identity.json", "environment.json",
                     "preregistration.json", "swanlab_mapping.json"):
            self.assertTrue((exp_dir / name).is_file(), name)
        for directory in ("seals", "candidates", "ledgers/export", "evidence",
                          "config", "diagnostics"):
            self.assertTrue((exp_dir / directory).is_dir(), directory)
        table = (exp_dir / "per_batch_table.md").read_text(encoding="utf-8")
        for expected in ("门控影子分", "晋升后实际分", "DEV_REPLAY"):
            self.assertIn(expected, table)
        checks = json.loads((exp_dir / "checks.json").read_text(encoding="utf-8"))
        self.assertEqual(checks["status"], "PASS")
        result = json.loads((exp_dir / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(result["cycle"], "r2")
        self.assertEqual(result["evidence_scope"], "DEV_REPLAY_OBSERVED_BATCHES")
        self.assertTrue((exp_dir / "evidence" / "plan_equivalence.json").is_file())
        self.assertTrue((exp_dir / "evidence" / "r1_integrity.json").is_file())
        self.assertTrue((exp_dir / "evidence" / "post_promotion.json").is_file())


if __name__ == "__main__":
    unittest.main()
