# -*- coding: utf-8 -*-
"""气体官方 MLP 版 E0/E2 合成夹具验证（SYNTHETIC_ONLY；不依赖原始数据）。

覆盖任务要求的六项夹具断言（真实运行前必须全 PASS）：
1. E0/E2 两臂初始制品摘要一致，且等于计划冻结值；
2. 候选仅分类头参数 (w2,b2) 变化，w1/b1/mean/scale 逐元素相等，隐藏层/归一化不变；
3. 封存前标签请求被拒绝（NO_PREDICTIONS_SEALED），下一批到达前取标签/特征被拒绝；
4. 当前批标签不进入该批预测：预测只使用 FeatureView（无标签），且预测封存早于标签解析；
5. 门控批不进入被门控候选的拟合（候选在门控批到达前冻结）；
6. 晋升只从下一到达批次生效（门控批用晋升前现役，生效批用新冠军）。

另外验证：候选 checkpoint 为官方 contest.cpu-mlp.v1 且能被官方 Model.load 加载、
触发/门控/预算记录完整、checks 全 PASS、trace 可复现、错误预注册摘要被拒绝。

全部使用合成 128 维特征与 1..6 标签；只使用工程内官方 baselines/model.py 的 Model 类
构造初始 checkpoint（不读数据根、不调用官方隔离 worker、不调用 Qwen）。
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness.mlp_e0e2 import run_mlp_e0e2  # noqa: E402
from zhixun_engine.tasks.gas.mlp_head import (  # noqa: E402
    CLASS_NAMES,
    FEATURE_COUNT,
    LABELS,
    OFFICIAL_FORMAT,
    OfficialBaselinePackage,
    OfficialMlpEngine,
    sha256_bytes,
    sha256_file,
)

BASELINE_DIR = REPO / "outputs" / "d0-1" / "baseline" / "A"
REAL_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp.json"
# 合成夹具设计（模拟"历史混淆 → 漂移后 class4 可分辨"的天然气故事）：
# - init_fit：class4 与 class1 特征同分布（历史混淆），class4 样本更少 → 初始模型 class4 recall 低；
# - dev 事件：class4 使用独立原型维度（漂移后新特征），class1 保持原分布；
# - 初始 checkpoint 用官方 Model.fit 在 init_fit 上训练（全层，epochs=8），候选只用分类头更新。
PER_EVENT_PER_CLASS = 40
INIT_FIT_PER_CLASS = {"1": 100, "2": 100, "3": 100, "4": 40, "5": 100, "6": 100}
INIT_MODEL_EPOCHS = 8
OLD_DOMAIN_PER_CLASS = 10
INIT_FIT_ROWS = sum(INIT_FIT_PER_CLASS.values())
DEV_ROWS = PER_EVENT_PER_CLASS * len(LABELS) * 6
EVENTS = (
    ("gas-syn-mlp-01", "gas.syn.batch1", 1),
    ("gas-syn-mlp-02", "gas.syn.batch2", 2),
    ("gas-syn-mlp-03", "gas.syn.batch3", 3),
    ("gas-syn-mlp-04", "gas.syn.batch4", 4),
    ("gas-syn-mlp-05", "gas.syn.batch5", 5),
    ("gas-syn-mlp-06", "gas.syn.batch6", 6),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _feature_paths() -> list:
    return ["[[\"key\",\"features\"],[\"index\",{}]]".format(index)
            for index in range(FEATURE_COUNT)]


def _make_rows(rng: random.Random, labels, prototype_dims=None) -> list:
    rows = []
    for index, label in enumerate(labels):
        dim = prototype_dims[index] if prototype_dims else label - 1
        row = [0.0] * FEATURE_COUNT
        row[dim] = 1.0
        for other in range(len(LABELS)):
            row[other] += (rng.random() - 0.5) * 0.04
        for other in range(len(LABELS), FEATURE_COUNT):
            row[other] = (rng.random() - 0.5) * 0.02
        rows.append(tuple(row))
    return rows


class SyntheticEventSource:
    """合成数据源：特征/答案只在评估侧；begin_event 只返回特征。"""

    mode = "synthetic"

    def __init__(self, seed: int = 20261112) -> None:
        rng = random.Random(seed)
        self.seed = seed
        self.feature_reads = []
        self.label_reads = []
        self.units = {}
        self.init_fit = self._init_fit(rng)
        self.old_domain = self._samples(rng, "old_domain", "gas.syn.old",
                                        OLD_DOMAIN_PER_CLASS)
        self.events = []
        for event_id, unit_id, order in EVENTS:
            labels = [label for label in LABELS for _ in range(PER_EVENT_PER_CLASS)]
            dims = [3 if label == 4 else label - 1 for label in labels]
            self.units[unit_id] = self._unit(rng, unit_id, labels, dims)
            self.events.append({
                "event_id": event_id, "unit_id": unit_id, "order": order,
                "role": "dev_stream", "fit_eligible_from_round": order,
                "prediction_seal": "before_label_release",
                "label_release": "after_verified_seal",
                "expected_rows": PER_EVENT_PER_CLASS * len(LABELS),
            })

    def _unit(self, rng: random.Random, unit_id: str, labels, dims) -> dict:
        features = _make_rows(rng, labels, dims)
        sample_ids = ["{}#row{:05d}".format(unit_id, index)
                      for index in range(len(labels))]
        return {"sample_ids": sample_ids, "features": features,
                "labels": [int(v) for v in labels]}

    def _init_fit(self, rng: random.Random) -> list:
        labels = ([label for label in LABELS
                   for _ in range(INIT_FIT_PER_CLASS[str(label)])])
        # 历史混淆：init_fit 中 class4 与 class1 使用同一原型维度（0）
        dims = [0 if label in (1, 4) else label - 1 for label in labels]
        data = self._unit(rng, "gas.syn.init", labels, dims)
        return [{"sample_id": data["sample_ids"][index], "event_id": "init_fit",
                 "unit_id": "gas.syn.init", "label": data["labels"][index],
                 "features": data["features"][index]}
                for index in range(len(labels))]

    def _samples(self, rng: random.Random, event_id: str, unit_id: str,
                 per_class: int) -> list:
        labels = [label for label in LABELS for _ in range(per_class)]
        dims = [3 if label == 4 else label - 1 for label in labels]
        data = self._unit(rng, unit_id, labels, dims)
        return [{"sample_id": data["sample_ids"][index], "event_id": event_id,
                 "unit_id": unit_id, "label": data["labels"][index],
                 "features": data["features"][index]}
                for index in range(len(labels))]

    # -- 接口 ------------------------------------------------------------
    def load_init_and_audit(self):
        return {"init_fit": list(self.init_fit),
                "old_domain_audit": list(self.old_domain)}

    def begin_event(self, event):
        unit_id = event["unit_id"]
        data = self.units[unit_id]
        digest = sha256_bytes(json.dumps(
            [list(row) for row in data["features"]],
            ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.feature_reads.append({"unit_id": unit_id, "phase": "features_only",
                                   "parsed_label": False, "file_sha256": digest,
                                   "rows": len(data["sample_ids"])})
        return {"unit_id": unit_id, "sample_ids": list(data["sample_ids"]),
                "features": list(data["features"]), "file_sha256": digest,
                "n_rows": len(data["sample_ids"])}

    def read_labels(self, unit_id):
        data = self.units[unit_id]
        digest = sha256_bytes(json.dumps(
            [list(row) for row in data["features"]],
            ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        self.label_reads.append({"unit_id": unit_id, "phase": "labels_after_seal",
                                 "parsed_features": False, "file_sha256": digest,
                                 "rows": len(data["labels"])})
        return {"labels": list(data["labels"]), "file_sha256": digest}


def _build_plan(plan_path: Path, artifact_path: Path, artifact_sha256: str,
                source: SyntheticEventSource) -> dict:
    plan = copy.deepcopy(json.loads(REAL_PLAN.read_text(encoding="utf-8")))
    total_dev = sum(event["expected_rows"] for event in source.events)
    plan["plan_id"] = "GAS-MLP-E0E2-SYNTHETIC-FIXTURE"
    plan["plan_version"] = "zxe-plan/synthetic-fixture-r1"
    plan["status"] = "pre_registered_before_run"
    plan["evidence_class"] = "SYNTHETIC_ONLY"
    plan["initial_artifact"] = {
        "path": str(artifact_path),
        "sha256": "sha256:" + artifact_sha256,
        "format": OFFICIAL_FORMAT,
        "task_type": "classification",
        "classes": list(CLASS_NAMES),
        "hidden": 32,
        "feature_count": FEATURE_COUNT,
        "seed": 42,
        "steps": 0,
        "epochs": 0,
        "parameter_count": 4326,
    }
    plan["roles"]["init_fit"]["unit_ids"] = ["gas.syn.init"]
    plan["roles"]["init_fit"]["expected_rows"] = len(source.init_fit)
    plan["roles"]["dev_stream"]["unit_ids"] = [unit for _e, unit, _o in EVENTS]
    plan["roles"]["dev_stream"]["expected_rows"] = total_dev
    plan["roles"]["locked_final"] = dict(plan["roles"]["locked_final"])
    plan["roles"]["locked_final"]["unit_ids"] = []
    plan["roles"]["locked_final"]["expected_rows"] = 0
    plan["roles"]["locked_final"]["expected_rows_by_unit"] = {}
    plan["roles"]["old_domain_audit"]["unit_ids"] = ["gas.syn.old"]
    plan["roles"]["old_domain_audit"]["expected_rows"] = len(source.old_domain)
    plan["roles"]["candidate_gate"] = dict(plan["roles"]["candidate_gate"])
    plan["roles"]["candidate_gate"]["unit_ids"] = []
    plan["event_rounds"]["dev_events"] = source.events
    plan["streams"] = {"final": {"purpose": "synthetic", "events": []}}
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    return plan


def _build_fixture(root: Path) -> dict:
    """构造合成计划/初始 checkpoint/引擎；返回可复用的夹具。"""
    source = SyntheticEventSource()
    package = OfficialBaselinePackage(BASELINE_DIR)
    package.require_verified()
    Model = package.model_class()
    init_x = _import_numpy().asarray([item["features"] for item in source.init_fit],
                                     dtype=_import_numpy().float64)
    init_y = _import_numpy().asarray([item["label"] - 1 for item in source.init_fit],
                                     dtype=_import_numpy().int64)
    model = Model("classification", _feature_paths(), list(CLASS_NAMES),
                  init_x, init_y, hidden=32, seed=42)
    # 初始 checkpoint 是本夹具的"官方格式历史模型"：在 init_fit 上全层训练 8 epoch
    # （合成夹具内部构造，不代表真实运行从未训练；真实运行的初始制品是 D0-4 冻结官方 checkpoint）。
    model.fit(init_x, init_y, INIT_MODEL_EPOCHS)
    scratch = root / "scratch"
    scratch.mkdir(parents=True)
    raw = package.save_model_bytes(model, scratch)
    artifact_path = root / "initial-checkpoint.npz"
    artifact_path.write_bytes(raw)
    artifact_sha = sha256_bytes(raw)
    profile_path = BASELINE_DIR / "baselines" / "configs" / "A.json"
    engine = OfficialMlpEngine(
        baseline_dir=BASELINE_DIR, package=package, worker_python=None,
        repo_root=REPO, feature_paths=_feature_paths(), classes=list(CLASS_NAMES),
        profile_path=profile_path, profile_sha256=_sha256_file(profile_path),
        use_worker=False)
    plan_path = root / "plan.json"
    plan = _build_plan(plan_path, artifact_path, artifact_sha, source)
    return {"source": source, "engine": engine, "plan_path": plan_path,
            "plan": plan, "artifact_path": artifact_path,
            "artifact_sha256": artifact_sha, "root": root}


def _import_numpy():
    import numpy

    return numpy


class GasMlpE0E2SyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BASELINE_DIR.is_dir():
            raise unittest.SkipTest("缺少工程内官方 baselines/model.py（{}）".format(
                BASELINE_DIR))
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls._tmp.name)
        cls.fixture = _build_fixture(cls.root / "fixture")
        cls.result = run_mlp_e0e2(
            plan_path=cls.fixture["plan_path"],
            data_root=None,
            out_root=cls.root / "runs",
            experiment_id="synthetic-fixture",
            operator="unittest",
            swanlab_mode="none",
            mode="synthetic",
            engine=cls.fixture["engine"],
            source=cls.fixture["source"],
            repo_root=REPO,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # -- 全局 ------------------------------------------------------------
    def test_status_and_checks_all_pass(self):
        self.assertEqual(self.result["status"], "COMPLETED", self.result.get("checks"))
        self.assertEqual(self.result["source_kind"], "SYNTHETIC_ONLY")
        self.assertEqual(self.result["evidence_class"], "SYNTHETIC_ONLY")
        failed = [item["id"] for item in self.result["checks"]
                  if item["status"] != "PASS"]
        self.assertEqual(failed, [], failed)
        self.assertEqual(self.result["qwen_calls"], 0)
        self.assertEqual(self.result["cloud_writes"], 0)
        self.assertEqual(len(self.result["per_batch"]), len(EVENTS))
        self.assertEqual(self.result["roles"]["init_fit_rows"], INIT_FIT_ROWS)
        self.assertEqual(self.result["roles"]["dev_rows"], DEV_ROWS)
        self.assertEqual(self.result["roles"]["old_domain_audit_rows"],
                         OLD_DOMAIN_PER_CLASS * len(LABELS))
        self.assertEqual(self.result["plan_sha256_before"],
                         self.result["plan_sha256_after"])

    # -- 断言 1：初始制品 -------------------------------------------------
    def test_initial_artifacts_identical(self):
        restore = self.result["initial_artifacts"]
        self.assertEqual(restore["arm-E0"]["artifact_sha256"],
                         restore["arm-E2"]["artifact_sha256"])
        self.assertEqual(restore["arm-E0"]["artifact_sha256"],
                         self.fixture["artifact_sha256"])
        check = next(item for item in self.result["checks"]
                     if item["id"] == "initial_artifacts_identical_and_frozen")
        self.assertEqual(check["status"], "PASS")
        # E0 全程封存模型摘要不变
        e0_models = {row["sealed_model_sha256"]["E0"] for row in self.result["per_batch"]}
        self.assertEqual(e0_models, {self.fixture["artifact_sha256"]})

    # -- 断言 2：候选仅分类头更新 -----------------------------------------
    def test_candidate_only_head_changed(self):
        self.assertTrue(self.result["candidates"], "夹具应至少触发一次候选训练")
        for candidate in self.result["candidates"]:
            comparison = candidate["comparison"]
            self.assertTrue(comparison["only_head_changed"], comparison)
            for name in ("w1", "b1", "mean", "scale"):
                self.assertTrue(comparison["frozen_tensors_equal"][name], name)
            self.assertTrue(comparison["head_changed"]["w2"]["changed"])
            self.assertTrue(comparison["head_changed"]["b2"]["changed"])
            n_fit = candidate["n_fit_samples"]
            steps_per_epoch = int(math.ceil(n_fit / 128))
            self.assertEqual(comparison["epochs_delta"], 5)
            self.assertEqual(comparison["steps_delta"], 5 * steps_per_epoch)
            self.assertEqual(candidate["candidate_summary"]["format"], OFFICIAL_FORMAT)
            self.assertEqual(candidate["candidate_summary"]["classes"], list(CLASS_NAMES))
            # 官方 Model.load 已由引擎在冻结时加载通过
            loaded = self.fixture["engine"].load(Path(candidate["path"]))
            self.assertEqual(loaded["sha256"], candidate["artifact_sha256"])
        check = next(item for item in self.result["checks"]
                     if item["id"] == "candidate_head_only_update")
        self.assertEqual(check["status"], "PASS")

    # -- 断言 3：封存前标签请求被拒绝 -------------------------------------
    def test_label_requests_rejected_before_seal(self):
        negatives = {item["test_id"]: item for item in self.result["negative_tests"]}
        self.assertEqual(negatives["label_before_seal_current_batch"]["actual"],
                         "NO_PREDICTIONS_SEALED")
        self.assertEqual(negatives["label_before_next_batch_arrival"]["actual"],
                         "EVENT_NOT_ARRIVED")
        self.assertEqual(negatives["feature_before_next_batch_arrival"]["actual"],
                         "EVENT_NOT_ARRIVED")
        for test_id in ("label_before_seal_current_batch",
                        "label_before_next_batch_arrival"):
            self.assertFalse(negatives[test_id]["allowed"], test_id)
        for item in self.result["feedback_evidence"]:
            self.assertTrue(item["labels_read_after_verified_seals"], item)
            self.assertLess(item["features_trace_seq"], item["seals_trace_seq"])
            self.assertLess(item["seals_trace_seq"], item["labels_trace_seq"])
            self.assertLess(item["labels_trace_seq"], item["release_trace_seq"])
            self.assertFalse(item["feature_view_had_labels"])
        check = next(item for item in self.result["checks"]
                     if item["id"] == "negative_and_bypass_probes_rejected")
        self.assertEqual(check["status"], "PASS")

    # -- 断言 4：当前批标签不进入该批预测 ---------------------------------
    def test_current_batch_labels_not_used_for_prediction(self):
        # FeatureView 契约无标签字段
        from zhixun_engine.core.contracts import FeatureView

        fields = FeatureView.__dataclass_fields__
        self.assertNotIn("label", fields)
        self.assertNotIn("labels", fields)
        for row in self.result["per_batch"]:
            self.assertLess(row["features_trace_seq"], row["seals_trace_seq"])
            self.assertLess(row["seals_trace_seq"], row["labels_trace_seq"])
            self.assertTrue(row["label_sha256"])
        # 候选训练只使用“已评分”的事件：fit 事件序号 <= 候选训练后事件序号，且门控批不在其中；
        # 事件 k 的样本在 round=k 评分完成后才可能进入后续候选（先测后训），
        # 但事件 k 自身的预测封存必须早于事件 k 的标签解析。
        rows = {row["event_id"]: row for row in self.result["per_batch"]}
        for candidate in self.result["candidates"]:
            after_order = next(event["order"] for event in self.fixture["source"].events
                               if event["event_id"] == candidate["after_event"])
            for event_id in candidate["fit_event_ids"]:
                if event_id == "init_fit":
                    continue
                order = next(event["order"] for event in self.fixture["source"].events
                             if event["event_id"] == event_id)
                self.assertLessEqual(order, after_order)
            # 候选在 after_event 评分（标签释放）之后才冻结
            self.assertGreater(candidate["candidate_frozen_trace_seq"],
                               rows[candidate["after_event"]]["release_trace_seq"])
            self.assertNotIn(candidate["gate_event_id"], candidate["fit_event_ids"])
        # 合成数据源层面：特征读取全部先于对应的标签读取
        feature_units = [item["unit_id"] for item in self.fixture["source"].feature_reads]
        label_units = [item["unit_id"] for item in self.fixture["source"].label_reads]
        self.assertEqual(len(feature_units), len(EVENTS))
        self.assertGreaterEqual(len(label_units), len(EVENTS))
        check = next(item for item in self.result["checks"]
                     if item["id"] == "current_batch_labels_not_used_for_prediction")
        self.assertEqual(check["status"], "PASS")

    # -- 断言 5：门控批不在候选拟合中 -------------------------------------
    def test_gate_batch_not_in_candidate_fit(self):
        rows = {row["event_id"]: row for row in self.result["per_batch"]}
        for candidate in self.result["candidates"]:
            self.assertNotIn(candidate["gate_event_id"], candidate["fit_event_ids"])
            gate_trace = rows[candidate["gate_event_id"]]["features_trace_seq"]
            self.assertLess(candidate["candidate_frozen_trace_seq"], gate_trace,
                            candidate["candidate_id"])
        check = next(item for item in self.result["checks"]
                     if item["id"] == "candidate_gate_batch_not_in_fit")
        self.assertEqual(check["status"], "PASS")
        for gate in self.result["gate_evaluations"]:
            self.assertIn(gate["decision"], ("PASS", "REJECT"))
            self.assertIn("conditions", gate["rule_result"])

    # -- 断言 6：晋升只影响之后到达的批次 ---------------------------------
    def test_promotion_effective_from_next_arrival(self):
        promoted = [item for item in self.result["promotions"] if item.get("promoted")]
        self.assertTrue(promoted, "夹具应至少发生一次晋升（强候选 vs 未训练初始头）")
        rows = {row["event_id"]: row for row in self.result["per_batch"]}
        for promotion in promoted:
            gate_event_id = promotion["gate_batch_event_id"]
            effective_event_id = promotion["effective_event_id"]
            self.assertEqual(rows[gate_event_id]["sealed_model_sha256"]["E2"],
                             promotion["previous_champion_sha256"])
            self.assertEqual(rows[effective_event_id]["sealed_model_sha256"]["E2"],
                             promotion["new_champion_sha256"])
            self.assertGreater(
                next(item["order"] for item in self.fixture["source"].events
                     if item["event_id"] == effective_event_id),
                next(item["order"] for item in self.fixture["source"].events
                     if item["event_id"] == gate_event_id))
        check = next(item for item in self.result["checks"]
                     if item["id"] == "promotion_effective_from_next_arrival_only")
        self.assertEqual(check["status"], "PASS")
        # 晋升后后续批次确实使用了候选制品（被晋升候选的 sha 出现在后续 E2 封存中）
        used = {row["sealed_model_sha256"]["E2"] for row in self.result["per_batch"]}
        for promotion in promoted:
            self.assertIn(promotion["new_champion_sha256"], used)

    # -- 预算/触发/门控记录 ----------------------------------------------
    def test_budget_and_decision_records(self):
        self.assertLessEqual(len(self.result["candidates"]), 3)
        self.assertLessEqual(sum(1 for item in self.result["promotions"]
                                 if item.get("promoted")), 2)
        self.assertEqual(len(self.result["trigger_records"]), len(EVENTS))
        for record in self.result["trigger_records"]:
            self.assertIn(record["code"], (
                "TRIGGERED", "NO_TRIGGER", "BUDGET_EXHAUSTED",
                "CANDIDATE_PENDING", "NO_FUTURE_SCORING_EVENT"))
            self.assertIn("clauses", record)
        check = next(item for item in self.result["checks"]
                     if item["id"] == "budget_respected")
        self.assertEqual(check["status"], "PASS")

    # -- 交付物 ----------------------------------------------------------
    def test_evidence_files_written(self):
        exp_dir = Path(self.result["paths"]["experiment_dir"])
        for name in ("result.json", "per_batch.json", "per_batch_table.md",
                     "checks.json", "code_identity.json", "environment.json",
                     "preregistration.json", "swanlab_mapping.json"):
            self.assertTrue((exp_dir / name).is_file(), name)
        for directory in ("seals", "candidates", "ledgers/export", "evidence", "config"):
            self.assertTrue((exp_dir / directory).is_dir(), directory)
        for candidate in self.result["candidates"]:
            candidate_dir = exp_dir / "candidates" / candidate["candidate_id"]
            self.assertTrue((candidate_dir / "checkpoint.npz").is_file())
            self.assertEqual(_sha256_file(candidate_dir / "checkpoint.npz"),
                             candidate["artifact_sha256"])
            self.assertTrue((candidate_dir / "training.json").is_file())
        table = (exp_dir / "per_batch_table.md").read_text(encoding="utf-8")
        self.assertIn("gas-fixed6-r2", table)
        self.assertIn("A_SIMULATED", table)

    # -- 预注册完整性 ----------------------------------------------------
    def test_wrong_expected_plan_sha_rejected(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            with self.assertRaises(ValueError):
                run_mlp_e0e2(
                    plan_path=self.fixture["plan_path"], data_root=None,
                    out_root=Path(tmp), experiment_id="should-fail",
                    operator="unittest", swanlab_mode="none", mode="synthetic",
                    engine=self.fixture["engine"], source=self.fixture["source"],
                    expected_plan_sha256="0" * 64, repo_root=REPO)

    # -- 回退路径（用合成计划把回退阈值调成必触发；仅合成夹具，不代表真实阈值） --
    def test_rollback_restores_previous_stable_champion(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            fixture = _build_fixture(Path(tmp) / "fixture")
            plan = json.loads(Path(fixture["plan_path"]).read_text(encoding="utf-8"))
            plan["rollback_rule"]["drop_threshold"] = -10.0  # 必触发：E2 < E0+10
            plan["rollback_rule"]["max_rollbacks"] = 1
            plan_path = Path(tmp) / "rollback-plan.json"
            plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
            result = run_mlp_e0e2(
                plan_path=plan_path, data_root=None, out_root=Path(tmp) / "runs",
                experiment_id="synthetic-rollback", operator="unittest",
                swanlab_mode="none", mode="synthetic", engine=fixture["engine"],
                source=SyntheticEventSource(), repo_root=REPO)
        self.assertEqual(result["status"], "COMPLETED",
                         [item["id"] for item in result["checks"]
                          if item["status"] != "PASS"])
        triggered = [item for item in result["rollbacks"] if item.get("triggered")]
        self.assertEqual(len(triggered), 1, result["rollbacks"])
        rollback = triggered[0]
        self.assertEqual(rollback["restored_sha256"], fixture["artifact_sha256"])
        self.assertEqual(rollback["rolled_from_sha256"],
                         next(item["new_champion_sha256"] for item in result["promotions"]
                              if item.get("promoted")))
        rows = {row["event_id"]: row for row in result["per_batch"]}
        self.assertEqual(rows[rollback["effective_from_event_id"]]
                         ["sealed_model_sha256"]["E2"], rollback["restored_sha256"])
        blocked = [item for item in result["promotions"]
                   if item.get("code") == "PROMOTION_BLOCKED_BY_ROLLBACK"]
        self.assertTrue(blocked, "回退与晋升同事件冲突时应阻止晋升")
        check = next(item for item in result["checks"]
                     if item["id"] == "rollback_rule_evidence")
        self.assertEqual(check["status"], "PASS")

    # -- 可复现 ----------------------------------------------------------
    def test_trace_reproducible(self):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            second = run_mlp_e0e2(
                plan_path=self.fixture["plan_path"], data_root=None,
                out_root=Path(tmp), experiment_id="synthetic-fixture-repeat",
                operator="unittest", swanlab_mode="none", mode="synthetic",
                engine=self.fixture["engine"], source=SyntheticEventSource(),
                repo_root=REPO)
        self.assertEqual(second["status"], "COMPLETED")
        self.assertEqual(second["trace"]["trace_sha256"],
                         self.result["trace"]["trace_sha256"])
        self.assertEqual([item["artifact_sha256"] for item in second["candidates"]],
                         [item["artifact_sha256"] for item in self.result["candidates"]])


if __name__ == "__main__":
    unittest.main()
