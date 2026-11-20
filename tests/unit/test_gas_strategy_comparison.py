# -*- coding: utf-8 -*-
"""T6 气体 MLP 更新策略离线配对对照：合成夹具（SYNTHETIC_ONLY，不依赖原始数据）。

覆盖：
- a–e 五个变体在 3 个时点（D1/D2/D3 评分后）用同起点/同样本/同更新步数训练；
- b) head-only 与 T1 训练代码逐字节一致（再用同选择器直接调用一次比较 sha）；
- c) 全层续训改 w1/b1（mean/scale 不变），b/d/e 仅改 w2/b2（w1/b1/mean/scale 逐元素相等）；
- d) 加权头记录 w_c=(N/(6*n_c))**0.5 类权重并完成训练；e) lr=0.001 记录覆盖；
- 在门控批 D2/D3/D4 离线复算 T1 预注册门控（7 个条件 + PASS/REJECT）；
- 归因（a→c / c→b / b→d / b→e）、判断、checks、comparison.json/table/checks.json 交付物；
- e0 baseline 复现合成数据上的六批指标；
- 不读数据根、不调官方 worker、不调 Qwen、无 batch9/10。
"""

from __future__ import annotations

import copy
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.tasks.gas import mlp_head  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy as strategy  # noqa: E402

BASELINE_DIR = REPO / "outputs" / "d0-1" / "baseline" / "A"
T1_PLAN = REPO / "configs" / "data_splits" / "gas_e0e2_mlp.json"
FEATURE_COUNT = 128
CLASS_NAMES = list(mlp_head.CLASS_NAMES)
LABELS = list(mlp_head.LABELS)
INIT_COUNTS = {1: 100, 2: 100, 3: 100, 4: 40, 5: 100, 6: 100}
EVENT_PER_CLASS = 20
INIT_MODEL_EPOCHS = 8
EVENTS = tuple(("gas-syn-strat-{:02d}".format(index),
                "gas.syn.strat{}".format(index), index) for index in range(1, 7))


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


class SyntheticOfflineSource:
    mode = "synthetic"

    def __init__(self, seed: int = 20261112) -> None:
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self._init_fit = self._make_init_fit()
        self._events = [self._make_event(event_id, unit_id, order)
                        for event_id, unit_id, order in EVENTS]

    def _make_init_fit(self) -> list:
        items = []
        for label in LABELS:
            for _ in range(INIT_COUNTS[label]):
                # 历史混淆：init_fit 中 class4 与 class1 共用原型维度 0
                dim = 0 if label in (1, 4) else label - 1
                index = len(items)
                items.append({"sample_id": "gas.syn.init#row{:05d}".format(index),
                              "event_id": "init_fit", "unit_id": "gas.syn.init",
                              "label": label, "features": tuple(_make_row(self.rng, dim))})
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

    def load(self) -> dict:
        identity = {
            "mode": "SYNTHETIC_ONLY",
            "init_fit_rows": len(self._init_fit),
            "dev_rows": sum(len(event["samples"]) for event in self._events),
            "events": [{"event_id": event["event_id"], "unit_id": event["unit_id"],
                        "order": event["order"], "n": len(event["samples"])}
                       for event in self._events],
        }
        return {"init_fit": [dict(item) for item in self._init_fit],
                "dev_events": [{"event_id": event["event_id"],
                                "unit_id": event["unit_id"],
                                "order": event["order"],
                                "samples": [dict(sample) for sample in event["samples"]]}
                               for event in self._events],
                "identity": identity}


def _build_fixture(root: Path) -> dict:
    """构造合成计划 / 官方格式初始 checkpoint / in-process 官方引擎。"""
    import numpy as np

    source = SyntheticOfflineSource()
    package = mlp_head.OfficialBaselinePackage(BASELINE_DIR)
    package.require_verified()
    Model = package.model_class()
    loaded = source.load()
    init_fit = loaded["init_fit"]
    x = np.asarray([item["features"] for item in init_fit], dtype=np.float64)
    y = np.asarray([item["label"] - 1 for item in init_fit], dtype=np.int64)
    model = Model("classification", _feature_paths(), CLASS_NAMES, x, y,
                  hidden=32, seed=42)
    model.fit(x, y, INIT_MODEL_EPOCHS)  # 夹具的"历史官方格式模型"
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
    plan = copy.deepcopy(json.loads(T1_PLAN.read_text(encoding="utf-8")))
    plan["status"] = "pre_registered_before_run"
    plan["plan_id"] = "GAS-MLP-E0E2-SYNTHETIC-STRATEGY"
    plan["initial_artifact"] = {"path": str(artifact_path),
                                "sha256": "sha256:" + initial_sha,
                                "format": mlp_head.OFFICIAL_FORMAT}
    plan["event_rounds"]["dev_events"] = [
        {"event_id": event["event_id"], "unit_id": event["unit_id"],
         "order": event["order"], "role": "dev_stream",
         "fit_eligible_from_round": event["order"],
         "prediction_seal": "before_label_release",
         "label_release": "after_verified_seal"}
        for event in loaded["dev_events"]]
    plan["data_source"] = {"source_subdir": "synthetic"}
    plan["roles"] = {"init_fit": {"unit_ids": ["gas.syn.init"], "expected_rows": 640},
                     "dev_stream": {"unit_ids": [event["unit_id"]
                                                 for event in loaded["dev_events"]],
                                    "expected_rows": loaded["identity"]["dev_rows"]},
                     "locked_final": {"unit_ids": []},
                     "old_domain_audit": {"unit_ids": [], "expected_rows": 0},
                     "candidate_gate": {"unit_ids": []}}
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    return {"source": source, "engine": engine, "plan_path": plan_path,
            "plan": plan, "artifact_path": artifact_path,
            "initial_sha": initial_sha, "package": package}


class GasStrategyComparisonSyntheticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not BASELINE_DIR.is_dir():
            raise unittest.SkipTest("缺少工程内官方 baselines/model.py（{}）".format(
                BASELINE_DIR))
        cls._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls._tmp.name)
        cls.fixture = _build_fixture(cls.root / "fixture")
        cls.result = strategy.run_strategy_comparison(
            plan_path=cls.fixture["plan_path"], data_root=None,
            out_root=cls.root / "runs", experiment_id="synthetic-strategy",
            operator="unittest", repo_root=REPO, mode="synthetic",
            source=cls.fixture["source"], engine=cls.fixture["engine"],
            full_layer_worker=False, t1_reference=None)
        cls.exp_dir = Path(cls.result["paths"]["experiment_dir"])

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    # -- 全局 ------------------------------------------------------------
    def test_status_and_checks(self):
        self.assertEqual(self.result["status"], "COMPLETED",
                         [item for item in self.result["checks"]
                          if item["status"] == "FAIL"])
        self.assertEqual(self.result["source_kind"] if "source_kind" in self.result
                         else self.result["evidence_class"], "SYNTHETIC_ONLY")
        self.assertEqual(self.result["evidence_scope"], "DEV_CONTROL")
        failed = [item["id"] for item in self.result["checks"]
                  if item["status"] == "FAIL"]
        self.assertEqual(failed, [])
        not_applicable = [item["id"] for item in self.result["checks"]
                          if item["status"] == "NOT_APPLICABLE"]
        self.assertEqual(len(not_applicable), 6, not_applicable)  # 无 T1 参考的 6 项
        self.assertEqual(self.result["qwen_calls"], 0)
        self.assertEqual(self.result["cloud_writes"], 0)
        self.assertEqual(self.result["locked_final"]["file_open_counts"], {})
        self.assertEqual(len(self.result["timepoints"]), 3)
        for order in (1, 2, 3):
            timepoint = self.result["timepoints"]["D{}".format(order)]
            self.assertEqual(timepoint["after_event_id"], EVENTS[order - 1][0])
            self.assertEqual(timepoint["gate_event_id"], EVENTS[order][0])
            self.assertEqual(timepoint["fit_event_ids"],
                             ["init_fit"] + [event[0] for event in EVENTS[:order]])

    def test_variants_and_checkpoints(self):
        variants = self.result["variants"]
        self.assertEqual(set(variants), set(strategy.VARIANT_IDS))
        for variant_id in strategy.TRAINABLE_VARIANTS:
            for order in strategy.TIME_POINTS:
                record = variants[variant_id]["training"]["D{}".format(order)]
                path = Path(record["checkpoint_path"])
                self.assertTrue(path.is_file(), path)
                self.assertEqual(mlp_head.sha256_file(path),
                                 record["checkpoint_sha256"])
                self.assertEqual(record["parent_sha256"],
                                 self.fixture["initial_sha"])
        # e0 不训练
        self.assertEqual(variants["e0_baseline"]["training"], {})

    def test_head_only_matches_direct_t1_training(self):
        """b) 变体与直接调用 T1 训练代码得到的 checkpoint 逐字节一致。"""
        timepoint = self.result["timepoints"]["D1"]
        record = self.result["variants"]["head_only_prereg"]["training"]["D1"]
        source = self.fixture["source"]
        loaded = source.load()
        pool = [dict(item, event_id="init_fit") for item in loaded["init_fit"]]
        for event in loaded["dev_events"]:
            if event["order"] > 1:
                continue
            for sample in event["samples"]:
                pool.append({"sample_id": sample["sample_id"],
                             "event_id": event["event_id"],
                             "unit_id": sample["unit_id"],
                             "label": sample["label"],
                             "features": sample["features"]})
        selection = mlp_head.select_fit_samples(
            pool, per_class_cap=int(self.fixture["plan"]["sample_rule"]["per_class_cap"]),
            salt=str(self.fixture["plan"]["sample_rule"]["salt"]))
        self.assertEqual(selection["n_selected"], timepoint["n_fit_samples"])
        direct = self.fixture["engine"].train_head_only(
            self.fixture["artifact_path"], selection["selected_features"],
            selection["selected_labels"], self.fixture["plan"]["candidate_policy"],
            scratch_dir=self.root / "direct-b")
        self.assertEqual(direct["candidate_sha256"], record["checkpoint_sha256"])

    def test_update_scope_and_budget(self):
        variants = self.result["variants"]
        for variant_id in strategy.TRAINABLE_VARIANTS:
            for order in strategy.TIME_POINTS:
                record = variants[variant_id]["training"]["D{}".format(order)]
                self.assertTrue(record["mean_equal"])
                self.assertTrue(record["scale_equal"])
                self.assertTrue(record["tensor_change"]["tensors"]["w2"]["changed"])
                self.assertTrue(record["tensor_change"]["tensors"]["b2"]["changed"])
                if variant_id == "full_layer_continuation":
                    self.assertFalse(record["only_head_changed"])
                    self.assertTrue(record["tensor_change"]["tensors"]["w1"]["changed"])
                    self.assertTrue(record["tensor_change"]["tensors"]["b1"]["changed"])
                else:
                    self.assertTrue(record["only_head_changed"])
                    self.assertFalse(record["tensor_change"]["tensors"]["w1"]["changed"])
                # 同步数预算
                n_fit = record["n_fit_samples"]
                config = self.fixture["plan"]["candidate_policy"]
                expected_steps = int(record["steps_before"]) + int(
                    config["epochs"]) * int(math.ceil(n_fit / int(config["batch_size"])))
                self.assertEqual(record["steps_after"], expected_steps)
                self.assertEqual(record["epochs_after"],
                                 int(record["epochs_before"]) + int(config["epochs"]))
        check = next(item for item in self.result["checks"]
                     if item["id"] == "same_update_budget")
        self.assertEqual(check["status"], "PASS")
        check = next(item for item in self.result["checks"]
                     if item["id"] == "update_scope_correct")
        self.assertEqual(check["status"], "PASS")

    def test_class_weighted_and_lr_variants(self):
        weighted = self.result["variants"]["class_weighted_head_only"]["training"]["D1"]
        weights = weighted["training_evidence"]["class_weights"]
        self.assertEqual(weights["formula"], "inverse_sqrt_balanced")
        self.assertEqual(weights["class_counts"],
                         {str(label): EVENT_PER_CLASS + INIT_COUNTS[label]
                          for label in LABELS})
        self.assertAlmostEqual(weights["mean_normalized"], 1.0)
        lr_variant = self.result["variants"]["head_only_lr_0p001"]["training"]["D1"]
        override = lr_variant["training_evidence"]["learning_rate_override"]
        self.assertEqual(override["to"], 0.001)
        self.assertEqual(override["from"], 0.003)

    # -- 门控复算 --------------------------------------------------------
    def test_gate_recalc_all_variants(self):
        rows = self.result["gate_recalc_rows"]
        self.assertEqual(len(rows), len(strategy.TRAINABLE_VARIANTS)
                         * len(strategy.TIME_POINTS))
        condition_ids = {"min_samples", "class4_support", "class1_support",
                         "delta_macro_f1", "delta_recall_class4",
                         "precision_class4", "delta_recall_class1"}
        for row in rows:
            self.assertIn(row["decision"], ("PASS", "REJECT"))
            got_ids = {item["id"] for item in row["conditions"]}
            self.assertEqual(got_ids, condition_ids)
            for item in row["conditions"]:
                self.assertIn("actual", item)
                self.assertIn("satisfied", item)
        # 规则与 T1 计划完全一致
        gate_rule = self.fixture["plan"]["gate_rule"]
        self.assertEqual(gate_rule["support_conditions"]["min_samples"], 100)
        self.assertEqual(gate_rule["delta_conditions"]["delta_recall_class1_min"], -0.10)
        check = next(item for item in self.result["checks"]
                     if item["id"] == "gate_rule_unchanged")
        self.assertEqual(check["status"], "PASS")

    def test_judgement_and_attribution(self):
        judgement = self.result["judgement"]
        self.assertIn("answer", judgement)
        self.assertEqual(set(judgement["per_variant"]),
                         set(strategy.TRAINABLE_VARIANTS))
        attribution = self.result["attribution"]
        for key in ("a_to_c", "c_to_b", "b_to_d", "b_to_e"):
            self.assertIn(key, attribution)
            self.assertIn("mean_macro_f1_fixed6", attribution[key])
        # 归因定义方向：a_to_c = c - a
        metrics = self.result["metrics"]
        c_mean = metrics["full_layer_continuation"]["aggregate_gate_batches"][
            "mean_macro_f1_fixed6"]
        a_mean = metrics["e0_baseline"]["aggregate_gate_batches"][
            "mean_macro_f1_fixed6"]
        self.assertAlmostEqual(attribution["a_to_c"]["mean_macro_f1_fixed6"],
                               c_mean - a_mean, places=12)

    # -- 交付物 ----------------------------------------------------------
    def test_evidence_files(self):
        exp_dir = self.exp_dir
        for name in ("comparison.json", "comparison_table.md", "checks.json",
                     "config.json", "code_identity.json", "environment.json"):
            self.assertTrue((exp_dir / name).is_file(), name)
        self.assertTrue((exp_dir / "variants").is_dir())
        self.assertTrue((exp_dir / "timepoints").is_dir())
        table = (exp_dir / "comparison_table.md").read_text(encoding="utf-8")
        for expected in ("DEV_CONTROL", "离线复算", "head_only_prereg",
                         "full_layer_continuation", "class_weighted_head_only",
                         "结论"):
            self.assertIn(expected, table)
        checks = json.loads((exp_dir / "checks.json").read_text(encoding="utf-8"))
        self.assertEqual(checks["status"], "PASS")
        comparison = json.loads((exp_dir / "comparison.json").read_text(encoding="utf-8"))
        self.assertEqual(comparison["run_id"], self.result["run_id"])
        self.assertEqual(comparison["evidence_scope"], "DEV_CONTROL")


class ClassWeightTest(unittest.TestCase):
    def test_balanced_labels_give_equal_weights(self):
        result = strategy.class_weights_from_labels([1, 2, 3, 4, 5, 6] * 10)
        for label in (1, 2, 3, 4, 5, 6):
            self.assertAlmostEqual(result["normalized_weights"][str(label)], 1.0)

    def test_minority_class_gets_larger_weight(self):
        labels = [1] * 100 + [2] * 50 + [3] * 10
        result = strategy.class_weights_from_labels(labels)
        self.assertEqual(result["class_counts"], {"1": 100, "2": 50, "3": 10,
                                                  "4": 0, "5": 0, "6": 0})
        w = result["normalized_weights"]
        self.assertGreater(w["3"], w["2"])
        self.assertGreater(w["2"], w["1"])
        self.assertIsNone(w["4"])
        present = [w[key] for key in ("1", "2", "3")]
        self.assertAlmostEqual(sum(present) / len(present), 1.0)


if __name__ == "__main__":
    unittest.main()
