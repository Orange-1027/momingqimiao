# -*- coding: utf-8 -*-
"""Harness 安全修复的单元/集成测试（v2）。

覆盖：
- 封存核验：伪造编号、跨事件、跨运行、缺臂、重复、封存文件篡改、未封存释放；
- 训练计划：fit_eligible_from_round、未来事件/未释放标签、round过早；
- 门控：授权≠结果；PASS/REJECT；晋升必须绑定PASS结果、候选/现役哈希、目标未来事件与证据年龄；
- 完整合法晋升路径（合成数据）；
- 锁定终测元信息访问拒绝；
- 闭环两次运行 trace 摘要一致（需要真实数据/E0目录，缺失时跳过）。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.core.contracts import FeatureView, TrainingPlan  # noqa: E402
from zhixun_engine.harness import ledger as ledger_mod  # noqa: E402
from zhixun_engine.harness.authority import (  # noqa: E402
    AccessAudit,
    AccessDenied,
    ArrivalEntry,
    ArrivalTracker,
    CrossArmGuard,
    FeatureVault,
    GateAuthority,
    GateEvaluationAuthority,
    LabelVault,
    LockedUnitRegistry,
    PromotionAuthority,
    SealRegistry,
    TrainingPlanAuthority,
    canonical_json,
    sha256_text,
    sample_set_hash_of,
)
from zhixun_engine.harness.closed_loop import GATE_DECISION_RULE, run_closed_loop  # noqa: E402
from zhixun_engine.harness.forward_shadow import run_forward_shadow  # noqa: E402
from zhixun_engine.harness.runtime import FileAccessRecorder  # noqa: E402

LABELS = (1, 2, 3, 4, 5, 6)
RUN_ID = "run-test"


def _metrics(macro: float, recalls=None, n: int = 200):
    recalls = recalls or {label: 0.8 for label in LABELS}
    payload = {"eval/current/macro_f1": macro, "eval/current/accuracy": 0.8,
               "n_samples": n, "per_class": {}}
    for label in LABELS:
        payload["per_class"]["class/{}".format(label)] = {
            "support": max(25, n // 6), "recall": recalls.get(label, 0.8)}
    return payload


class SyntheticHarness:
    def __init__(self, tmp: Path, entries, seal_files=None,
                 required_arms=("arm-E0", "arm-E1")):
        self.tmp = tmp
        self.ledger = ledger_mod.Ledger(tmp / "ledger.sqlite", tmp / "events.jsonl")
        self.ledger.add_run(RUN_ID, "exp-test", "gas", {})
        self.audit = AccessAudit(RUN_ID, self.ledger, self.ledger.trace)
        self.tracker = ArrivalTracker(entries, self.audit)
        self.seal_registry = SealRegistry(RUN_ID, self.audit)
        self.locked = LockedUnitRegistry([])
        self.features = FeatureVault(self.tracker, self.audit, self.locked)
        self.labels = LabelVault(self.tracker, self.audit, self.ledger, RUN_ID,
                                 self.seal_registry, self.locked, required_arms)
        self._register_units()

    def _register_units(self):
        for entry in self.tracker.entries:
            if entry.role == "locked_final":
                continue
            unit = entry.unit_id
            sample_ids = ["{}#{}".format(unit, i) for i in range(60)]
            features = [tuple([float(i * 0.01)] * 128) for i in range(60)]
            labels = [LABELS[i % 6] for i in range(60)]
            self.features.register_unit(unit, sample_ids, features,
                                        meta={"source": "synthetic"})
            self.labels.register_unit(unit, sample_ids, labels)

    def make_seal(self, event_id: str, unit_id: str, arm_id: str,
                  run_id: str = RUN_ID, model_sha: str = "m" * 64,
                  tamper: bool = False, seal_id: str = None) -> dict:
        view = self.features.view(unit_id)
        prediction = {"predictions": [1] * len(view.sample_ids),
                      "n_samples": len(view.sample_ids)}
        seal_id = seal_id or "seal-{}-{}".format(arm_id, event_id)
        payload = {"seal_id": seal_id,
                   "event_id": event_id, "arm_id": arm_id,
                   "unit_id": unit_id, "predicted_labels": prediction["predictions"],
                   "model_sha256": model_sha, "feature_hash": view.feature_hash,
                   "sample_set_hash": sample_set_hash_of(view.sample_ids,
                                                         view.feature_hash)}
        path = self.tmp / "seals" / "{}.json".format(seal_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        if tamper:
            path.write_text(json.dumps({**payload, "predicted_labels": [2] * 60}),
                            encoding="utf-8")
        record = self.seal_registry.register(
            seal_id=payload["seal_id"], event_id=event_id, arm_id=arm_id,
            model_sha256=model_sha, feature_hash=view.feature_hash,
            sample_set_hash=payload["sample_set_hash"],
            n_samples=len(view.sample_ids), path=path, run_id=run_id)
        return {"seal_id": record["seal_id"], "arm_id": arm_id,
                "model_sha256": model_sha, "feature_hash": view.feature_hash,
                "sample_set_hash": payload["sample_set_hash"], "path": str(path)}

    def close(self):
        self.ledger.close()


def _entries(with_gate_target=True):
    entries = [
        ArrivalEntry(1, "gas-dev-01", "gas.batch4", "dev_stream", True),
        ArrivalEntry(2, "gas-dev-02", "gas.batch5", "dev_stream", True),
        ArrivalEntry(3, "gas-gate-01", "gas.batch7", "candidate_gate", True),
    ]
    if with_gate_target:
        entries.append(ArrivalEntry(4, "gas-dev-03", "gas.batch8", "dev_stream", True))
        entries.append(ArrivalEntry(6, "gas-final-01", "gas.batch9", "locked_final", False))
    return entries


class SealVerificationTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.h = SyntheticHarness(Path(self.tmpdir.name), _entries())
        self.h.tracker.arrive_next()  # dev1

    def tearDown(self):
        self.h.close()
        self.tmpdir.cleanup()

    def test_release_requires_verified_seals(self):
        view = self.h.features.view("gas.batch4")
        e0 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E0")
        e1 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E1")
        batch = self.h.labels.release(view, [e0, e1])
        self.assertEqual(len(batch.labels), 60)
        with self.assertRaises(AccessDenied) as ctx:
            self.h.labels.release(view, [e0, e1])
        self.assertEqual(ctx.exception.code, "ALREADY_RELEASED")

    def test_forged_seal_rejected(self):
        view = self.h.features.view("gas.batch4")
        e0 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E0")
        e1 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E1")
        forged = dict(e0)
        forged["seal_id"] = "forged-id"
        with self.assertRaises(AccessDenied) as ctx:
            self.h.labels.release(view, [forged, e1])
        self.assertEqual(ctx.exception.code, "SEAL_NOT_FOUND")

    def test_cross_event_seal_rejected(self):
        self.h.tracker.arrive_next()  # dev2 已到达
        view = self.h.features.view("gas.batch5")
        old = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E0")
        e1 = self.h.make_seal("gas-dev-02", "gas.batch5", "arm-E1")
        with self.assertRaises(AccessDenied) as ctx:
            self.h.labels.release(view, [old, e1])
        self.assertEqual(ctx.exception.code, "SEAL_EVENT_MISMATCH")

    def test_cross_run_seal_rejected(self):
        from zhixun_engine.harness.authority import sha256_file
        view = self.h.features.view("gas.batch4")
        e1 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E1")
        other_path = self.h.tmp / "seals" / "other-run.json"
        other_path.write_text("{\"run\": \"other\"}", encoding="utf-8")
        record = {
            "seal_id": "seal-other-run", "run_id": "run-other",
            "event_id": "gas-dev-01", "arm_id": "arm-E0",
            "model_sha256": "m" * 64, "feature_hash": view.feature_hash,
            "sample_set_hash": sample_set_hash_of(view.sample_ids, view.feature_hash),
            "n_samples": 60, "path": str(other_path),
            "file_sha256": sha256_file(other_path), "kind": "prediction",
            "registered_at": "2026-01-01T00:00:00Z", "verified": True,
        }
        self.h.seal_registry.records["seal-other-run"] = record
        e0_other = {"seal_id": record["seal_id"], "arm_id": "arm-E0",
                    "model_sha256": record["model_sha256"],
                    "feature_hash": record["feature_hash"],
                    "sample_set_hash": record["sample_set_hash"]}
        with self.assertRaises(AccessDenied) as ctx:
            self.h.labels.release(view, [e0_other, e1])
        self.assertEqual(ctx.exception.code, "SEAL_RUN_MISMATCH")

    def test_missing_arm_and_duplicate_and_tamper(self):
        view = self.h.features.view("gas.batch4")
        e0 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E0")
        e1 = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E1")
        with self.assertRaises(AccessDenied) as ctx:
            self.h.labels.release(view, [e0])
        self.assertEqual(ctx.exception.code, "MISSING_REQUIRED_SEAL")
        with self.assertRaises(AccessDenied) as ctx2:
            self.h.labels.release(view, [e0, dict(e0)])
        self.assertEqual(ctx2.exception.code, "DUPLICATE_PREDICTOR")
        tampered = self.h.make_seal("gas-dev-01", "gas.batch4", "arm-E0", tamper=True, seal_id="seal-tamper")
        # 篡改后再写回原登记文件，触发文件哈希不符
        path = Path(tampered["path"])
        path.write_text(Path(path).read_text(encoding="utf-8") + "\n", encoding="utf-8")
        with self.assertRaises(AccessDenied) as ctx3:
            self.h.labels.release(view, [tampered, e1])
        self.assertEqual(ctx3.exception.code, "SEAL_FILE_TAMPERED")

    def test_locked_unit_metadata_only(self):
        locked = LockedUnitRegistry([{
            "unit_id": "gas.batch9", "role": "locked_final", "arrival_order": 6,
            "relative_path": "gas+sensor+array+drift+dataset/Dataset/batch9.dat",
            "sha256": "s" * 64, "rows": 10}])
        self.h.features.locked_registry = locked
        self.h.labels.locked_registry = locked
        with self.assertRaises(AccessDenied) as ctx:
            self.h.features.view("gas.batch9")
        self.assertEqual(ctx.exception.code, "LOCKED_UNIT_METADATA_ONLY")
        fake = FeatureView(event_id="gas-final-01", unit_id="gas.batch9",
                           arrival_order=6, role="locked_final",
                           sample_ids=("x",), features=((0.0,) * 128,),
                           feature_hash=sha256_text("x"))
        with self.assertRaises(AccessDenied) as ctx2:
            self.h.labels.release(fake, [])
        self.assertEqual(ctx2.exception.code, "LOCKED_UNIT_METADATA_ONLY")


class TrainingPlanTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.h = SyntheticHarness(Path(self.tmpdir.name), _entries())
        self.h.tracker.arrive_next()
        self.h.tracker.arrive_next()
        self.entries = _entries()
        self.authority = TrainingPlanAuthority(
            self.entries,
            {"gas-dev-01": 1, "gas-dev-02": 2, "gas-dev-03": 3},
            self.h.audit, self.h.locked)
        class _Batch:
            label_sha256 = "sha"
        self.h.labels._released = {"gas-dev-01": _Batch(), "gas-dev-02": _Batch()}

    def tearDown(self):
        self.h.close()
        self.tmpdir.cleanup()

    def _plan(self, fit_ids):
        return TrainingPlan(trial_id="t", arm_id="arm-E1", cutoff_order=2,
                            fit_event_ids=tuple(fit_ids), replay_event_ids=(),
                            validation_event_ids=(), preset_id="fixed-period-1",
                            manifest_hash="0" * 64)

    def test_eligible_plan_passes(self):
        self.authority.validate_plan(self._plan(["init_fit", "gas-dev-01", "gas-dev-02"]),
                                     self.h.labels._released, round_index=2)

    def test_future_or_not_released_event_rejected(self):
        with self.assertRaises(AccessDenied) as ctx:
            self.authority.validate_plan(self._plan(["init_fit", "gas-dev-03"]),
                                         self.h.labels._released, round_index=3)
        self.assertEqual(ctx.exception.code, "PLAN_NOT_ELIGIBLE")

    def test_round_too_early_rejected(self):
        with self.assertRaises(AccessDenied) as ctx:
            self.authority.validate_plan(self._plan(["init_fit", "gas-dev-02"]),
                                         self.h.labels._released, round_index=1)
        self.assertEqual(ctx.exception.code, "PLAN_NOT_ELIGIBLE")
        self.assertIn("fit_eligible_from_round", ctx.exception.reason)

    def test_build_plan_uses_eligible_events(self):
        plan = self.authority.build_plan(arm_id="arm-E1", round_index=2,
                                         preset_id="fixed-period-1",
                                         released_events=self.h.labels._released)
        self.assertEqual(list(plan.fit_event_ids), ["init_fit", "gas-dev-01", "gas-dev-02"])


class GatePromotionTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.tmp = Path(self.tmpdir.name)
        self.h = SyntheticHarness(self.tmp, _entries())
        for _ in range(3):
            self.h.tracker.arrive_next()
        self.candidate_path = self.tmp / "candidate.joblib"
        self.candidate_path.write_bytes(b"candidate-bytes")
        self.candidate_sha = hashlib.sha256(b"candidate-bytes").hexdigest()
        self.parent_sha = "p" * 64
        self.candidate_registry = {
            "cand-1": {"candidate_id": "cand-1", "arm_id": "arm-E1",
                       "status": "FROZEN", "artifact_sha256": self.candidate_sha,
                       "path": str(self.candidate_path)}}
        self.blocks = [{"block_id": "gas-gate-block-01", "unit_ids": ["gas.batch7"],
                        "arrival_order": 3}]
        self.gate = GateAuthority(self.h.tracker, self.h.audit, self.blocks,
                                  self.candidate_registry)
        self.rule = dict(GATE_DECISION_RULE)
        self.rule["rule_id"] = "test-rule"
        self.evaluator = GateEvaluationAuthority(
            self.h.tracker, self.h.audit, self.h.ledger, self.rule,
            self.candidate_registry, allowed_context_roles=("candidate_gate",),
            gate_authority=self.gate)
        self.promotion = PromotionAuthority(
            self.h.tracker, self.h.audit, self.h.ledger, self.evaluator,
            self.candidate_registry, locked_registry=self.h.locked,
            max_promotions=3, max_evidence_age_events=1,
            allowed_target_roles=("dev_stream",))

    def tearDown(self):
        self.h.close()
        self.tmpdir.cleanup()

    def _PASS_metrics(self):
        return _metrics(0.80), _metrics(0.85)

    def _REJECT_metrics(self):
        return _metrics(0.85), _metrics(0.80)

    def _evaluate(self, parent, candidate, evaluation_id="eval-1", grant=None):
        if grant is None:
            grant = self.gate.request_gate("gas-gate-block-01", "arm-E1", "cand-1")
        return self.evaluator.evaluate(
            grant=grant, candidate_id="cand-1", context_event_id="gas-gate-01",
            context_role="candidate_gate", parent_metrics=parent,
            candidate_metrics=candidate, parent_sha256=self.parent_sha,
            candidate_sha256=self.candidate_sha, evaluation_id=evaluation_id)

    def test_legal_full_promotion_path(self):
        parent, cand = self._PASS_metrics()
        evaluation = self._evaluate(parent, cand)
        self.assertEqual(evaluation["decision"], "PASS")
        decision = self.promotion.request_promotion(
            candidate_id="cand-1", arm_id="arm-E1",
            evaluation_id=evaluation["evaluation_id"], target_event_id="gas-dev-03",
            champion_sha256=self.parent_sha, candidate_sha256=self.candidate_sha,
            promotions_used=0)
        self.assertTrue(decision["allowed"], decision)
        self.assertEqual(decision["target_event_id"], "gas-dev-03")
        self.assertIn("cand-1", self.promotion.promoted)

    def test_grant_alone_is_not_enough(self):
        decision = self.promotion.request_promotion(
            candidate_id="cand-1", arm_id="arm-E1", evaluation_id="eval-forged",
            target_event_id="gas-dev-03", champion_sha256=self.parent_sha,
            candidate_sha256=self.candidate_sha, promotions_used=0)
        self.assertFalse(decision["allowed"])
        self.assertEqual(decision["code"], "GATE_EVALUATION_MISSING")

    def test_failed_gate_result_cannot_promote(self):
        parent, cand = self._REJECT_metrics()
        evaluation = self._evaluate(parent, cand)
        self.assertEqual(evaluation["decision"], "REJECT")
        decision = self.promotion.request_promotion(
            candidate_id="cand-1", arm_id="arm-E1",
            evaluation_id=evaluation["evaluation_id"], target_event_id="gas-dev-03",
            champion_sha256=self.parent_sha, candidate_sha256=self.candidate_sha,
            promotions_used=0)
        self.assertEqual(decision["code"], "GATE_EVALUATION_NOT_PASSED")

    def test_artifact_and_champion_changes_rejected(self):
        parent, cand = self._PASS_metrics()
        evaluation = self._evaluate(parent, cand)
        wrong_candidate = self.promotion.request_promotion(
            candidate_id="cand-1", arm_id="arm-E1",
            evaluation_id=evaluation["evaluation_id"], target_event_id="gas-dev-03",
            champion_sha256=self.parent_sha, candidate_sha256="0" * 64,
            promotions_used=0)
        self.assertEqual(wrong_candidate["code"], "CANDIDATE_ARTIFACT_CHANGED")
        wrong_champion = self.promotion.request_promotion(
            candidate_id="cand-1", arm_id="arm-E1",
            evaluation_id=evaluation["evaluation_id"], target_event_id="gas-dev-03",
            champion_sha256="1" * 64, candidate_sha256=self.candidate_sha,
            promotions_used=0)
        self.assertEqual(wrong_champion["code"], "CHAMPION_ARTIFACT_CHANGED")

    def test_stale_evidence_rejected(self):
        # 独立构造：门控在order3，目标事件在order5，年龄2>上限1
        tmpdir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        try:
            entries = [
                ArrivalEntry(1, "gas-dev-01", "gas.batch4", "dev_stream", True),
                ArrivalEntry(2, "gas-dev-02", "gas.batch5", "dev_stream", True),
                ArrivalEntry(3, "gas-gate-01", "gas.batch7", "candidate_gate", True),
                ArrivalEntry(4, "gas-dev-03", "gas.batch8", "dev_stream", True),
                ArrivalEntry(5, "gas-dev-04", "gas.batchX", "dev_stream", True),
            ]
            h = SyntheticHarness(Path(tmpdir.name), entries)
            for _ in range(3):
                h.tracker.arrive_next()
            candidate_path = Path(tmpdir.name) / "cand.joblib"
            candidate_path.write_bytes(b"candidate")
            candidate_sha = hashlib.sha256(b"candidate").hexdigest()
            registry = {"cand-1": {"candidate_id": "cand-1", "arm_id": "arm-E1",
                                   "status": "FROZEN", "artifact_sha256": candidate_sha,
                                   "path": str(candidate_path)}}
            blocks = [{"block_id": "gas-gate-block-01", "unit_ids": ["gas.batch7"],
                       "arrival_order": 3}]
            gate = GateAuthority(h.tracker, h.audit, blocks, registry)
            rule = dict(GATE_DECISION_RULE); rule["rule_id"] = "test-rule"
            evaluator = GateEvaluationAuthority(
                h.tracker, h.audit, h.ledger, rule, registry,
                allowed_context_roles=("candidate_gate",), gate_authority=gate)
            promotion = PromotionAuthority(
                h.tracker, h.audit, h.ledger, evaluator, registry,
                locked_registry=h.locked, max_promotions=3,
                max_evidence_age_events=1, allowed_target_roles=("dev_stream",))
            parent, cand = _metrics(0.80), _metrics(0.85)
            grant = gate.request_gate("gas-gate-block-01", "arm-E1", "cand-1")
            evaluation = evaluator.evaluate(
                grant=grant, candidate_id="cand-1", context_event_id="gas-gate-01",
                context_role="candidate_gate", parent_metrics=parent,
                candidate_metrics=cand, parent_sha256="p" * 64,
                candidate_sha256=candidate_sha, evaluation_id="eval-stale")
            self.assertEqual(evaluation["decision"], "PASS")
            decision = promotion.request_promotion(
                candidate_id="cand-1", arm_id="arm-E1",
                evaluation_id=evaluation["evaluation_id"], target_event_id="gas-dev-04",
                champion_sha256="p" * 64, candidate_sha256=candidate_sha,
                promotions_used=0)
            self.assertEqual(decision["code"], "EVIDENCE_STALE")
            h.close()
        finally:
            tmpdir.cleanup()

    def test_locked_target_rejected(self):
        parent, cand = self._PASS_metrics()
        evaluation = self._evaluate(parent, cand)
        decision = self.promotion.request_promotion(
            candidate_id="cand-1", arm_id="arm-E1",
            evaluation_id=evaluation["evaluation_id"], target_event_id="gas-final-01",
            champion_sha256=self.parent_sha, candidate_sha256=self.candidate_sha,
            promotions_used=0)
        self.assertEqual(decision["code"], "TARGET_ROLE_NOT_ALLOWED")

    def test_cross_arm_guard(self):
        guard = CrossArmGuard(self.h.audit)
        guard.register_artifact("artifact-arm-E0-champion", "arm-E0", "a" * 64, "champion")
        with self.assertRaises(AccessDenied) as ctx:
            guard.load_artifact("arm-E1", "artifact-arm-E0-champion")
        self.assertEqual(ctx.exception.code, "CROSS_ARM_ARTIFACT")
        with self.assertRaises(AccessDenied) as ctx2:
            guard.transfer_state("arm-E0", "arm-E1")
        self.assertEqual(ctx2.exception.code, "CROSS_ARM_STATE_SHARE")


class FileAccessRecorderTest(unittest.TestCase):
    def test_records_open(self):
        tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        path = Path(tmp.name) / "a.txt"
        path.write_text("x", encoding="utf-8")
        with FileAccessRecorder() as recorder:
            path.read_text(encoding="utf-8")
        self.assertGreaterEqual(recorder.opened(path), 1)
        tmp.cleanup()


def _e0_dir():
    from zhixun_engine.adapters.experiment.swanlab import historical_experiment_path

    return historical_experiment_path("gas-e0-20261110T195134Z-seed42")


@unittest.skipUnless(
    os.environ.get("ZHIXUN_DATA_ROOT") and os.environ.get("ZHIXUN_HISTORY_ROOT"),
    "需要数据根与历史归档根的集成用例",
)
class ClosedLoopReproducibilityTest(unittest.TestCase):
    def test_fixed_harness_twice_same_trace(self):
        if not (_e0_dir() / "result.json").is_file():
            self.skipTest("缺少默认E0实验目录")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            digests = []
            for index in range(2):
                result = run_closed_loop(
                    e0_experiment_dir=_e0_dir(), configs_dir=REPO / "configs",
                    data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
                    out_root=Path(tmp), experiment_id="p1-repro-{}".format(index),
                    seed=42, operator="unittest", report_dir=None, swanlab_mode="none")
                self.assertEqual(result["status"], "COMPLETED", result["checks"])
                digests.append(result["trace"]["trace_sha256"])
            self.assertEqual(digests[0], digests[1])

    def test_p2_twice_same_trace(self):
        if not (_e0_dir() / "result.json").is_file():
            self.skipTest("缺少默认E0实验目录")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            digests = []
            promotions = []
            for index in range(2):
                result = run_forward_shadow(
                    plan_path=REPO / "configs" / "data_splits" / "gas_p2.json",
                    e0_experiment_dir=_e0_dir(), data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
                    out_root=Path(tmp), experiment_id="p2-repro-{}".format(index),
                    seed=42, operator="unittest", report_dir=None, swanlab_mode="none")
                self.assertEqual(result["status"], "COMPLETED", result["checks"])
                digests.append(result["trace"]["trace_sha256"])
                promotions.append([p["candidate_id"] for p in result["promotions"]
                                   if p.get("promoted")])
                # 修复后的归属：第一轮只覆盖batch6/7，第二轮只覆盖batch8
                attribution = result["post_promotion_scoring"]
                actual = {event["event_id"]: event["e1_actual_macro_f1"]
                          for item in attribution for event in item["actual_scoring"]}
                self.assertAlmostEqual(actual["gas-p2-dev-03"], 0.6154514166685959, places=12)
                self.assertAlmostEqual(actual["gas-p2-dev-04"], 0.512804192746635, places=12)
                self.assertAlmostEqual(actual["gas-p2-dev-05"], 0.731231337224132, places=12)
                first = next(item for item in attribution
                             if item["candidate_id"].endswith("round1"))
                self.assertEqual([e["event_id"] for e in first["actual_scoring"]],
                                 ["gas-p2-dev-03", "gas-p2-dev-04"])
                for item in attribution:
                    for event in item["actual_scoring"]:
                        self.assertEqual(event["sealed_model_sha256"],
                                         item["new_champion_sha256"])
            self.assertEqual(digests[0], digests[1])
            self.assertEqual(promotions[0], promotions[1])
            self.assertGreaterEqual(len(promotions[0]), 1)


if __name__ == "__main__":
    unittest.main()
