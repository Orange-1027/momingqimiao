"""T2 统一 Harness 单元测试（全部合成夹具，不依赖原始数据）。

覆盖：
- 三任务契约一致性（气体 batch、轴承分钟、发动机循环；特征数/指标策略/官方包身份）
- 可重放持久状态（state 原子写 + journal 哈希链 + 恢复加载）
- 重复事件幂等（不重复训练/封存/评分/预算）
- 重复回执幂等（模拟平台延迟 + 重复投递）
- 候选超时降级（EXPIRED，不晋升）
- 标签延迟/缺失（先 PENDING，后补评分；缺失记 ABSENT，不做乐观填补）
- 回滚（恢复权重/预处理/优化器状态三组哈希）
- 中断点杀进程等价恢复（进程内异常模拟，重启后语义摘要与基线一致）
- 10 轮可配置状态机
- 决策证据白名单 & 回归指标口径
"""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.core.task_contract import (  # noqa: E402
    TASK_CONTRACTS,
    compute_regression_metrics,
    BEARING_METRIC_POLICY,
    sanitize_decision_evidence,
)
from zhixun_engine.harness.resumable import (  # noqa: E402
    Interrupted,
    InterruptionController,
    StateStore,
)
from zhixun_engine.harness.unified import (  # noqa: E402
    build_adapter,
    run_unified_harness,
    semantic_payload,
)

MODE_LOCAL = {"mode": "LOCAL_STREAM"}
MODE_MOCK = {"mode": "MOCK_PLATFORM",
             "platform": {"receipt_delay_polls": 1,
                          "duplicate_receipt_delivery": True}}


def controlled_fixture(*, n_events: int = 4,
                       duplicate_deliveries=None,
                       label_schedule=None,
                       label_absent=None,
                       gate_rule=None,
                       trigger_rule=None,
                       candidate_policies=None,
                       effect_marker_orders=None) -> dict:
    fixture = {
        "fixture_id": "unit-controlled",
        "source": "synthetic",
        "adapter_kind": "controlled",
        "n_events": n_events,
        "samples_per_event": {"A": 120},
        "init_fit_samples": {"A": 240},
        "fit_eligible_from_round_base": 1,
        "trigger_rule": trigger_rule or {"kind": "event_orders", "orders": [1]},
        "controlled": {"A": {
            "initial_policy": {"accuracy_base": 0.55},
            "candidate_policies": candidate_policies or [
                {"accuracy_base": 0.30, "accuracy_gate": 0.45}],
            "gate_marker_orders": [2],
            "effect_marker_orders": effect_marker_orders or [3],
        }},
    }
    if duplicate_deliveries:
        fixture["duplicate_deliveries"] = duplicate_deliveries
    if label_schedule:
        fixture["label_schedule"] = label_schedule
    if label_absent:
        fixture["label_absent"] = label_absent
    if gate_rule:
        fixture["gate_rule"] = gate_rule
    return fixture


class UnifiedHarnessTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="zxe-unified-test-")
        self.out_root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # -- 工具 ------------------------------------------------------------
    def _run(self, run_id: str, *, task_key: str = "A", mode: str = "LOCAL_STREAM",
             fixture: dict = None, run_mode: dict = None,
             resume: bool = False, interruption=None) -> dict:
        return run_unified_harness(
            task_key=task_key, mode=mode,
            fixture=fixture if fixture is not None else controlled_fixture(),
            run_mode_config=run_mode if run_mode is not None else {"mode": mode},
            core_config={"seed": 42}, run_id=run_id, out_root=self.out_root,
            baseline_root=None, data_root=None, resume=resume,
            interruption=interruption)

    def _state(self, run_id: str) -> dict:
        store = StateStore(self.out_root / run_id, run_id)
        store.load()
        return store.state

    # -- 1. 三任务契约一致性 --------------------------------------------
    def test_01_task_contracts_consistency(self) -> None:
        manifest = json.loads(
            (REPO_ROOT / "configs" / "m0" / "manifest.v1.json").read_text(
                encoding="utf-8"))
        expect = {
            "A": ("batch", "classification", 128, "batch", "class"),
            "B": ("bearing", "regression", 34, "minutes", "minutes"),
            "C": ("engine", "regression", 24, "cycles", "cycles"),
        }
        for task_key, (unit_kind, task_type, feature_count, unit_label,
                       official_unit) in expect.items():
            contract = TASK_CONTRACTS[task_key]
            self.assertEqual(contract.unit_kind, unit_kind)
            self.assertEqual(contract.task_type, task_type)
            self.assertEqual(contract.feature_count, feature_count)
            self.assertEqual(contract.unit_label, unit_label)
            self.assertEqual(contract.official_package["unit"], official_unit)
            self.assertEqual(len(contract.feature_order), feature_count)
            spec = manifest["tasks"][task_key]
            self.assertEqual(contract.official_package["checkpoint_sha256"],
                             spec["files"]["checkpoint"]["sha256"].replace("sha256:", ""))
            self.assertEqual(list(contract.feature_order), list(spec["feature_paths"]))
            if task_key == "A":
                self.assertEqual(len(contract.label_classes), 6)
                self.assertEqual(contract.metric_policy.metric_policy_id,
                                 "gas-fixed6-r2")
            else:
                self.assertEqual(contract.metric_policy.unit, unit_label)
                self.assertFalse(contract.metric_policy.higher_is_better)
        # 适配器接口仅通过契约暴露单位/特征数（不依赖原始数据）
        adapter = build_adapter("B")
        self.assertEqual(adapter.contract.unit_label, "minutes")
        self.assertEqual(adapter.contract.feature_count, 34)

    # -- 2. 持久状态 + journal 哈希链 ------------------------------------
    def test_02_state_persistence_and_journal_chain(self) -> None:
        result = self._run("persist")
        self.assertEqual(result["status"], "COMPLETED")
        state = self._state("persist")
        self.assertGreater(state["version"], 0)
        store = StateStore(self.out_root / "persist", "persist")
        store.load()
        journal = store.verify_journal()
        self.assertTrue(journal["ok"], journal["problems"])
        cursor = store.verify_cursor_history()
        self.assertTrue(cursor["ok"], cursor["problems"])
        # 重新加载后语义摘要一致（可重放）
        first = semantic_payload(store)
        store2 = StateStore(self.out_root / "persist", "persist")
        store2.load()
        self.assertEqual(semantic_payload(store2), first)
        # 未提交意图不应残留
        self.assertEqual(state["intents"], {})

    # -- 3. 重复事件幂等 -------------------------------------------------
    def test_03_duplicate_event_idempotent(self) -> None:
        baseline = self._run("dup-baseline", fixture=controlled_fixture())
        duplicated = self._run(
            "dup-run", fixture=controlled_fixture(
                duplicate_deliveries={"gas-dev-01": 1}))
        self.assertEqual(duplicated["status"], "COMPLETED")
        base_stages = baseline["state_summary"]["stage_counts"]
        dup_stages = duplicated["state_summary"]["stage_counts"]
        self.assertEqual(base_stages.get("TRAIN"), 1)
        self.assertEqual(dup_stages.get("TRAIN"), 1)
        self.assertEqual(base_stages.get("GATE"), dup_stages.get("GATE"))
        self.assertEqual(base_stages.get("SCORE"), dup_stages.get("SCORE"))
        self.assertEqual(duplicated["state_summary"]["budget"]["used"],
                         baseline["state_summary"]["budget"]["used"])
        self.assertGreaterEqual(
            duplicated["state_summary"]["counters"]["duplicate_inputs"], 1)

    # -- 4. 重复回执幂等 -------------------------------------------------
    def test_04_duplicate_receipt_idempotent(self) -> None:
        first = self._run("dup-receipt", mode="MOCK_PLATFORM", run_mode=MODE_MOCK)
        self.assertEqual(first["status"], "WAITING_RECEIPT")
        self.assertEqual(first["state_summary"]["receipts_verified"], 0)
        resumed = self._run("dup-receipt", mode="MOCK_PLATFORM", run_mode=MODE_MOCK,
                            resume=True)
        self.assertEqual(resumed["status"], "COMPLETED")
        counters = resumed["state_summary"]["counters"]
        self.assertGreaterEqual(counters["duplicate_receipts"], 1)
        self.assertEqual(resumed["state_summary"]["budget"]["used"]["promotions"], 1)
        receipts = resumed["receipts"]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[list(receipts)[0]]["evidence_class"],
                         "MOCK_PLATFORM")
        # 回执核验后才允许生效，且只生效一次
        effect_records = [record for record in resumed["effects"]
                          if record.get("candidate_id")]
        self.assertEqual(len(effect_records), 1)

    # -- 5. 候选超时降级 -------------------------------------------------
    def test_05_candidate_timeout_degradation(self) -> None:
        result = self._run(
            "timeout", fixture=controlled_fixture(
                gate_rule={"min_samples": 10000},
                candidate_policies=[{"accuracy_base": 0.75}]))
        self.assertEqual(result["status"], "COMPLETED")
        statuses = {cid: value["status"] for cid, value in result["candidates"].items()}
        self.assertTrue(statuses)
        self.assertTrue(all(status == "EXPIRED" for status in statuses.values()))
        self.assertEqual(result["state_summary"]["counters"]["timeouts"], len(statuses))
        self.assertEqual(result["state_summary"]["budget"]["used"]["promotions"], 0)
        # 超时候选不得进入发布/回执
        self.assertEqual(result["submissions"], {})

    # -- 6. 标签延迟/缺失 ------------------------------------------------
    def test_06_label_delay_and_absent(self) -> None:
        result = self._run(
            "label", fixture=controlled_fixture(
                n_events=5, label_schedule={"gas-dev-02": 3},
                label_absent=["gas-dev-05"]))
        self.assertEqual(result["status"], "COMPLETED")
        events = {event["event_id"]: event for event in result["events"]}
        self.assertEqual(events["gas-dev-02"]["status"], "SCORED")
        self.assertGreater(events["gas-dev-02"]["round_index"], 2)
        self.assertEqual(events["gas-dev-05"]["status"], "LABEL_ABSENT")
        self.assertEqual(result["final"]["final_label_absent"], ["gas-dev-05"])
        pending = [record for record in
                   (self._state("label")["stages"] if False else [])]
        del pending
        pending_records = [record for record in self._state("label")["stages"]
                           if record["stage"] == "SCORE"
                           and record["status"] == "LABEL_PENDING"]
        self.assertTrue(pending_records)
        for record in pending_records:
            self.assertNotIn("metrics", record["payload"])
        # 迟到事件仍满足 round>=fit_eligible_from_round 才能进入训练
        for record in self._state("label")["stages"]:
            if record["stage"] != "TRAIN" or record["status"] != "COMMITTED":
                continue
            summary = record["payload"]["fit_summary"]
            for event_id, eligible_from in summary["eligibility_round_by_event"].items():
                if event_id == "init_fit":
                    continue
                self.assertGreaterEqual(summary["round_index"], int(eligible_from))

    # -- 7. 回滚恢复三组状态 ---------------------------------------------
    def test_07_rollback_restores_weights_preprocessing_optimizer(self) -> None:
        result = self._run("rollback")
        self.assertEqual(result["status"], "COMPLETED")
        rollbacks = [item for item in result["rollbacks"] if item.get("triggered")]
        self.assertTrue(rollbacks)
        component_check = result["final"]["rollback_component_check"]
        self.assertTrue(component_check["matches_previous_stable"])
        for key in ("weights_sha256", "preprocessing_sha256", "optimizer_sha256"):
            self.assertTrue(component_check[key])
        previous = result["previous_stable"]
        self.assertEqual(result["champion"]["sha256"], previous["sha256"])
        state = self._state("rollback")
        rolled_back = [cid for cid, value in state["candidates"].items()
                       if value["status"] == "ROLLED_BACK"]
        self.assertEqual(len(rolled_back), 1)
        # 回滚后事件继续按现役（restored）评分
        self.assertEqual(result["state_summary"]["budget"]["used"]["rollbacks"], 1)

    # -- 8. 中断点恢复等价（进程内异常） ---------------------------------
    def test_08_interruption_resume_equivalence(self) -> None:
        baseline = self._run("kill-baseline")
        reference = baseline["semantic_digest"]["semantic_sha256"]
        for point in ("SEAL", "TRAIN", "RECEIPT", "EFFECT"):
            with self.subTest(point=point):
                fixture = controlled_fixture()
                controller = InterruptionController(kill_at=point,
                                                    after_commit=True,
                                                    mode="exception")
                with self.assertRaises(Interrupted):
                    self._run("kill-" + point, fixture=fixture,
                              interruption=controller)
                resumed = self._run("kill-" + point, fixture=fixture, resume=True)
                self.assertEqual(resumed["status"], "COMPLETED")
                self.assertEqual(resumed["semantic_digest"]["semantic_sha256"],
                                 reference)
                self.assertEqual(resumed["state_summary"]["budget"]["used"],
                                 baseline["state_summary"]["budget"]["used"])
        # 提交前崩溃：意图已落盘但副作用未完成 → 重启后放弃意图并重做
        fixture = controlled_fixture()
        controller = InterruptionController(kill_at="TRAIN", after_commit=False,
                                            mode="exception")
        with self.assertRaises(Interrupted):
            self._run("kill-before", fixture=fixture, interruption=controller)
        resumed = self._run("kill-before", fixture=fixture, resume=True)
        self.assertEqual(resumed["status"], "COMPLETED")
        self.assertEqual(resumed["semantic_digest"]["semantic_sha256"], reference)
        actions = [note.get("action") for note in
                   resumed["diagnostics"]["recovery_notes"]]
        self.assertIn("resume", actions)
        self.assertTrue(any(action in ("intent_abandoned_redo", "intent_reconciled")
                            for action in actions))

    # -- 9. 10 轮可配置状态机 -------------------------------------------
    def test_09_ten_round_state_machine(self) -> None:
        fixture = controlled_fixture(
            n_events=10, trigger_rule={"kind": "event_orders", "orders": [1, 5]},
            candidate_policies=[{"accuracy_base": 0.30, "accuracy_gate": 0.45},
                                {"accuracy_base": 0.20}],
            gate_rule={"min_samples": 1})
        fixture["samples_per_event"] = {"A": 60}
        fixture["init_fit_samples"] = {"A": 120}
        result = self._run("ten", fixture=fixture)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(len(result["rounds"]["completed"]), 10)
        self.assertEqual(len([event for event in result["events"]
                              if event["role"] == "dev_stream"]), 10)
        self.assertGreaterEqual(len(result["candidates"]), 1)
        self.assertTrue(all(check["ok"] for check in result["checks"]),
                        [check for check in result["checks"] if not check["ok"]])

    # -- 10. 决策证据白名单 + 回归指标口径 ------------------------------
    def test_10_evidence_whitelist_and_regression_metrics(self) -> None:
        with self.assertRaises(ValueError):
            sanitize_decision_evidence({"decision": "PASS", "labels": [1, 2, 3],
                                        "sample_ids": ["s1"]})
        allowed = sanitize_decision_evidence(
            {"decision": "PASS", "candidate_id": "c1", "relative_gain": 0.1,
             "n_samples": 120})
        self.assertEqual(allowed["decision"], "PASS")
        metrics = compute_regression_metrics(
            [10.0, 20.0, 30.0], [8.0, 22.0, 40.0], unit="minutes",
            set_name="unit-test", metric_policy=BEARING_METRIC_POLICY)
        self.assertAlmostEqual(metrics["eval/current/mae"],
                               (2 + 2 + 10) / 3.0, places=12)
        # e = 预测-真实 = [+2, -2, -10]：1/3 高估，2/3 低估
        self.assertAlmostEqual(metrics["eval/current/overestimate_rate"],
                               1.0 / 3.0, places=12)
        self.assertAlmostEqual(metrics["eval/current/underestimate_rate"],
                               2.0 / 3.0, places=12)
        # overestimate_p95 = 所有样本 max(e,0) 的 95 分位；max(e,0)=[2,0,0] → 线性插值 1.8
        self.assertAlmostEqual(metrics["eval/current/overestimate_p95"], 1.8,
                               places=12)


if __name__ == "__main__":
    unittest.main()
