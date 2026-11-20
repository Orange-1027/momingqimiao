# -*- coding: utf-8 -*-
"""T13 ``learning.gate`` 门控记录契约测试（不依赖原始数据）。

覆盖：
1. gate_decision 字段契约完整（Lead 冻结的字段清单）；
2. 逐条件「实际值/阈值/是否满足/首个失败条件」；支持条件 + delta 条件顺序；
3. 三值决策 STAGE/REJECT/DEFER 与 evidence_sha256 稳定性/防篡改校验；
4. 气体候选门控映射：PASS=STAGE、REJECT=REJECT、DEFER→REJECT（不产生 DEFER）；
5. promotion/rollback 子对象字段完整且不混入监测状态（decision 只表示候选门控）。
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.learning import gate  # noqa: E402


SUPPORT_RULE = {"min_samples": 100, "key_group_support": {"class4": 20, "class1": 20}}
DELTA_RULE = {"conditions": {
    "delta_macro_f1": {"metric": "macro_f1", "threshold": 0.02, "op": ">="},
    "delta_recall_class4": {"metric": "recall_c4", "threshold": 0.05, "op": ">="},
    "precision_class4": {"metric": "precision_c4", "threshold": 0.25, "op": ">="},
    "delta_recall_class1": {"metric": "class1_recall", "threshold": -0.10, "op": ">="},
}}
PARENT = {"macro_f1": 0.50, "recall_c4": 0.30, "precision_c4": 0.60,
          "class1_recall": 0.95}
CANDIDATE = {"macro_f1": 0.58, "recall_c4": 0.50, "precision_c4": 0.62,
             "class1_recall": 0.93}


def make_decision(**overrides):
    kwargs = {
        "gate_id": "gate-test-01", "task": "gas",
        "gate_batch_id": "gas-mlp-dev-02", "gate_batch_role": "dev_stream",
        "parent_artifact_sha256": "a" * 64,
        "candidate_artifact_sha256": "b" * 64,
        "candidate_id": "cand-01", "n": 161,
        "support_rule": SUPPORT_RULE,
        "support": {"class4": 30, "class1": 64},
        "delta_rule": DELTA_RULE,
        "parent_metrics": PARENT, "candidate_metrics": CANDIDATE,
        "promotion": {"eligible": True,
                      "effective_from_event": "gas-mlp-dev-03",
                      "blocked_reason": None},
        "rollback": gate.build_monitor_rollback_reference(checked=False),
    }
    kwargs.update(overrides)
    return gate.build_gate_decision(**kwargs)


class GateDecisionContractTest(unittest.TestCase):
    def test_contract_fields_complete(self):
        record = make_decision()
        for field in gate.REQUIRED_FIELDS:
            self.assertIn(field, record)
        self.assertIn("min_samples", record["support"])
        self.assertIn("key_group_support", record["support"])
        for condition in record["conditions"]:
            for field in gate.CONDITION_FIELDS:
                self.assertIn(field, condition)
        for field in gate.PROMOTION_FIELDS:
            self.assertIn(field, record["promotion"])
        for field in gate.ROLLBACK_FIELDS:
            self.assertIn(field, record["rollback"])

    def test_support_and_delta_condition_order(self):
        record = make_decision()
        condition_ids = [item["id"] for item in record["conditions"]]
        self.assertEqual(condition_ids[0], "min_samples")
        self.assertIn("support__class4", condition_ids)
        self.assertIn("support__class1", condition_ids)
        delta_start = min(index for index, cid in enumerate(condition_ids)
                          if cid.startswith("delta_"))
        self.assertTrue(all(cid.startswith("support") or cid == "min_samples"
                            for cid in condition_ids[:delta_start]))
        for condition in record["conditions"]:
            self.assertIn(condition["kind"], ("support", "delta"))
            if condition["kind"] == "delta":
                self.assertIn("metric", condition)
                self.assertIn("delta", condition)

    def test_pass_maps_to_stage(self):
        record = make_decision()
        self.assertEqual(record["decision"], "STAGE")
        self.assertIsNone(record["first_failed"])
        self.assertEqual(record["all_failed"], [])
        mapping = gate.gas_candidate_gate(record)
        self.assertEqual(mapping["decision"], "PASS")
        self.assertEqual(mapping["tri_state"], "STAGE")
        gate.validate_gate_decision(record)

    def test_reject_first_failed_and_all_failed(self):
        weak = dict(CANDIDATE)
        weak["macro_f1"] = 0.51      # delta +0.01 < +0.02
        weak["class1_recall"] = 0.80  # delta -0.15 < -0.10
        record = make_decision(candidate_metrics=weak)
        self.assertEqual(record["decision"], "REJECT")
        self.assertEqual(record["first_failed"], "delta_macro_f1")
        self.assertEqual(record["all_failed"],
                         ["delta_macro_f1", "delta_recall_class1"])
        mapping = gate.gas_candidate_gate(record)
        self.assertEqual(mapping["decision"], "REJECT")
        self.assertEqual(mapping["first_failed"], "delta_macro_f1")

    def test_support_insufficient_is_reject_not_defer(self):
        record = make_decision(
            n=161, support={"class4": 5, "class1": 64})
        self.assertEqual(record["decision"], "REJECT")
        self.assertIn("support__class4", record["all_failed"])
        mapping = gate.gas_candidate_gate(record)
        self.assertEqual(mapping["decision"], "REJECT")
        self.assertTrue(mapping["support_insufficient"])
        self.assertEqual(mapping["tri_state"], "REJECT")

    def test_defer_allowed_in_generic_record_but_maps_to_reject_for_gas(self):
        weak = dict(CANDIDATE)
        weak["macro_f1"] = 0.51
        record = make_decision(candidate_metrics=weak, decision_override="DEFER")
        self.assertEqual(record["decision"], "DEFER")
        mapping = gate.gas_candidate_gate(record)
        self.assertEqual(mapping["decision"], "REJECT")
        self.assertEqual(mapping["tri_state"], "DEFER")
        gate.validate_gate_decision(record)

    def test_evidence_sha_stable_and_tamper_detected(self):
        first = make_decision(decided_at="2026-11-12T00:00:00Z")
        second = make_decision(decided_at="2026-11-12T00:00:00Z")
        self.assertEqual(first["evidence_sha256"], second["evidence_sha256"])
        tampered = copy.deepcopy(first)
        tampered["candidate_id"] = "cand-tampered"
        with self.assertRaises(gate.GateDecisionError):
            gate.validate_gate_decision(tampered)
        tampered2 = copy.deepcopy(first)
        tampered2["first_failed"] = "delta_macro_f1"
        with self.assertRaises(gate.GateDecisionError):
            gate.validate_gate_decision(tampered2)

    def test_invalid_decision_rejected(self):
        with self.assertRaises(gate.GateDecisionError):
            make_decision(decision_override="PROMOTE")
        with self.assertRaises(ValueError):
            make_decision(quality=None) if False else gate.validate_gate_decision({})

    def test_promotion_and_rollback_fields_are_references_not_monitor_state(self):
        record = make_decision()
        self.assertIn("eligible", record["promotion"])
        self.assertIn("effective_from_event", record["promotion"])
        self.assertIn("blocked_reason", record["promotion"])
        self.assertIn("checked", record["rollback"])
        self.assertIn("trigger_batch", record["rollback"])
        self.assertNotIn(record["decision"], ("ALERT", "ROLLBACK"))


if __name__ == "__main__":
    unittest.main()
