"""Regression coverage for the SDK entry's action and public-metric contract."""
import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

from contest_harness.errors import HarnessError
from contest_harness.round import ModelReceipt, Round
from round_decision import (candidate_guard, parse_action, parse_object, public_gate,
                            receipt_diagnostic, summary_metrics)


class ActionSyntaxTests(unittest.TestCase):
    def test_parse_object_defaults_to_the_strict_content_limit(self):
        self.assertEqual(parse_object('{"action":"KEEP"}'), ({"action": "KEEP"}, None))
        self.assertEqual(parse_object(None), (None, "missing_content"))
        self.assertEqual(parse_object('{"pad":"' + "x" * 600 + '"}'),
                         (None, "content_too_long"))

    def test_valid_action_forms(self):
        accepted = {
            '{"action":"PROMOTE"}': "PROMOTE",
            '  \r\n {"action": "KEEP"}\t ': "KEEP",
            '```json\r\n{"action":"PROMOTE"}\r\n```': "PROMOTE",
            '```\n{"action":"KEEP"}\n```': "KEEP",
            '{"action":"ROLLBACK"}': "ROLLBACK",
        }
        for text, action in accepted.items():
            with self.subTest(text=text):
                self.assertEqual(parse_action(text), (action, None))

    def test_rejected_action_forms(self):
        rejected = [
            ("KEEP", "invalid_json"), ("PROMOTE", "invalid_json"), ("", "empty_content"),
            (None, "missing_content"), ([], "content_not_text"), ("{bad}", "invalid_json"),
            ("{}", "action_missing"), ('{"reason":"test"}', "action_schema_mismatch"),
            ('{"action":"TRAIN"}', "action_not_allowed"), ('{"action":false}', "action_not_allowed"),
            ('{"action":', "invalid_json"),
            ('{"action":"KEEP","action":"PROMOTE"}', "action_schema_mismatch"),
            ('{"action":"PROMOTE","action":"PROMOTE"}', "action_schema_mismatch"),
            ('{"action":"PROMOTE","artifact_id":"arbitrary"}', "action_schema_mismatch"),
            ('{"action":"KEEP"} {"action":"PROMOTE"}', "invalid_json"),
            ('prose\n```json\n{"action":"PROMOTE"}\n```', "invalid_json"),
            ('[["action","PROMOTE"]]', "action_object_required"),
            ('"PROMOTE"', "action_object_required"),
        ]
        for text, reason in rejected:
            with self.subTest(text=text):
                self.assertEqual(parse_action(text), (None, reason))


class ReceiptTests(unittest.TestCase):
    def inspect(self, message, finish_reason="stop", usage=7):
        receipt = ModelReceipt("fixture-call", {"choices": [{"message": message, "finish_reason": finish_reason}],
                                                "usage": {"completion_tokens": usage}})
        return receipt, receipt_diagnostic(receipt, 64)

    def test_reasoning_is_not_a_source_of_actions_or_logs(self):
        receipt, result = self.inspect({"content": None, "reasoning_content": '{"action":"PROMOTE"}'},
                                       "length", 64)
        self.assertEqual(receipt.text, "")
        self.assertEqual(result["visible_output_type"], "NoneType")
        self.assertIsNone(result["parsed_action"])
        self.assertEqual(result["parse_error"], "output_truncated")
        self.assertEqual(result["output_tokens"], 64)
        self.assertEqual(result["receipt_status"], "TRUNCATED")
        self.assertEqual(result["finish_reason_raw"], "length")
        self.assertEqual(result["structure_error"], "output_truncated")
        self.assertIsNone(result["content_parse_error"])
        self.assertIsNone(result["visible_output_preview"])
        self.assertIsNone(result["visible_output_sha256"])
        self.assertNotIn("reasoning_content", json.dumps(result))

    def test_valid_visible_action_with_reasoning_not_logged(self):
        message = {"content": '{"action":"KEEP"}', "reasoning_content": "private"}
        receipt, result = self.inspect(message)
        self.assertEqual(receipt.text, message["content"])
        self.assertEqual(result["parsed_action"], "KEEP")
        self.assertEqual(result["visible_output_length"], len(receipt.text))
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertEqual(result["visible_output_preview"], receipt.text)
        self.assertEqual(result["visible_output_sha256"],
                         hashlib.sha256(receipt.text.encode("utf-8")).hexdigest())
        self.assertFalse(result["visible_output_preview_truncated"])
        self.assertEqual(result["response_fields"],
                         {"has_id": False, "model": None, "object": None, "has_created": False})
        self.assertNotIn("private", json.dumps(result))

    def test_non_stop_or_cap_drops_even_a_complete_action(self):
        for finish, usage, error, status in [
                ("length", 64, "output_truncated", "TRUNCATED"),
                (None, 64, "output_truncated", "TRUNCATED"),
                ("content_filter", 5, "unexpected_finish_reason", "UNEXPECTED_FINISH"),
                ("unknown value", 3, "unexpected_finish_reason", "UNEXPECTED_FINISH")]:
            with self.subTest(finish=finish):
                _, result = self.inspect({"content": '{"action":"PROMOTE"}'}, finish, usage)
                self.assertIsNone(result["parsed_action"])
                self.assertEqual(result["parse_error"], error)
                self.assertEqual(result["receipt_status"], status)
                if finish is not None:
                    self.assertEqual(result["finish_reason_raw"], finish)
        _, result = self.inspect({"content": '{"action":"KEEP"}'}, None, 7)
        self.assertEqual(result["parsed_action"], "KEEP")
        self.assertIsNone(result["finish_reason"])
        self.assertEqual(result["receipt_status"], "VALID_ACTION")

    def test_malformed_choices_and_content(self):
        for choices in (None, [], [{}] * 2, "invalid"):
            with self.subTest(choices=choices):
                result = receipt_diagnostic(ModelReceipt("call", {"choices": choices}), 64)
                self.assertEqual(result["parse_error"], "single_choice_required")
                self.assertEqual(result["receipt_status"], "STRUCTURE_INVALID")
        receipt, result = self.inspect({"content": [{"type": "text", "text": '{"action":"PROMOTE"}'}]})
        self.assertEqual(receipt.text, "")
        self.assertEqual(result["parse_error"], "content_not_text")
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["visible_output_type"], "list")
        _, result = self.inspect({"content": '{"action":"PROMOTE"}', "tool_calls": [{}]})
        self.assertEqual(result["parse_error"], "unexpected_tool_call")
        self.assertEqual(result["receipt_status"], "TOOL_CALL")

    def test_empty_content_is_never_a_valid_receipt(self):
        for content, error in ((None, "missing_content"), ("", "empty_content")):
            with self.subTest(content=content):
                _, result = self.inspect({"content": content})
                self.assertIsNone(result["parsed_action"])
                self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
                self.assertEqual(result["parse_error"], error)

    def test_requested_and_observed_are_reported_separately(self):
        receipt = ModelReceipt("fixture-call", {
            "id": "chatcmpl-1", "model": "fixture-model", "object": "chat.completion",
            "created": 1700000000,
            "choices": [{"message": {"content": '{"action":"KEEP"}'}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 7}})
        result = receipt_diagnostic(receipt, 64, request={
            "max_tokens": 32, "temperature": 0, "enable_thinking": False,
            "response_format": {"type": "json_object"}})
        self.assertEqual(result["sdk_requested"],
                         {"max_tokens": 32, "temperature": 0, "enable_thinking": False,
                          "response_format": {"type": "json_object"}})
        self.assertEqual(result["max_output_tokens_requested"], 64)
        self.assertEqual(result["output_tokens"], 7)
        self.assertEqual(result["response_fields"],
                         {"has_id": True, "model": "fixture-model",
                          "object": "chat.completion", "has_created": True})
        self.assertEqual(result["receipt_status"], "VALID_ACTION")


class GateTests(unittest.TestCase):
    def test_platform_candidate_required_and_must_agree(self):
        before, improved = {"macro_f1": .60, "accuracy": .70}, {"macro_f1": .61, "accuracy": .71}
        self.assertEqual(candidate_guard("A", before, improved, improved), (True, None))
        self.assertEqual(candidate_guard("A", before, improved, {}), (False, "host_metrics_missing"))
        self.assertEqual(candidate_guard("A", before, improved, before), (False, "host_local_metrics_disagree"))
        self.assertEqual(candidate_guard("A", before, before, before), (False, "public_guard_rejected"))

    def test_direction_regression_and_asymmetric_guard(self):
        parent = {"rmse": 10, "mae": 8, "nasa_score": 50}
        improved = {"rmse": 9, "mae": 8, "nasa_score": 51}
        self.assertTrue(public_gate("B", parent, improved))
        self.assertFalse(public_gate("C", parent, improved))
        self.assertTrue(public_gate("C", parent, {**improved, "nasa_score": 49}))
        self.assertFalse(public_gate("C", parent, {"rmse": 9, "mae": 7}))
        self.assertFalse(public_gate("B", parent, {**improved, "mae": 9}))

    def test_summary_drops_invalid_values(self):
        invalid = {"rmse": 10**400, "mae": -1, "nasa_score": float("inf"), "macro_f1": float("nan"),
                   "accuracy": True, "unknown": 3}
        self.assertEqual(summary_metrics(invalid), {})

    def test_summary_keeps_fixed6_and_gates_on_it(self):
        self.assertEqual(summary_metrics({"macro_f1": .7, "macro_f1_fixed6": .6,
                                          "accuracy": .8}),
                         {"macro_f1": .7, "macro_f1_fixed6": .6, "accuracy": .8})
        before = {"macro_f1": .70, "macro_f1_fixed6": .60, "accuracy": .80}
        self.assertTrue(public_gate("A", before, {"macro_f1": .70, "macro_f1_fixed6": .61,
                                                  "accuracy": .80}))
        self.assertFalse(public_gate("A", before, {"macro_f1": .80, "macro_f1_fixed6": .59,
                                                   "accuracy": .80}))


class SdkDecisionContractTests(unittest.TestCase):
    def test_model_options_call_id_and_ack(self):
        start = {"prompt": "test", "prompt_version": "test", "dataset_key": "A", "round_index": 1,
                 "task_contract": {}, "model_name": "fixture", "max_output_tokens": 64,
                 "parent_artifact": {"artifact_id": "parent", "artifact": {}},
                 "parent_checkpoint_sha256": "fixture"}
        response = {"type": "model_response", "id": 0, "call_id": "call-1",
                    "response": {"choices": [{"message": {"content": '{"action":"KEEP"}'}}]}}
        reader = io.StringIO(json.dumps(response) + '\n{"type":"round_ack","accepted":false}\n')
        writer = io.StringIO()
        rnd = Round(start, reader, writer)
        messages = [{"role": "user", "content": "action"}]
        with self.assertRaisesRegex(HarnessError, "MAX_TOKENS_INVALID"):
            rnd.model(messages, max_tokens=65)
        receipt = rnd.model(messages, enable_thinking=False, response_format={"type": "json_object"},
                            max_tokens=64)
        self.assertEqual(receipt.call_id, "call-1")
        with self.assertRaisesRegex(HarnessError, "ROUND_ACK_MISSING"):
            rnd.finish(selected_artifact_id="parent", hypothesis="fixture", change_summary="fixture",
                       reason="KEEP", configuration={}, seed=42)
        self.assertFalse(rnd._finished)
        model, complete = map(json.loads, writer.getvalue().splitlines())
        self.assertIs(model["enable_thinking"], False)
        self.assertEqual(model["response_format"], {"type": "json_object"})
        self.assertEqual(complete["record"]["model_call_ids"], ["call-1"])

    def test_missing_model_receipt_cannot_complete_round(self):
        from unittest.mock import patch
        rnd = object.__new__(Round)
        rnd._finished, rnd.call_ids, rnd.history_ids, rnd.max_output_tokens = False, [], [], 64
        with patch.object(rnd, "_rpc", return_value={"response": {}}):
            with self.assertRaisesRegex(HarnessError, "MODEL_RECEIPT_INVALID"):
                rnd.model([{"role": "user", "content": "action"}])
        with self.assertRaisesRegex(HarnessError, "MODEL_CALL_REQUIRED"):
            rnd.finish(selected_artifact_id="parent", hypothesis="fixture", change_summary="fixture",
                       reason="KEEP", configuration={}, seed=42)


if __name__ == "__main__":
    unittest.main()
