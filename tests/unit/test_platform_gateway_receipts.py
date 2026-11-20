"""Mock coverage for the Gateway receipt diagnostic contract.

Every receipt here is a local fixture. Nothing contacts a real model, Gateway
or network; the point is to pin what a failed round can and cannot observe.
"""
import hashlib
import json
from pathlib import Path
import sys
import unittest

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

from contest_harness.round import ModelReceipt
from round_decision import FINISH_RAW_LIMIT, PREVIEW_LIMIT, RECEIPT_STATUSES, receipt_diagnostic

SECRET = "hidden-reasoning-7f3a2c"


def standard(content='{"action":"KEEP"}', finish_reason="stop", completion_tokens=7, **message_extra):
    """A minimal SDK-shaped response: one choice, one message, one usage block."""
    return {"choices": [{"message": {"content": content, **message_extra},
                         "finish_reason": finish_reason}],
            "usage": {"completion_tokens": completion_tokens}}


def inspect(response, token_limit=64, request=None):
    return receipt_diagnostic(ModelReceipt("fixture-call", response), token_limit, request=request)


def inspect_content(content, finish_reason="stop", completion_tokens=7, token_limit=64, **message_extra):
    return inspect(standard(content, finish_reason, completion_tokens, **message_extra), token_limit)


class ValidActionTests(unittest.TestCase):
    def test_short_json_is_a_valid_action(self):
        content = '{"action":"KEEP"}'
        result = inspect(standard())
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertEqual(result["parsed_action"], "KEEP")
        self.assertIsNone(result["parse_error"])
        self.assertIsNone(result["content_parse_error"])
        self.assertIsNone(result["structure_error"])
        self.assertEqual(result["model_call_id"], "fixture-call")
        self.assertEqual(result["max_output_tokens_requested"], 64)
        self.assertEqual(result["output_tokens"], 7)
        self.assertEqual(result["finish_reason"], "stop")
        self.assertEqual(result["finish_reason_raw"], "stop")
        self.assertFalse(result["output_at_limit"])
        self.assertFalse(result["reasoning_present"])
        self.assertIsNone(result["reasoning_tokens"])
        self.assertFalse(result["inline_think"])
        self.assertEqual(result["visible_output_type"], "str")
        self.assertEqual(result["visible_output_length"], len(content))
        self.assertEqual(result["visible_output_sha256"],
                         hashlib.sha256(content.encode("utf-8")).hexdigest())
        self.assertEqual(result["visible_output_preview"], content)
        self.assertFalse(result["visible_output_preview_truncated"])
        self.assertIn(result["receipt_status"], RECEIPT_STATUSES)

    def test_fenced_json_is_a_valid_action(self):
        content = '```json\n{"action":"PROMOTE"}\n```'
        result = inspect_content(content)
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertEqual(result["parsed_action"], "PROMOTE")
        self.assertEqual(result["visible_output_preview"],
                         '```json\ufffd{"action":"PROMOTE"}\ufffd```')

    def test_surrounding_whitespace_is_preserved_in_the_preview(self):
        content = ' \r\n{"action":"ROLLBACK"}\t '
        result = inspect_content(content)
        self.assertEqual(result["parsed_action"], "ROLLBACK")
        self.assertEqual(result["visible_output_preview"],
                         ' \ufffd\ufffd{"action":"ROLLBACK"}\ufffd ')
        self.assertEqual(result["visible_output_length"], len(content))

    def test_unicode_visible_output_hashes_utf8_bytes(self):
        content = '{"action":"中文"}'
        result = inspect_content(content)
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["parse_error"], "action_not_allowed")
        self.assertEqual(result["visible_output_preview"], content)
        self.assertEqual(result["visible_output_sha256"],
                         hashlib.sha256(content.encode("utf-8")).hexdigest())


class EmptyOutputTests(unittest.TestCase):
    def test_null_content_is_empty_output(self):
        result = inspect_content(None)
        self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
        self.assertIsNone(result["parsed_action"])
        self.assertEqual(result["parse_error"], "missing_content")
        self.assertEqual(result["content_parse_error"], "missing_content")
        self.assertIsNone(result["structure_error"])
        self.assertEqual(result["visible_output_type"], "NoneType")
        self.assertIsNone(result["visible_output_length"])
        self.assertIsNone(result["visible_output_sha256"])
        self.assertIsNone(result["visible_output_preview"])
        self.assertFalse(result["visible_output_preview_truncated"])

    def test_empty_string_content_is_empty_output(self):
        result = inspect_content("")
        self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
        self.assertIsNone(result["parsed_action"])
        self.assertEqual(result["parse_error"], "empty_content")
        self.assertEqual(result["visible_output_length"], 0)
        self.assertEqual(result["visible_output_preview"], "")
        self.assertEqual(result["visible_output_sha256"], hashlib.sha256(b"").hexdigest())

    def test_blank_content_is_empty_output(self):
        result = inspect_content("  \n\t")
        self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
        self.assertEqual(result["parse_error"], "empty_content")
        self.assertNotIn("\n", result["visible_output_preview"])

    def test_missing_content_key_is_empty_output(self):
        response = {"choices": [{"message": {}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}}
        result = inspect(response)
        self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
        self.assertEqual(result["parse_error"], "missing_content")
        self.assertEqual(result["message_fields"], [])

    def test_missing_message_key_is_empty_output(self):
        response = {"choices": [{"finish_reason": "stop"}], "usage": {"completion_tokens": 1}}
        result = inspect(response)
        self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
        self.assertEqual(result["parse_error"], "missing_content")
        self.assertEqual(result["choice_fields"], ["finish_reason"])
        self.assertEqual(result["message_fields"], [])

    def test_non_mapping_message_is_empty_output(self):
        response = {"choices": [{"message": "visible text", "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 1}}
        result = inspect(response)
        self.assertEqual(result["receipt_status"], "EMPTY_OUTPUT")
        self.assertEqual(result["visible_output_type"], "NoneType")
        self.assertEqual(result["message_fields"], [])


class StructureVariationTests(unittest.TestCase):
    def test_multiple_choices_are_structure_invalid(self):
        response = {"choices": [{"message": {"content": '{"action":"KEEP"}'}, "finish_reason": "stop"},
                                {"message": {"content": '{"action":"KEEP"}'}, "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 4}}
        result = inspect(response)
        self.assertEqual(result["receipt_status"], "STRUCTURE_INVALID")
        self.assertEqual(result["parse_error"], "single_choice_required")
        self.assertEqual(result["structure_error"], "single_choice_required")
        self.assertIsNone(result["content_parse_error"])
        self.assertIsNone(result["parsed_action"])
        self.assertEqual(result["choice_fields"], ["finish_reason", "message"])
        self.assertEqual(result["message_fields"], [])

    def test_choices_of_wrong_type_are_structure_invalid(self):
        result = inspect({"choices": "invalid", "usage": {"completion_tokens": 1}})
        self.assertEqual(result["receipt_status"], "STRUCTURE_INVALID")
        self.assertEqual(result["parse_error"], "single_choice_required")
        self.assertEqual(result["choice_fields"], [])

    def test_missing_choices_is_structure_invalid(self):
        result = inspect({"id": "chatcmpl-1", "usage": {"completion_tokens": 1}})
        self.assertEqual(result["receipt_status"], "STRUCTURE_INVALID")
        self.assertEqual(result["parse_error"], "single_choice_required")

    def test_response_that_is_not_a_mapping_is_structure_invalid(self):
        result = receipt_diagnostic(ModelReceipt("fixture-call", "not-a-dict"), 64)
        self.assertEqual(result["receipt_status"], "STRUCTURE_INVALID")
        self.assertEqual(result["parse_error"], "single_choice_required")
        self.assertEqual(result["response_fields"],
                         {"has_id": False, "model": None, "object": None, "has_created": False})
        self.assertIsNone(result["output_tokens"])

    def test_missing_response_metadata_is_reported_as_absent(self):
        result = inspect(standard())
        self.assertEqual(result["response_fields"],
                         {"has_id": False, "model": None, "object": None, "has_created": False})

    def test_present_response_metadata_is_bounded(self):
        response = standard()
        response.update({"id": "chatcmpl-1", "model": "qwen3-32b",
                         "object": "chat.completion", "created": 1700000000})
        result = inspect(response)
        self.assertEqual(result["response_fields"]["has_id"], True)
        self.assertEqual(result["response_fields"]["model"], "qwen3-32b")
        self.assertEqual(result["response_fields"]["object"], "chat.completion")
        self.assertEqual(result["response_fields"]["has_created"], True)
        self.assertEqual(result["receipt_status"], "VALID_ACTION")

    def test_missing_usage_keeps_observed_fields_optional(self):
        response = {"choices": [{"message": {"content": '{"action":"KEEP"}'},
                                 "finish_reason": "stop"}]}
        result = inspect(response)
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertIsNone(result["output_tokens"])
        self.assertIsNone(result["output_at_limit"])
        self.assertIsNone(result["reasoning_tokens"])

    def test_invalid_usage_values_are_not_coerced(self):
        for usage in ("bad", {"completion_tokens": True}, {"completion_tokens": -1},
                      {"completion_tokens": 8.5}):
            with self.subTest(usage=usage):
                response = {"choices": [{"message": {"content": '{"action":"KEEP"}'},
                                         "finish_reason": "stop"}], "usage": usage}
                result = inspect(response)
                self.assertEqual(result["receipt_status"], "VALID_ACTION")
                self.assertIsNone(result["output_tokens"])
                self.assertIsNone(result["output_at_limit"])

    def test_empty_tool_call_list_is_not_a_call(self):
        result = inspect(standard(tool_calls=[]))
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertEqual(result["message_fields"], ["content", "tool_calls"])

    def test_reasoning_key_name_is_never_reported(self):
        result = inspect(standard(reasoning_content=SECRET))
        self.assertEqual(result["message_fields"], ["content"])
        self.assertTrue(result["reasoning_present"])
        serialized = json.dumps(result)
        self.assertNotIn("reasoning_content", serialized)
        self.assertNotIn(SECRET, serialized)


class FinishAndTruncationTests(unittest.TestCase):
    def test_reasoning_only_with_length_is_truncated(self):
        result = inspect(standard(None, "length", 64, reasoning_content=SECRET))
        self.assertEqual(result["receipt_status"], "TRUNCATED")
        self.assertEqual(result["parse_error"], "output_truncated")
        self.assertEqual(result["structure_error"], "output_truncated")
        self.assertIsNone(result["content_parse_error"])
        self.assertIsNone(result["parsed_action"])
        self.assertTrue(result["reasoning_present"])
        self.assertIsNone(result["visible_output_preview"])
        self.assertIsNone(result["visible_output_sha256"])
        serialized = json.dumps(result)
        self.assertNotIn("reasoning_content", serialized)
        self.assertNotIn(SECRET, serialized)

    def test_null_content_with_length_is_truncated(self):
        result = inspect(standard(None, "length", 64))
        self.assertEqual(result["receipt_status"], "TRUNCATED")
        self.assertEqual(result["output_tokens"], 64)
        self.assertTrue(result["output_at_limit"])

    def test_tokens_at_limit_without_finish_is_truncated(self):
        response = {"choices": [{"message": {"content": '{"action":"KEEP"}'}}],
                    "usage": {"completion_tokens": 64}}
        result = inspect(response)
        self.assertIsNone(result["finish_reason"])
        self.assertIsNone(result["finish_reason_raw"])
        self.assertTrue(result["output_at_limit"])
        self.assertEqual(result["receipt_status"], "TRUNCATED")
        self.assertEqual(result["parse_error"], "output_truncated")
        self.assertIsNone(result["parsed_action"])

    def test_tokens_at_limit_with_stop_is_accepted(self):
        content = '{"action":"KEEP"}'
        result = inspect_content(content, "stop", 64)
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertEqual(result["parsed_action"], "KEEP")
        self.assertTrue(result["output_at_limit"])

    def test_tokens_below_limit_without_finish_is_accepted(self):
        response = {"choices": [{"message": {"content": '{"action":"KEEP"}'}}],
                    "usage": {"completion_tokens": 7}}
        result = inspect(response)
        self.assertIsNone(result["finish_reason"])
        self.assertFalse(result["output_at_limit"])
        self.assertEqual(result["parsed_action"], "KEEP")

    def test_known_unexpected_finish_reason_drops_the_action(self):
        result = inspect_content('{"action":"PROMOTE"}', "content_filter", 5)
        self.assertEqual(result["receipt_status"], "UNEXPECTED_FINISH")
        self.assertEqual(result["finish_reason"], "content_filter")
        self.assertEqual(result["finish_reason_raw"], "content_filter")
        self.assertEqual(result["parse_error"], "unexpected_finish_reason")
        self.assertIsNone(result["parsed_action"])

    def test_unknown_finish_reason_is_preserved_raw(self):
        result = inspect_content('{"action":"PROMOTE"}', "safety_blocked", 5)
        self.assertEqual(result["receipt_status"], "UNEXPECTED_FINISH")
        self.assertEqual(result["finish_reason"], "unknown")
        self.assertEqual(result["finish_reason_raw"], "safety_blocked")
        self.assertEqual(result["parse_error"], "unexpected_finish_reason")

    def test_long_finish_reason_raw_is_bounded(self):
        raw = "x" * (FINISH_RAW_LIMIT + 40)
        result = inspect_content('{"action":"KEEP"}', raw, 5)
        self.assertEqual(result["finish_reason"], "unknown")
        self.assertEqual(result["finish_reason_raw"], "x" * FINISH_RAW_LIMIT)

    def test_non_string_finish_reason_is_not_fabricated(self):
        result = inspect_content('{"action":"KEEP"}', 3, 5)
        self.assertEqual(result["receipt_status"], "UNEXPECTED_FINISH")
        self.assertEqual(result["finish_reason"], "unknown")
        self.assertIsNone(result["finish_reason_raw"])

    def test_tool_call_wins_over_finish_reason(self):
        result = inspect_content(None, "content_filter", 5, tool_calls=[{"id": "call-1"}])
        self.assertEqual(result["receipt_status"], "TOOL_CALL")
        self.assertEqual(result["parse_error"], "unexpected_tool_call")

    def test_tool_calls_are_a_tool_call(self):
        result = inspect_content(None, "stop", 7, tool_calls=[{"id": "call-1"}])
        self.assertEqual(result["receipt_status"], "TOOL_CALL")
        self.assertEqual(result["parse_error"], "unexpected_tool_call")
        self.assertEqual(result["structure_error"], "unexpected_tool_call")
        self.assertIsNone(result["content_parse_error"])
        self.assertIsNone(result["parsed_action"])
        self.assertEqual(result["message_fields"], ["content", "tool_calls"])

    def test_function_call_is_a_tool_call(self):
        result = inspect_content(None, "stop", 7, function_call={"name": "submit"})
        self.assertEqual(result["receipt_status"], "TOOL_CALL")
        self.assertEqual(result["parse_error"], "unexpected_tool_call")


class InvalidContentTests(unittest.TestCase):
    def test_overlong_visible_content_is_rejected(self):
        content = '{"action":"KEEP","pad":"' + "x" * 600 + '"}'
        result = inspect_content(content)
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["parse_error"], "content_too_long")
        self.assertEqual(result["content_parse_error"], "content_too_long")
        self.assertIsNone(result["structure_error"])
        self.assertEqual(result["visible_output_length"], len(content))
        self.assertEqual(result["visible_output_sha256"],
                         hashlib.sha256(content.encode("utf-8")).hexdigest())
        self.assertEqual(len(result["visible_output_preview"]), PREVIEW_LIMIT)
        self.assertTrue(result["visible_output_preview_truncated"])

    def test_duplicate_keys_are_rejected(self):
        result = inspect_content('{"action":"KEEP","action":"PROMOTE"}')
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["parse_error"], "action_schema_mismatch")
        self.assertIsNone(result["structure_error"])

    def test_unknown_field_is_rejected(self):
        result = inspect_content('{"action":"PROMOTE","artifact_id":"x"}')
        self.assertEqual(result["parse_error"], "action_schema_mismatch")

    def test_non_whitelisted_action_is_rejected(self):
        result = inspect_content('{"action":"TRAIN"}')
        self.assertEqual(result["parse_error"], "action_not_allowed")
        self.assertIsNone(result["parsed_action"])

    def test_missing_action_is_rejected(self):
        result = inspect_content("{}")
        self.assertEqual(result["parse_error"], "action_missing")

    def test_concatenated_objects_are_rejected(self):
        result = inspect_content('{"action":"KEEP"} {"action":"PROMOTE"}')
        self.assertEqual(result["parse_error"], "invalid_json")

    def test_array_content_is_rejected(self):
        result = inspect_content("[1, 2]")
        self.assertEqual(result["parse_error"], "action_object_required")

    def test_list_visible_content_is_invalid_content(self):
        result = inspect_content([{"type": "text", "text": '{"action":"PROMOTE"}'}])
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["parse_error"], "content_not_text")
        self.assertEqual(result["visible_output_type"], "list")
        self.assertEqual(result["visible_output_length"], 1)
        self.assertIsNone(result["visible_output_sha256"])
        self.assertIsNone(result["visible_output_preview"])

    def test_mapping_visible_content_is_invalid_content(self):
        result = inspect_content({"action": "KEEP"})
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["parse_error"], "content_not_text")
        self.assertEqual(result["visible_output_type"], "dict")
        self.assertIsNone(result["visible_output_length"])

    def test_long_valid_content_preview_is_bounded(self):
        content = '{"action":"KEEP"}' + " " * 280
        result = inspect_content(content)
        self.assertEqual(result["parsed_action"], "KEEP")
        self.assertEqual(result["visible_output_length"], len(content))
        self.assertEqual(len(result["visible_output_preview"]), PREVIEW_LIMIT)
        self.assertTrue(result["visible_output_preview_truncated"])
        self.assertEqual(result["visible_output_sha256"],
                         hashlib.sha256(content.encode("utf-8")).hexdigest())


class RequestedObservedTests(unittest.TestCase):
    def test_requested_values_are_separate_from_observed_receipt(self):
        request = {"max_tokens": 32, "temperature": 0, "enable_thinking": False,
                   "response_format": {"type": "json_object"}}
        response = standard()
        response["id"] = "chatcmpl-1"
        result = inspect(response, token_limit=64, request=request)
        self.assertEqual(result["sdk_requested"],
                         {"max_tokens": 32, "temperature": 0, "enable_thinking": False,
                          "response_format": {"type": "json_object"}})
        # Requested limit and the observed receipt usage must not be merged.
        self.assertEqual(result["max_output_tokens_requested"], 64)
        self.assertEqual(result["output_tokens"], 7)
        self.assertEqual(result["response_fields"]["has_id"], True)

    def test_absent_request_leaves_requested_values_none(self):
        result = inspect(standard())
        self.assertEqual(result["sdk_requested"],
                         {"max_tokens": None, "temperature": None,
                          "enable_thinking": None, "response_format": None})

    def test_invalid_request_values_are_not_coerced(self):
        request = {"max_tokens": "64", "temperature": float("nan"),
                   "enable_thinking": "false", "response_format": "json_object"}
        result = inspect(standard(), request=request)
        self.assertIsNone(result["sdk_requested"]["max_tokens"])
        self.assertIsNone(result["sdk_requested"]["temperature"])
        self.assertIsNone(result["sdk_requested"]["enable_thinking"])
        self.assertEqual(result["sdk_requested"]["response_format"], {"type": "json_object"})

    def test_non_mapping_request_is_ignored(self):
        result = inspect(standard(), request=["max_tokens", 64])
        self.assertEqual(result["sdk_requested"]["max_tokens"], None)

    def test_zero_temperature_is_retained(self):
        result = inspect(standard(), request={"temperature": 0})
        self.assertEqual(result["sdk_requested"]["temperature"], 0)


class SafetyTests(unittest.TestCase):
    def test_reasoning_text_is_never_serialised(self):
        result = inspect(standard(reasoning_content=SECRET))
        serialized = json.dumps(result)
        self.assertNotIn(SECRET, serialized)
        self.assertNotIn("reasoning_content", serialized)
        self.assertEqual(result["visible_output_preview"], '{"action":"KEEP"}')

    def test_preview_replaces_non_printable_characters(self):
        result = inspect_content('{"action":"KEEP"}\x01')
        self.assertNotIn("\x01", result["visible_output_preview"])
        self.assertIn("\ufffd", result["visible_output_preview"])
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")

    def test_receipt_status_vocabulary_is_closed(self):
        statuses = {
            inspect(standard())["receipt_status"],
            inspect_content("")["receipt_status"],
            inspect_content('{"action":"TRAIN"}')["receipt_status"],
            inspect_content('{"action":"KEEP"}', "length", 64)["receipt_status"],
            inspect_content('{"action":"KEEP"}', "content_filter", 5)["receipt_status"],
            inspect_content(None, "stop", 7, tool_calls=[{}])["receipt_status"],
            inspect({"choices": []})["receipt_status"],
        }
        self.assertEqual(statuses, set(RECEIPT_STATUSES))

    def test_plain_mapping_receipt_is_supported_for_mocks(self):
        result = receipt_diagnostic({"call_id": "raw-1", "response": standard()}, 64)
        self.assertEqual(result["model_call_id"], "raw-1")
        self.assertEqual(result["parsed_action"], "KEEP")


class CustomParserTests(unittest.TestCase):
    def test_custom_parser_success_is_a_valid_action(self):
        result = receipt_diagnostic(
            ModelReceipt("fixture-call", standard('{"drift_type":"sudden"}')),
            64, parser=lambda text: ({"drift_type": "sudden"}, None))
        self.assertEqual(result["receipt_status"], "VALID_ACTION")
        self.assertEqual(result["parsed_action"], {"drift_type": "sudden"})
        self.assertIsNone(result["content_parse_error"])

    def test_custom_parser_error_is_invalid_content(self):
        result = receipt_diagnostic(
            ModelReceipt("fixture-call", standard('{"drift_type":"sudden"}')),
            64, parser=lambda text: (None, "strategy_schema_mismatch"))
        self.assertEqual(result["receipt_status"], "INVALID_CONTENT")
        self.assertEqual(result["parse_error"], "strategy_schema_mismatch")
        self.assertIsNone(result["parsed_action"])

    def test_structure_error_skips_content_parsing(self):
        result = receipt_diagnostic(
            ModelReceipt("fixture-call", standard('{"drift_type":"sudden"}', "length", 64)),
            64, parser=lambda text: ({"drift_type": "sudden"}, None))
        self.assertEqual(result["receipt_status"], "TRUNCATED")
        self.assertIsNone(result["parsed_action"])
        self.assertIsNone(result["content_parse_error"])


if __name__ == "__main__":
    unittest.main()
