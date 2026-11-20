"""Offline regression checks for the native PyTRiO bridge."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from zhixun_engine.adapters.llm import pytrio_native
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider


MESSAGES = [{"role": "system", "content": "只输出合成结果。"},
            {"role": "user", "content": "训练预算为零。"}]


class NativeBridgeCompatibilityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.provider = NativePyTrioProvider(evidence_dir=self.out)
        self.tokenizer = Mock(eos_token="<|im_end|>")
        self.tokenizer.apply_chat_template.return_value = "合成提示<|im_end|>"
        self.tokenizer.encode.return_value = [1, 2]
        self.sampling = Mock()
        self.sampling.get_tokenizer.return_value = self.tokenizer
        self.pytrio = ModuleType("pytrio")
        self.pytrio.configure = Mock()
        self.pytrio.ServiceClient = Mock(return_value=SimpleNamespace(
            create_sampling_client=Mock(return_value=self.sampling)))
        self.types = ModuleType("pytrio.types")
        self.types.ModelInput = SimpleNamespace(from_ints=tuple)
        self.types.SamplingParams = SimpleNamespace

    def bridge(self, command, *, input, **kwargs):
        self.assertEqual(command[1:3], ["-X", "utf8"])
        self.assertEqual(kwargs["encoding"], "utf-8")
        stdout = io.StringIO()
        with patch.dict(sys.modules, {"pytrio": self.pytrio, "pytrio.types": self.types}), \
                patch.object(sys, "stdin", io.StringIO(input)), \
                patch.object(sys, "stdout", stdout), patch.object(pytrio_native, "_sanitize_sys_path"):
            self.assertEqual(pytrio_native.main(), 0)
        return subprocess.CompletedProcess(command, 0, stdout.getvalue(), "")

    def response(self, text, reason="stop"):
        self.sampling.sample.return_value = SimpleNamespace(result=lambda: SimpleNamespace(
            sequences=[SimpleNamespace(text=text, stop_reason=reason)],
            input_tokens=2, output_tokens=3))

    def proposal(self):
        return self.provider.propose(evidence_pack={"evidence_ids": []}, menu={})

    def test_text_and_chinese_message_serialization(self):
        self.response("OK<|im_end|>")
        with patch("subprocess.run", side_effect=self.bridge):
            result = self.provider.sample(MESSAGES)
        self.assertEqual(result["text"], "OK")
        self.assertEqual(result["usage"]["total_tokens"], 5)
        self.tokenizer.apply_chat_template.assert_called_once_with(
            MESSAGES, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        self.tokenizer.encode.assert_called_once_with("合成提示<|im_end|>", add_special_tokens=False)
        params = self.sampling.sample.call_args.kwargs["sampling_params"]
        self.assertEqual(vars(params), dict(max_tokens=1024, seed=0, temperature=0.0,
                                            top_p=1.0, top_k=-1))

    def test_decision_json_with_terminal_marker(self):
        decision = {"decision": "KEEP", "preset_id": None, "evidence_ids": [],
                    "reason": "Synthetic budget is zero", "expected_gain": 0, "risk": "low"}
        self.response(json.dumps(decision) + "<|im_end|>")
        with patch("subprocess.run", side_effect=self.bridge):
            result = self.proposal()
        self.assertEqual(result["status"], "PROPOSED")
        self.assertEqual(result["proposal"], decision)

    def test_invalid_and_truncated_output_has_no_proposal(self):
        with patch("subprocess.run", side_effect=self.bridge):
            for text, reason, code in (
                    ("<|im_end|>", "stop", "PROVIDER_RESPONSE_INVALID"),
                    ("not json", "stop", "PROVIDER_RESPONSE_INVALID"),
                    ('{"decision":"TRAIN"}', "length", "JSON_TRUNCATED")):
                with self.subTest(code=code, text=text):
                    self.response(text, reason)
                    result = self.proposal()
                    self.assertEqual(result["reason_code"], code)
                    self.assertIsNone(result["proposal"])

    def test_template_type_error_is_local_and_stops_before_sampling(self):
        self.tokenizer.apply_chat_template.return_value = [1, 2]
        with patch("subprocess.run", side_effect=self.bridge):
            result = self.provider.sample(MESSAGES)
        self.assertEqual(result["error"]["code"], "TOKENIZER_UNAVAILABLE")
        self.assertEqual(result["error"]["stage"], "render_chat_template")
        self.assertEqual(self.provider.usage.http_attempts, 0)
        self.tokenizer.encode.assert_not_called()
        self.sampling.sample.assert_not_called()

    def test_subprocess_timeout_fails_closed(self):
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("python", 1)):
            result = self.proposal()
        self.assertEqual(result["reason_code"], "PROVIDER_TIMEOUT")
        self.assertIsNone(result["proposal"])
        self.assertEqual(self.provider.usage.calls, 1)

    def test_sdk_api_failure_is_sanitized_and_has_no_proposal(self):
        class ApiError(RuntimeError):
            status_code = 503

        sentinel = "synthetic-sensitive-value"
        self.sampling.sample.side_effect = ApiError(sentinel)
        with patch("subprocess.run", side_effect=self.bridge):
            result = self.proposal()
        self.assertIsNone(result["proposal"])
        self.assertEqual(result["reason_code"], "PROVIDER_UNAVAILABLE")
        self.assertEqual(result["error"]["http_status"], 503)
        self.assertEqual(result["error"]["stage"], "submit_sampling")
        self.assertTrue(result["error"]["frames"])
        self.assertNotIn(sentinel, json.dumps(result))
        self.assertNotIn(sentinel, (self.out / "native_provider_audit.jsonl").read_text(encoding="utf-8"))

    def test_invalid_bridge_envelope_does_not_record_stderr(self):
        completed = subprocess.CompletedProcess([], 1, "bad output", "synthetic-stderr-value")
        with patch("subprocess.run", return_value=completed):
            result = self.proposal()
        self.assertIsNone(result["proposal"])
        self.assertEqual(result["reason_code"], "PROVIDER_RESPONSE_INVALID")
        self.assertNotIn(completed.stderr, json.dumps(result))


if __name__ == "__main__":
    unittest.main()
