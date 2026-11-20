"""Check evidence-bound drift, strict thinking parsing and request-vs-receipt diagnostics."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

import numpy as np

from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
from contest_harness.round import ModelReceipt
from round_decision import receipt_diagnostic
from training_strategy import (
    DRIFT_TYPES, canonical_evidence_id, canonical_evidence_ids, evidence_catalog,
    feature_evidence, feature_histograms, previous_score, recommend_training, strategy_prompt,
    strategy_response, strategy_thinking,
)

VALID_ANSWER = {
    "drift_type": "INSUFFICIENT_EVIDENCE", "evidence_ids": ["support"], "action": "WAIT",
    "reason": "首轮没有可比公开投影",
    "comparisons": {"WAIT": "沿用父产物等待证据", "TRAIN": "暂不训练，先补证据"},
}


def write_validation(path):
    rows = []
    for index in range(8):
        rows.append({"id": f"v{index}", "inputs": {"sensor_a": float(index), "sensor_b": float(index % 3)},
                     "answer": "Alpha" if index % 2 else "Beta"})
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


class ThinkingEnvTest(unittest.TestCase):
    def setUp(self):
        self._missing = object()
        self._original = os.environ.get("CONTEST_STRATEGY_THINKING", self._missing)

    def tearDown(self):
        if self._original is self._missing:
            os.environ.pop("CONTEST_STRATEGY_THINKING", None)
        else:
            os.environ["CONTEST_STRATEGY_THINKING"] = self._original

    def set_env(self, value):
        os.environ.pop("CONTEST_STRATEGY_THINKING", None)
        if value is not None:
            os.environ["CONTEST_STRATEGY_THINKING"] = value

    def test_unset_defaults_to_zero_with_source(self):
        self.set_env(None)
        self.assertEqual(strategy_thinking(), (False, None, "default"))

    def test_explicit_values_are_recorded_with_source(self):
        self.set_env("0")
        self.assertEqual(strategy_thinking(), (False, "0", "env"))
        self.set_env("1")
        self.assertEqual(strategy_thinking(), (True, "1", "env"))

    def test_invalid_values_raise_instead_of_silently_disabling(self):
        for value in ("true", "2", "", " 1", "01", "yes"):
            with self.subTest(value=value):
                self.set_env(value)
                with self.assertRaises(ValueError):
                    strategy_thinking()


class StrategyRecommendationTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="zhixun-strategy-")
        self.tmp = Path(self._tmp.name)
        self._missing = object()
        self._original = os.environ.get("CONTEST_STRATEGY_THINKING", self._missing)
        os.environ.pop("CONTEST_STRATEGY_THINKING", None)
        validation = write_validation(self.tmp / "validation.jsonl")
        self.data = read_dataset(validation, "classification", ["Alpha", "Beta"])
        self.parent = Model("classification", self.data["paths"], ["Alpha", "Beta"],
                            self.data["x"], self.data["y"], hidden=2, seed=5)
        self.parent_path = self.tmp / "parent.npz"
        self.parent.save(self.parent_path)
        self.parent_sha = checkpoint_digest(self.parent_path)
        self.reply_content = json.dumps(VALID_ANSWER, ensure_ascii=False)
        self.finish_reason = "stop"
        self.round = FakeRound(validation, self.parent_sha, self)

    def tearDown(self):
        if self._original is self._missing:
            os.environ.pop("CONTEST_STRATEGY_THINKING", None)
        else:
            os.environ["CONTEST_STRATEGY_THINKING"] = self._original
        self._tmp.cleanup()

    def recommend(self):
        # The real receipt_diagnostic/metric code from round_decision is exercised;
        # only the model call itself is faked.
        return recommend_training(self.round, self.parent_path, None, 0.0003)

    def test_requested_parameters_are_separate_from_the_receipt(self):
        os.environ["CONTEST_STRATEGY_THINKING"] = "1"
        decision, snapshot, seed = self.recommend()
        sent = {"max_tokens": min(1024, 512), "temperature": 0, "enable_thinking": True}
        request = {**sent, "response_format": None}
        # The SDK request itself does not claim a response_format; the diagnostic
        # request record states explicitly that none was requested.
        self.assertEqual(self.round.calls, [sent])
        self.assertEqual(decision["request"], request)
        self.assertEqual(decision["receipt"]["sdk_requested"], request)
        self.assertEqual(decision["receipt"]["max_output_tokens_requested"], sent["max_tokens"])
        self.assertEqual(decision["receipt"]["receipt_status"], "VALID_ACTION")
        self.assertIs(decision["thinking_requested"], True)
        self.assertEqual(decision["thinking_env_raw"], "1")
        self.assertEqual(decision["thinking_source"], "env")
        self.assertEqual(decision["origin"], "model")
        self.assertEqual(decision["action"], "WAIT")
        self.assertNotIn("parsed_action", decision)
        self.assertEqual(decision["receipt"]["model_call_id"], "analysis-call")
        self.assertEqual(snapshot["validation_rows"], len(self.data["ids"]))
        self.assertEqual(seed, self.parent.meta["seed"])

    def test_default_env_requests_disabled_thinking(self):
        decision, _, _ = self.recommend()
        sent = {"max_tokens": 512, "temperature": 0, "enable_thinking": False}
        request = {**sent, "response_format": None}
        self.assertEqual(self.round.calls, [sent])
        self.assertEqual(decision["receipt"]["sdk_requested"], request)
        self.assertIs(decision["thinking_requested"], False)
        self.assertIsNone(decision["thinking_env_raw"])
        self.assertEqual(decision["thinking_source"], "default")

    def test_invalid_thinking_env_fails_before_any_model_call(self):
        os.environ["CONTEST_STRATEGY_THINKING"] = "on"
        with self.assertRaises(ValueError):
            recommend_training(self.round, self.parent_path, None, 0.0003)
        self.assertEqual(self.round.calls, [])

    def test_invalid_analysis_receipt_falls_back_to_wait(self):
        self.reply_content = None
        self.finish_reason = "length"
        decision, _, _ = self.recommend()
        self.assertEqual(decision["action"], "WAIT")
        self.assertEqual(decision["origin"], "rules_fallback")
        self.assertIn("output_truncated", decision["reason"])
        self.assertEqual(decision["drift_type"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(decision["receipt"]["receipt_status"], "TRUNCATED")
        self.assertNotIn("parsed_action", decision["receipt"])


class FakeRound:
    def __init__(self, validation_path, parent_sha, owner):
        self.dataset_key = "A"
        self.round_index = 1
        self.max_output_tokens = 512
        self.data = mock.Mock(validation_path=str(validation_path))
        self.parent = mock.Mock(checkpoint_sha256=parent_sha)
        self.calls = []
        self.messages = []
        self.owner = owner

    def model(self, messages, **options):
        self.calls.append(options)
        self.messages.append(messages)
        content = self.owner.reply_content
        response = {"choices": [{"message": {"role": "assistant", "content": content},
                                 "finish_reason": self.owner.finish_reason}],
                    "usage": {"completion_tokens": 8 if content else 512}}
        return ModelReceipt("analysis-call", response)


class StrategyTest(unittest.TestCase):
    def setUp(self):
        self.evidence = {"features": {}, "labels": {}, "support": {}}
        self.allowed = ["MIXED_SHIFT", "INSUFFICIENT_EVIDENCE"]
        self.answer = {"drift_type": "MIXED_SHIFT", "action": "TRAIN",
                       "evidence_ids": ["labels", "features"], "reason": "复核续训收益",
                       "comparisons": {"WAIT": "保持当前产物", "TRAIN": "用公开样本小步续训"}}

    def parse(self, **changes):
        return strategy_response(json.dumps({**self.answer, **changes}), self.evidence, self.allowed)

    def test_valid_decision_compares_wait_and_train(self):
        self.assertEqual(self.parse(), (self.answer, None))

    def test_drift_requires_supported_label_and_corresponding_signals(self):
        self.assertEqual(self.parse(drift_type="CONCEPT_DRIFT")[1], "unsupported_drift_or_strategy")
        self.assertEqual(self.parse(evidence_ids=["features", "support"])[1], "invalid_evidence_references")
        self.assertEqual(self.parse(evidence_ids=["labels", "features", "made_up"])[1], "invalid_evidence_references")

    def test_incomplete_or_duplicate_strategy_comparison_is_rejected(self):
        self.assertEqual(self.parse(comparisons={"TRAIN": "只提了训练"})[1], "strategy_comparison_required")
        duplicate = json.dumps(self.answer).replace('"comparisons": {', '"comparisons": {"WAIT": "x",')
        self.assertEqual(strategy_response(duplicate, self.evidence, self.allowed)[1], "action_schema_mismatch")

    def test_equal_means_can_have_large_shape_drift(self):
        previous = np.zeros((40, 1))
        current = np.tile([[-2.0], [2.0]], (20, 1))
        def snapshot(values):
            return {"feature_means": values.mean(axis=0), "validation_rows": len(values),
                    "feature_bin_counts": feature_histograms(values)}

        evidence = feature_evidence(["sensor"], snapshot(current), snapshot(previous), True)
        self.assertEqual(evidence["top_normalized_mean_change"], [["sensor", 0.0]])
        self.assertEqual(evidence["top_total_variation"], [["sensor", 1.0]])
        self.assertTrue(evidence["signal"])

    def test_performance_reference_must_match_new_parent(self):
        previous = {"parent_checkpoint_sha256": "sha256:old", "parent_metrics": {"rmse": 100},
                    "selected_checkpoint_sha256": "new", "selected_metrics": {"rmse": 75}}
        self.assertEqual(previous_score(previous, "sha256:new", "rmse"), (75, "previous_selected"))
        self.assertEqual(previous_score(previous, "sha256:old", "rmse"), (100, "previous_parent"))
        self.assertEqual(previous_score(previous, "sha256:unrelated", "rmse"), (None, None))


ROOT = Path(__file__).resolve().parents[2] / "outputs" / "experiments" / "r16-trial2-root-cause"
RECORDED_ROUND = ROOT / "evidence" / "acceptance-evidence" / "A" / "A-02-round.json"


def round_one_evidence():
    """The exact key shape public_evidence() returns before any prior round."""
    return {"support": {"validation_by_class": {"Alpha": 4, "Beta": 4}, "validation_rows": 8,
                        "current_parent_metrics": {"macro_f1": 0.5, "accuracy": 0.5}},
            "fit_coverage": {"class_counts": {"Alpha": 4, "Beta": 4}, "new_rows": 8,
                             "pool_fingerprint": "sha256:fixture"}}


def round_two_evidence():
    """The exact key shape public_evidence() returns once a prior round exists."""
    return {
        "support": {"validation_by_class": {"Alpha": 4, "Beta": 4}, "validation_rows": 8,
                    "current_parent_metrics": {"macro_f1": 0.5, "accuracy": 0.5}},
        "comparison": {"previous_round": 1, "identical_projection": False},
        "features": {"comparable_normalization": True, "signal": False, "mean_threshold": 0.5,
                     "top_normalized_mean_change": [["sensor_a", 0.1]],
                     "shape_threshold": 0.2, "top_total_variation": [["sensor_a", 0.05]]},
        "labels": {"signal": False, "marginal_shift": 0.0, "threshold": 0.1},
        "performance": {"comparable_parent": True, "primary": "macro_f1",
                        "previous_source": "previous_selected", "previous_score": 0.5,
                        "current_score": 0.49, "relative_deterioration": 0.02, "threshold": 0.05},
        "history": {"observations": [{"round": 1, "training_action": "WAIT"}],
                    "paired_counterfactual": False},
        "fit_coverage": {"class_counts": {"Alpha": 4, "Beta": 4}, "new_rows": 8,
                         "pool_fingerprint": "sha256:fixture"},
    }


NO_SHIFT_ROUND = {"allowed": ["INSUFFICIENT_EVIDENCE", "NO_CLEAR_SHIFT"]}


def answer_text(drift_type, evidence_ids, action="WAIT", reason="复核公开证据",
                comparisons=None):
    payload = {"drift_type": drift_type, "evidence_ids": evidence_ids, "action": action,
               "reason": reason,
               "comparisons": comparisons or {"WAIT": "保持父产物等待证据",
                                              "TRAIN": "用父检查点小步续训"}}
    return json.dumps(payload, ensure_ascii=False)


def strategy_answer(drift_type, evidence_ids, **changes):
    payload = json.loads(answer_text(drift_type, evidence_ids, **changes))
    return payload


def parse_reply(drift_type, evidence_ids, evidence, allowed, **changes):
    return strategy_response(answer_text(drift_type, evidence_ids, **changes), evidence, allowed)


class EvidenceCatalogTest(unittest.TestCase):
    """The catalogue must be generated from the evidence the validator will accept."""

    def test_available_ids_are_exactly_the_current_evidence_keys(self):
        evidence = round_two_evidence()
        catalog = evidence_catalog(evidence, NO_SHIFT_ROUND["allowed"])
        self.assertEqual(list(evidence), catalog["available_ids"])
        self.assertEqual(set(catalog["id_summaries"]), set(evidence))

    def test_required_ids_come_from_drift_types_and_only_for_allowed_types(self):
        catalog = evidence_catalog(round_two_evidence(), NO_SHIFT_ROUND["allowed"])
        self.assertEqual({"INSUFFICIENT_EVIDENCE": ["support"], "NO_CLEAR_SHIFT": ["comparison"]},
                         catalog["required_ids_by_drift_type"])
        # A drift type outside the allowed list is not advertised at all.
        self.assertNotIn("PERFORMANCE_DROP", catalog["required_ids_by_drift_type"])

    def test_catalogue_never_advertises_an_id_the_validator_rejects(self):
        for evidence, allowed in ((round_one_evidence(), ["INSUFFICIENT_EVIDENCE"]),
                                  (round_two_evidence(), NO_SHIFT_ROUND["allowed"]),
                                  (round_two_evidence(), ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT",
                                                          "FEATURE_SHIFT", "LABEL_SHIFT",
                                                          "PERFORMANCE_DROP"])):
            catalog = evidence_catalog(evidence, allowed)
            for drift, required in catalog["required_ids_by_drift_type"].items():
                self.assertTrue(set(required).issubset(catalog["available_ids"]))
                self.assertEqual(set(required), DRIFT_TYPES[drift])
            for example in catalog["valid_examples"]:
                self.assertTrue(set(example["evidence_ids"]).issubset(catalog["available_ids"]))

    def test_first_round_catalogue_lists_only_support(self):
        catalog = evidence_catalog(round_one_evidence(), ["INSUFFICIENT_EVIDENCE"])
        self.assertEqual(["support", "fit_coverage"], catalog["available_ids"])
        self.assertEqual({"INSUFFICIENT_EVIDENCE": ["support"]},
                         catalog["required_ids_by_drift_type"])

    def test_summaries_are_deterministic_and_bounded(self):
        evidence = round_two_evidence()
        first = evidence_catalog(evidence, NO_SHIFT_ROUND["allowed"])
        again = evidence_catalog(evidence, NO_SHIFT_ROUND["allowed"])
        self.assertEqual(first, again)
        for summary in first["id_summaries"].values():
            self.assertIsInstance(summary, str)
            self.assertLessEqual(len(summary), 240)


class EvidenceReferenceNormalizationTest(unittest.TestCase):
    """Only real, visible evidence blocks may satisfy the citation contract."""

    def test_nested_path_and_field_forms_map_to_the_block_they_belong_to(self):
        evidence = round_two_evidence()
        self.assertEqual("features", canonical_evidence_id("evidence.features", evidence))
        self.assertEqual("features", canonical_evidence_id("evidence['features']", evidence))
        self.assertEqual("features", canonical_evidence_id("features.signal", evidence))
        self.assertEqual("performance", canonical_evidence_id("relative_deterioration", evidence))
        self.assertEqual("comparison", canonical_evidence_id("previous_round", evidence))
        self.assertEqual("support", canonical_evidence_id("current_parent_metrics", evidence))
        self.assertEqual("support", canonical_evidence_id(" support ", evidence))
        self.assertEqual("support", canonical_evidence_id("SUPPORT", evidence))

    def test_ambiguous_or_unknown_field_names_are_rejected(self):
        evidence = round_two_evidence()
        # "signal" lives in both features and labels, so it proves nothing.
        self.assertIsNone(canonical_evidence_id("signal", evidence))
        for value in ("made_up", "round_2_experiment", "ev-1", "checkpoint_sha256",
                      "evidence", "support_validation_rows"):
            with self.subTest(value=value):
                self.assertIsNone(canonical_evidence_id(value, evidence))

    def test_nested_reply_is_accepted_end_to_end(self):
        evidence = round_two_evidence()
        answer, error = parse_reply("MIXED_SHIFT", ["evidence.features", "labels.signal"],
                                    evidence, ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"],
                                    action="TRAIN")
        self.assertIsNone(error)
        self.assertEqual(["features", "labels"], answer["evidence_ids"])

    def test_mandatory_evidence_id_is_still_enforced(self):
        evidence = round_two_evidence()
        # R16 root cause: these ids are all real keys, but NO_CLEAR_SHIFT requires "comparison".
        answer, error = parse_reply("NO_CLEAR_SHIFT",
                                    ["support", "features", "labels", "performance"],
                                    evidence, NO_SHIFT_ROUND["allowed"])
        self.assertEqual("invalid_evidence_references", error)
        self.assertIsNone(answer)
        answer, error = parse_reply("NO_CLEAR_SHIFT",
                                    ["comparison", "features", "labels", "performance"],
                                    evidence, NO_SHIFT_ROUND["allowed"])
        self.assertIsNone(error)
        self.assertEqual("NO_CLEAR_SHIFT", answer["drift_type"])

    def test_future_evidence_is_rejected_in_the_first_round(self):
        evidence = round_one_evidence()
        answer, error = parse_reply("INSUFFICIENT_EVIDENCE", ["support", "comparison"],
                                    evidence, ["INSUFFICIENT_EVIDENCE"])
        self.assertEqual("invalid_evidence_references", error)
        self.assertIsNone(answer)

    def test_duplicate_citations_are_deduplicated_in_order(self):
        evidence = round_two_evidence()
        answer, error = parse_reply("MIXED_SHIFT", ["labels", "features", "labels"],
                                    evidence, ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"])
        self.assertIsNone(error)
        self.assertEqual(["labels", "features"], answer["evidence_ids"])

    def test_more_than_four_real_citations_are_trimmed_keeping_the_mandatory_ones(self):
        evidence = round_two_evidence()
        answer, error = parse_reply("MIXED_SHIFT",
                                    ["support", "comparison", "features", "labels", "performance"],
                                    evidence, ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"])
        self.assertIsNone(error)
        self.assertEqual(4, len(answer["evidence_ids"]))
        self.assertTrue({"features", "labels"}.issubset(answer["evidence_ids"]))

    def test_upper_case_and_whitespace_are_normalized(self):
        evidence = round_two_evidence()
        answer, error = parse_reply(" mixed_shift ", ["FEATURES ", " labels"],
                                    evidence, ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"],
                                    action="train")
        self.assertIsNone(error)
        self.assertEqual("MIXED_SHIFT", answer["drift_type"])
        self.assertEqual("TRAIN", answer["action"])

    def test_illegal_action_and_unknown_drift_still_fail(self):
        evidence = round_two_evidence()
        self.assertEqual("unsupported_drift_or_strategy",
                         parse_reply("MIXED_SHIFT", ["features", "labels"], evidence,
                                     ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"],
                                     action="PROMOTE")[1])
        self.assertEqual("unsupported_drift_or_strategy",
                         parse_reply("CONCEPT_DRIFT", ["features", "labels"], evidence,
                                     ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"])[1])
        self.assertEqual("strategy_comparison_required",
                         parse_reply("MIXED_SHIFT", ["features", "labels"], evidence,
                                     ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"],
                                     comparisons={"WAIT": "x"})[1])

    def test_empty_or_non_text_ids_are_rejected(self):
        evidence = round_two_evidence()
        for ids in ([], "features", [1], [None]):
            with self.subTest(ids=ids):
                self.assertEqual("invalid_evidence_references",
                                 parse_reply("MIXED_SHIFT", ids, evidence,
                                             ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"])[1])

    def test_overlong_content_is_still_truncated_before_parsing(self):
        evidence = round_two_evidence()
        long_reason = "证" * 2048
        self.assertEqual("content_too_long",
                         parse_reply("MIXED_SHIFT", ["features", "labels"], evidence,
                                     ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"],
                                     reason=long_reason)[1])
        # A reason above the 160 character contract is a different failure channel.
        self.assertEqual("invalid_strategy_reason",
                         parse_reply("MIXED_SHIFT", ["features", "labels"], evidence,
                                     ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"],
                                     reason="证" * 161)[1])

    def test_extra_answer_field_still_fails_the_exact_schema(self):
        evidence = round_two_evidence()
        payload = strategy_answer("MIXED_SHIFT", ["features", "labels"])
        payload["confidence"] = 0.9
        self.assertEqual("strategy_schema_mismatch",
                         strategy_response(json.dumps(payload, ensure_ascii=False), evidence,
                                           ["INSUFFICIENT_EVIDENCE", "MIXED_SHIFT"])[1])


class EvidencePromptContractTest(unittest.TestCase):
    """The model must be told the legal ids, the mandatory ids and the caps."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="zhixun-prompt-")
        self.tmp = Path(self._tmp.name)
        self._missing = object()
        self._original = os.environ.get("CONTEST_STRATEGY_THINKING", self._missing)
        os.environ.pop("CONTEST_STRATEGY_THINKING", None)
        validation = write_validation(self.tmp / "validation.jsonl")
        self.data = read_dataset(validation, "classification", ["Alpha", "Beta"])
        self.parent = Model("classification", self.data["paths"], ["Alpha", "Beta"],
                            self.data["x"], self.data["y"], hidden=2, seed=5)
        self.parent_path = self.tmp / "parent.npz"
        self.parent.save(self.parent_path)
        self.reply_content = json.dumps(VALID_ANSWER, ensure_ascii=False)
        self.finish_reason = "stop"
        self.round = FakeRound(validation, checkpoint_digest(self.parent_path), self)

    def tearDown(self):
        if self._original is self._missing:
            os.environ.pop("CONTEST_STRATEGY_THINKING", None)
        else:
            os.environ["CONTEST_STRATEGY_THINKING"] = self._original
        self._tmp.cleanup()

    def recommend(self):
        return recommend_training(self.round, self.parent_path, None, 0.0003)

    def prompt(self):
        self.recommend()
        return self.round.messages[0][0]["content"]

    def prompt_payload(self, prompt):
        body = prompt.split("\n")[-1]
        return json.loads(body)

    def test_prompt_lists_the_exact_legal_ids_for_this_round(self):
        prompt = self.prompt()
        payload = self.prompt_payload(prompt)
        catalog = payload["evidence_catalog"]
        self.assertEqual(list(payload["evidence"]), catalog["available_ids"])
        self.assertEqual(["support"], catalog["available_ids"])
        self.assertIn('"support"', prompt)
        self.assertIn("1 到 4 个", prompt)
        self.assertIn("不得重复", prompt)
        self.assertIn("required_ids_by_drift_type", prompt)
        self.assertEqual({"INSUFFICIENT_EVIDENCE": ["support"]},
                         catalog["required_ids_by_drift_type"])
        self.assertIn("五个字段", prompt)
        self.assertIn("不要引用嵌套路径", prompt)

    def test_prompt_requires_the_drift_specific_evidence(self):
        evidence = round_two_evidence()
        catalog = evidence_catalog(evidence, NO_SHIFT_ROUND["allowed"])
        payload = {"dataset": "A", "round": 2, "evidence": evidence,
                   "allowed_drift_types": NO_SHIFT_ROUND["allowed"],
                   "evidence_catalog": catalog, "strategies": {}}
        prompt = strategy_prompt(payload)
        self.assertIn("NO_CLEAR_SHIFT", prompt)
        self.assertIn("comparison", prompt)
        self.assertIn('"comparison"', json.dumps(catalog["required_ids_by_drift_type"]))
        self.assertEqual(
            {"INSUFFICIENT_EVIDENCE": ["support"], "NO_CLEAR_SHIFT": ["comparison"]},
            catalog["required_ids_by_drift_type"])

    def test_nested_reply_is_used_end_to_end_instead_of_falling_back(self):
        self.reply_content = json.dumps({
            "drift_type": "INSUFFICIENT_EVIDENCE", "evidence_ids": ["evidence.support"],
            "action": "WAIT", "reason": "首轮没有可比公开投影",
            "comparisons": {"WAIT": "沿用父产物等待证据", "TRAIN": "暂不训练，先补证据"}},
            ensure_ascii=False)
        decision, _, _ = self.recommend()
        self.assertEqual("model", decision["origin"])
        self.assertEqual(["support"], decision["evidence_ids"])
        self.assertEqual("VALID_ACTION", decision["receipt"]["receipt_status"])
        self.assertIsNone(decision["receipt"]["parse_error"])

    def test_unknown_id_in_a_real_receipt_falls_back_to_wait(self):
        self.reply_content = json.dumps({
            "drift_type": "INSUFFICIENT_EVIDENCE", "evidence_ids": ["comparison"],
            "action": "TRAIN", "reason": "引用尚不存在的对比证据",
            "comparisons": {"WAIT": "沿用父产物", "TRAIN": "小步续训"}}, ensure_ascii=False)
        decision, _, _ = self.recommend()
        self.assertEqual("rules_fallback", decision["origin"])
        self.assertEqual("WAIT", decision["action"])
        self.assertEqual("INVALID_CONTENT", decision["receipt"]["receipt_status"])
        self.assertEqual("invalid_evidence_references", decision["receipt"]["parse_error"])
        self.assertIn("invalid_evidence_references", decision["reason"])


class RecordedReceiptReplayTest(unittest.TestCase):
    """Replay the preserved pre-submission host-stub receipts through the parser.

    The official trial report kept only aggregated reasons, so the real Qwen
    visible outputs of the 26 failed rounds are not archived (EVIDENCE_MISSING
    for a true Gateway replay).  The pre-submission acceptance rounds do preserve
    the exact evidence dict, the receipt diagnostic and the visible content, and
    they are replayed here as the best available real-fixture evidence.
    """

    def setUp(self):
        if not RECORDED_ROUND.is_file():
            self.skipTest("EVIDENCE_MISSING: %s not archived" % RECORDED_ROUND)

    def load_record(self):
        return json.loads(RECORDED_ROUND.read_text(encoding="utf-8"))

    def reconstruct_allowed(self, evidence):
        allowed = ["INSUFFICIENT_EVIDENCE"]
        if "comparison" not in evidence:
            return allowed
        feature = bool((evidence.get("features") or {}).get("signal"))
        label = bool((evidence.get("labels") or {}).get("signal"))
        deterioration = (evidence.get("performance") or {}).get("relative_deterioration")
        if feature and label:
            allowed.append("MIXED_SHIFT")
        if feature:
            allowed.append("FEATURE_SHIFT")
        if label:
            allowed.append("LABEL_SHIFT")
        if isinstance(deterioration, (int, float)) and deterioration >= 0.05:
            allowed.append("PERFORMANCE_DROP")
        if len(allowed) == 1:
            allowed.append("NO_CLEAR_SHIFT")
        return allowed

    def test_recorded_receipt_parses_to_the_archived_decision(self):
        record = self.load_record()
        decision = record["training_decision"]
        receipt = decision["receipt"]
        self.assertEqual("stop", receipt["finish_reason"])
        content = receipt["visible_output_preview"]
        self.assertIsNotNone(content)
        self.assertFalse(receipt["visible_output_preview_truncated"])
        evidence = decision["evidence"]
        self.assertEqual({"support", "comparison", "features", "labels", "performance",
                          "history", "fit_coverage"}, set(evidence))
        allowed = self.reconstruct_allowed(evidence)
        self.assertIn(decision["drift_type"], allowed)
        response = {"choices": [{"message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 8}}
        diagnostic = receipt_diagnostic(
            ModelReceipt("replay-call", response), 512,
            parser=lambda text: strategy_response(text, evidence, allowed))
        self.assertEqual("VALID_ACTION", diagnostic["receipt_status"])
        self.assertIsNone(diagnostic["parse_error"])
        self.assertEqual(decision["drift_type"], diagnostic["parsed_action"]["drift_type"])
        self.assertEqual(decision["evidence_ids"], diagnostic["parsed_action"]["evidence_ids"])

    def test_recorded_receipt_with_unknown_id_is_rejected(self):
        record = self.load_record()
        decision = record["training_decision"]
        evidence = decision["evidence"]
        allowed = self.reconstruct_allowed(evidence)
        content = json.dumps({
            "drift_type": decision["drift_type"],
            "evidence_ids": [decision["evidence_ids"][0], "round_8_experiment"],
            "action": "TRAIN", "reason": "引用历史实验编号",
            "comparisons": {"WAIT": "保留父模型", "TRAIN": "小步续训"}}, ensure_ascii=False)
        response = {"choices": [{"message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop"}], "usage": {"completion_tokens": 8}}
        diagnostic = receipt_diagnostic(
            ModelReceipt("replay-call", response), 512,
            parser=lambda text: strategy_response(text, evidence, allowed))
        self.assertEqual("INVALID_CONTENT", diagnostic["receipt_status"])
        self.assertEqual("invalid_evidence_references", diagnostic["parse_error"])


if __name__ == "__main__":
    unittest.main()
