"""Lineage evidence: continuation, optimizer continuity, inheritance and rollback identity.

These tests build tiny real ``baselines.model.Model`` checkpoints in a temporary
directory. No docker, no platform, no network.
"""
import json
from pathlib import Path
import sys
import tempfile
import unittest

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT)]

import numpy as np

from baselines.model import Model, checkpoint_digest
import lineage


def tiny_model(*, seed=7, steps=0, hidden=3):
    """Small two-feature classifier; optionally continue a fixed number of steps."""
    rng = np.random.default_rng(20261118)
    x = rng.normal(size=(16, 2))
    y = np.asarray([0, 1] * 8, dtype=np.int64)
    paths = ['[["key","sensor_a"]]', '[["key","sensor_b"]]']
    model = Model("classification", paths, ["Alpha", "Beta"], x, y,
                  hidden=hidden, seed=seed, learning_rate=0.003, batch_size=8)
    if steps:
        model.fit(x, y, 1)
    return model, x, y


class TempCheckpointMixin:
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="zhixun-lineage-")
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def save(self, name, model):
        path = self.tmp / name
        model.save(path)
        return path


class DigestTests(unittest.TestCase):
    def test_sha256_bytes_is_bare_hex(self):
        self.assertEqual(
            lineage.sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        )
        self.assertEqual(lineage.sha256_bytes(b""), lineage.sha256_bytes(bytearray()))
        self.assertNotIn("sha256:", lineage.sha256_bytes(b"abc"))
        with self.assertRaises(TypeError):
            lineage.sha256_bytes("abc")

    def test_bare_sha256_normalizes_or_rejects(self):
        digest = "a" * 64
        self.assertEqual(lineage.bare_sha256(digest), digest)
        self.assertEqual(lineage.bare_sha256("sha256:" + digest.upper()), digest)
        for value in (None, "", "sha256:", "abc", "g" * 64, 7, b"x" * 64):
            with self.subTest(value=value):
                self.assertIsNone(lineage.bare_sha256(value))


class IdentityTests(TempCheckpointMixin, unittest.TestCase):
    def test_model_identity_fields_and_schema_stability(self):
        model, _, _ = tiny_model(steps=1)
        identity = lineage.model_identity(model)
        self.assertEqual(identity["task"], "classification")
        self.assertIsNone(identity["profile"])
        self.assertEqual(identity["steps"], model.meta["steps"])
        self.assertEqual(identity["hidden"], 3)
        self.assertEqual(identity["seed"], 7)
        self.assertEqual(identity["parameter_count"], model.meta["parameter_count"])
        self.assertEqual(identity["classes"], ["Alpha", "Beta"])
        self.assertEqual(len(identity["feature_schema_sha256"]), 64)
        path = self.save("identity.npz", model)
        self.assertEqual(lineage.model_identity(Model.load(path)), identity)

    def test_optimizer_digest_is_stable_and_tracks_one_more_step(self):
        model, x, y = tiny_model(steps=1)
        first = lineage.optimizer_sha256(model)
        self.assertEqual(first, lineage.optimizer_sha256(model))
        path = self.save("first.npz", model)
        loaded = Model.load(path)
        self.assertEqual(lineage.optimizer_sha256(loaded), first)
        loaded.fit(x, y, 1)
        self.assertNotEqual(lineage.optimizer_sha256(loaded), first)
        self.assertGreater(loaded.meta["steps"], model.meta["steps"])

    def test_same_weights_with_different_step_counter_have_different_digest(self):
        model, _, _ = tiny_model(steps=0)
        reference = lineage.optimizer_sha256(model)
        model.meta["steps"] = model.meta["steps"] + 1
        self.assertNotEqual(lineage.optimizer_sha256(model), reference)

    def test_optimizer_digest_rejects_missing_step_counter(self):
        model, _, _ = tiny_model()
        model.meta["steps"] = "zero"
        with self.assertRaises(ValueError):
            lineage.optimizer_sha256(model)


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.parent_sha = "1" * 64
        self.candidate_sha = "2" * 64
        self.report = {"parent_checkpoint_sha256": "sha256:" + self.parent_sha,
                       "checkpoint_sha256": "sha256:" + self.candidate_sha,
                       "initial_steps": 10, "final_steps": 12}

    def check(self, **changes):
        return lineage.continuation_check({**self.report, **changes},
                                          self.parent_sha, self.candidate_sha)

    def test_complete_continuation_passes(self):
        self.assertEqual(self.check(), (True, None))

    def test_failure_reason_codes(self):
        cases = {
            "parent_digest_mismatch": [
                {"parent_checkpoint_sha256": "sha256:" + "3" * 64},
                {"parent_checkpoint_sha256": None},
            ],
            "candidate_digest_mismatch": [
                {"checkpoint_sha256": "sha256:" + "4" * 64},
                {"checkpoint_sha256": "not-a-digest"},
            ],
            "steps_not_increasing": [
                {"final_steps": 10},
                {"final_steps": 9},
                {"initial_steps": "10"},
                {"final_steps": None},
            ],
        }
        for reason, changes_list in cases.items():
            for changes in changes_list:
                with self.subTest(reason=reason, changes=changes):
                    self.assertEqual(self.check(**changes), (False, reason))

    def test_candidate_equal_to_parent_is_rejected(self):
        report = {"parent_checkpoint_sha256": "sha256:" + self.parent_sha,
                  "checkpoint_sha256": "sha256:" + self.parent_sha,
                  "initial_steps": 10, "final_steps": 12}
        self.assertEqual(
            lineage.continuation_check(report, self.parent_sha, self.parent_sha),
            (False, "candidate_equals_parent"),
        )
        self.assertEqual(lineage.continuation_check(None, self.parent_sha, self.candidate_sha),
                         (False, "parent_digest_mismatch"))


class RecordMaterialTests(TempCheckpointMixin, unittest.TestCase):
    def test_prior_decisions_filters_dataset_and_round(self):
        state = self.tmp / "state"
        for dataset, round_index in [("A", 1), ("A", 2), ("A", 4), ("B", 1)]:
            record = state / f"{dataset}-r{round_index:02d}"
            record.mkdir(parents=True)
            (record / "decision.json").write_text(
                json.dumps({"round": round_index, "dataset": dataset, "marker": f"{dataset}{round_index}"}),
                encoding="utf-8",
            )
        records = lineage.prior_decisions(state, "A", 4)
        self.assertEqual([record["round"] for record in records], [1, 2])
        self.assertEqual([record["marker"] for record in records], ["A1", "A2"])
        self.assertEqual(len(lineage.prior_decisions(state, "B", 2)), 1)
        self.assertEqual(lineage.prior_decisions(state, "A", 1), [])
        self.assertEqual(lineage.prior_decisions(self.tmp / "missing", "A", 2), [])
        with self.assertRaises(ValueError):
            lineage.prior_decisions(state, "../A", 2)

    def test_record_without_round_gets_directory_round(self):
        state = self.tmp / "state"
        record = state / "A-r03"
        record.mkdir(parents=True)
        (record / "decision.json").write_text(json.dumps({"marker": 1}), encoding="utf-8")
        self.assertEqual([item["round"] for item in lineage.prior_decisions(state, "A", 5)], [3])

    def test_prior_decisions_rejects_corrupt_record(self):
        state = self.tmp / "state"
        record = state / "A-r01"
        record.mkdir(parents=True)
        (record / "decision.json").write_text("{not json", encoding="utf-8")
        with self.assertRaises(ValueError):
            lineage.prior_decisions(state, "A", 2)

    def test_expected_next_parent_reads_new_and_legacy_records(self):
        target = {"artifact_id": "candidate-1", "checkpoint_sha256": "sha256:" + "a" * 64,
                  "steps": 12, "optimizer_sha256": "sha256:" + "b" * 64}
        new_record = {"round": 1, "lineage": {"expected_next_parent": target}}
        self.assertEqual(lineage.expected_next_parent(new_record),
                         {**target, "checkpoint_sha256": "a" * 64,
                          "optimizer_sha256": "b" * 64})
        legacy_promote = {"round": 1, "selected_artifact_id": "candidate-1",
                          "candidate_artifact_id": "candidate-1",
                          "checkpoint_sha256": "c" * 64, "final_steps": 9,
                          "parent_artifact_id": "parent-1", "parent_checkpoint_sha256": "d" * 64}
        self.assertEqual(lineage.expected_next_parent(legacy_promote),
                         {"artifact_id": "candidate-1", "checkpoint_sha256": "c" * 64,
                          "steps": 9, "optimizer_sha256": None})
        legacy_keep = {"selected_artifact_id": "parent-1", "candidate_artifact_id": "candidate-1",
                       "parent_checkpoint_sha256": "d" * 64, "initial_steps": 4,
                       "checkpoint_sha256": "c" * 64, "final_steps": 9}
        self.assertEqual(lineage.expected_next_parent(legacy_keep),
                         {"artifact_id": "parent-1", "checkpoint_sha256": "d" * 64,
                          "steps": 4, "optimizer_sha256": None})

    def test_expected_next_parent_incomplete_records_return_empty(self):
        cases = [
            {},
            {"lineage": {}},
            {"lineage": {"expected_next_parent": {"artifact_id": "candidate-1",
                                                  "checkpoint_sha256": "a" * 64}}},
            {"selected_artifact_id": "candidate-1", "candidate_artifact_id": "candidate-1",
             "checkpoint_sha256": "a" * 64},
            {"selected_artifact_id": "parent-1", "parent_checkpoint_sha256": "d" * 64},
            {"selected_artifact_id": None},
        ]
        for record in cases:
            with self.subTest(record=record):
                self.assertEqual(lineage.expected_next_parent(record), {})


class InheritanceTests(TempCheckpointMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.model, _, _ = tiny_model(steps=1)
        self.path = self.save("parent.npz", self.model)
        self.sha = checkpoint_digest(self.path).removeprefix("sha256:")
        self.optimizer = lineage.optimizer_sha256(self.model)
        self.identity = {"artifact_id": "candidate-1", "checkpoint_sha256": self.sha,
                         "steps": self.model.meta["steps"], "optimizer_sha256": self.optimizer}
        self.record = {"round": 1, "lineage": {"expected_next_parent": self.identity}}

    def verify(self, records=None, **changes):
        arguments = {"parent_artifact_id": "candidate-1", "parent_sha": self.sha,
                     "parent_steps": self.model.meta["steps"],
                     "parent_optimizer_sha256": self.optimizer, **changes}
        return lineage.verify_inheritance(records if records is not None else [self.record],
                                          **arguments)

    def test_complete_new_record_matches(self):
        result = self.verify()
        self.assertEqual(result["format"], lineage.FORMAT)
        self.assertEqual(result["status"], lineage.MATCH)
        self.assertIsNone(result["reason"])
        self.assertEqual(result["prior_round"], 1)
        self.assertTrue(result["optimizer_verified"])
        self.assertTrue(result["artifact_id_matches"])
        self.assertEqual(result["observed"]["steps"], self.model.meta["steps"])

    def test_no_prior_record_is_unverified_not_match(self):
        result = self.verify(records=[])
        self.assertEqual(result["status"], lineage.UNVERIFIED_NO_PRIOR_RECORD)
        self.assertEqual(result["expected"], {})
        self.assertEqual(result["prior_round"], None)

    def test_incomplete_record_is_unverified(self):
        result = self.verify(records=[{"round": 1, "lineage": {}}])
        self.assertEqual(result["status"], lineage.UNVERIFIED_RECORD_INCOMPLETE)
        self.assertEqual(result["reason"], "prior_expected_next_parent_incomplete")

    def test_digest_mismatch(self):
        result = self.verify(parent_sha="f" * 64)
        self.assertEqual(result["status"], lineage.MISMATCH_SHA)
        self.assertIn(result["status"], lineage.MISMATCH_STATUSES)

    def test_steps_mismatch(self):
        result = self.verify(parent_steps=self.model.meta["steps"] + 1)
        self.assertEqual(result["status"], lineage.MISMATCH_STEPS)

    def test_optimizer_mismatch_only_when_recorded(self):
        result = self.verify(parent_optimizer_sha256="f" * 64)
        self.assertEqual(result["status"], lineage.MISMATCH_OPTIMIZER)
        legacy = {"round": 1, "selected_artifact_id": "candidate-1",
                  "candidate_artifact_id": "candidate-1", "checkpoint_sha256": self.sha,
                  "final_steps": self.model.meta["steps"]}
        result = self.verify(records=[legacy])
        self.assertEqual(result["status"], lineage.MATCH)
        self.assertFalse(result["optimizer_verified"])
        self.assertEqual(result["reason"], "optimizer_digest_not_recorded")

    def test_artifact_id_is_recorded_but_does_not_veto(self):
        result = self.verify(parent_artifact_id="host-renamed-artifact")
        self.assertEqual(result["status"], lineage.MATCH)
        self.assertFalse(result["artifact_id_matches"])

    def test_older_record_is_ignored_in_favour_of_latest(self):
        older = {"round": 1, "lineage": {"expected_next_parent": {**self.identity,
                                                                 "checkpoint_sha256": "e" * 64}}}
        result = self.verify(records=[older, self.record])
        self.assertEqual(result["status"], lineage.MATCH)
        self.assertEqual(result["prior_round"], 1)


class PredecessorTests(TempCheckpointMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.parent_model, _, _ = tiny_model(steps=0)
        self.model, _, _ = tiny_model(steps=1)
        self.path = self.save("restored.npz", self.model)
        self.sha = checkpoint_digest(self.path).removeprefix("sha256:")
        self.optimizer = lineage.optimizer_sha256(self.model)

    def promotion(self, parent):
        return {"round": 2, "selected_artifact_id": "candidate-2",
                "candidate_artifact_id": "candidate-2",
                "lineage": {"parent": parent}}

    def test_match_against_recorded_original_parent(self):
        record = self.promotion({"artifact_id": "parent-1", "checkpoint_sha256": self.sha,
                                 "steps": self.model.meta["steps"],
                                 "optimizer_sha256": self.optimizer})
        result = lineage.verify_predecessor(self.model, record, artifact_id="parent-1",
                                            checkpoint_sha256="sha256:" + self.sha)
        self.assertEqual(result["status"], lineage.MATCH)
        self.assertTrue(result["artifact_id_matches"])
        self.assertTrue(result["optimizer_verified"])

    def test_legacy_record_without_optimizer_stays_honest(self):
        record = {"parent_artifact_id": "parent-1", "parent_checkpoint_sha256": "sha256:" + self.sha,
                  "initial_steps": self.model.meta["steps"], "round": 2}
        result = lineage.verify_predecessor(self.model, record, artifact_id="parent-1",
                                            checkpoint_sha256=self.sha)
        self.assertEqual(result["status"], lineage.MATCH)
        self.assertFalse(result["optimizer_verified"])

    def test_mismatches(self):
        record = self.promotion({"artifact_id": "parent-1", "checkpoint_sha256": self.sha,
                                 "steps": self.model.meta["steps"] + 1,
                                 "optimizer_sha256": self.optimizer})
        self.assertEqual(
            lineage.verify_predecessor(self.model, record, checkpoint_sha256=self.sha)["status"],
            lineage.MISMATCH_STEPS,
        )
        record["lineage"]["parent"]["steps"] = self.model.meta["steps"]
        record["lineage"]["parent"]["optimizer_sha256"] = "f" * 64
        self.assertEqual(
            lineage.verify_predecessor(self.model, record, checkpoint_sha256=self.sha)["status"],
            lineage.MISMATCH_OPTIMIZER,
        )
        self.assertEqual(
            lineage.verify_predecessor(self.model, record, checkpoint_sha256="e" * 64)["status"],
            lineage.MISMATCH_SHA,
        )

    def test_unverified_cases_and_missing_observation(self):
        self.assertEqual(lineage.verify_predecessor(self.model, {})["status"],
                         lineage.UNVERIFIED_NO_PRIOR_RECORD)
        self.assertEqual(lineage.verify_predecessor(self.model, {"round": 2})["status"],
                         lineage.UNVERIFIED_RECORD_INCOMPLETE)
        record = self.promotion({"artifact_id": "parent-1", "checkpoint_sha256": self.sha,
                                 "steps": self.model.meta["steps"],
                                 "optimizer_sha256": self.optimizer})
        result = lineage.verify_predecessor(self.model, record)
        self.assertEqual(result["status"], lineage.UNVERIFIED_RECORD_INCOMPLETE)
        self.assertEqual(result["reason"], "observed_checkpoint_sha256_missing")


class SelectionTests(TempCheckpointMixin, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.parent_model, _, _ = tiny_model(steps=1)
        self.candidate_model, _, _ = tiny_model(steps=2)
        self.parent_sha = checkpoint_digest(self.save("parent.npz", self.parent_model)).removeprefix("sha256:")
        self.candidate_sha = checkpoint_digest(self.save("candidate.npz",
                                                        self.candidate_model)).removeprefix("sha256:")
        self.parent_block = {"artifact_id": "parent-1", "checkpoint_sha256": self.parent_sha,
                             "steps": self.parent_model.meta["steps"],
                             "optimizer_sha256": lineage.optimizer_sha256(self.parent_model)}
        self.candidate_block = {"artifact_id": "candidate-1", "checkpoint_sha256": self.candidate_sha,
                                "steps": self.candidate_model.meta["steps"],
                                "optimizer_sha256": lineage.optimizer_sha256(self.candidate_model)}
        self.rollback = {"eligible": True, "artifact_id": "rollback-1",
                         "checkpoint_sha256": self.parent_sha,
                         "steps": self.parent_model.meta["steps"],
                         "optimizer_sha256": lineage.optimizer_sha256(self.parent_model)}

    def select(self, selected_id):
        return lineage.selected_lineage(
            selected_id=selected_id, parent_id="parent-1", parent_identity=self.parent_block,
            candidate_id="candidate-1", candidate_identity=self.candidate_block,
            rollback=self.rollback,
        )

    def test_source_is_resolved_from_actual_selection(self):
        parent = self.select("parent-1")
        self.assertEqual(parent["source"], "parent")
        self.assertEqual(parent["selected_artifact_id"], "parent-1")
        self.assertEqual(parent["selected_checkpoint_sha256"], self.parent_sha)
        self.assertEqual(parent["selected_steps"], self.parent_model.meta["steps"])
        self.assertEqual(parent["selected_optimizer_sha256"],
                         lineage.optimizer_sha256(self.parent_model))
        candidate = self.select("candidate-1")
        self.assertEqual(candidate["source"], "candidate")
        self.assertEqual(candidate["selected_checkpoint_sha256"], self.candidate_sha)
        rollback = self.select("rollback-1")
        self.assertEqual(rollback["source"], "rollback")
        self.assertEqual(rollback["selected_steps"], self.parent_model.meta["steps"])

    def test_unknown_selection_is_an_error(self):
        with self.assertRaises(ValueError):
            self.select("artifact-from-nowhere")

    def test_expected_next_parent_block_closes_the_loop(self):
        selected = self.select("candidate-1")
        block = lineage.expected_next_parent_block(selected)
        self.assertEqual(block, self.candidate_block)
        # The block written this round must verify against the next round's parent.
        record = {"round": 1, "lineage": {"expected_next_parent": block}}
        result = lineage.verify_inheritance(
            [record], parent_artifact_id="candidate-1",
            parent_sha=self.candidate_sha, parent_steps=self.candidate_model.meta["steps"],
            parent_optimizer_sha256=lineage.optimizer_sha256(self.candidate_model),
        )
        self.assertEqual(result["status"], lineage.MATCH)

        parent_block = lineage.expected_next_parent_block(self.select("parent-1"))
        record = {"round": 2, "lineage": {"expected_next_parent": parent_block}}
        result = lineage.verify_inheritance(
            [record], parent_artifact_id="parent-1", parent_sha=self.parent_sha,
            parent_steps=self.parent_model.meta["steps"],
            parent_optimizer_sha256=lineage.optimizer_sha256(self.parent_model),
        )
        self.assertEqual(result["status"], lineage.MATCH)

    def test_compact_identity_keeps_only_machine_fields(self):
        selected = self.select("candidate-1")
        block = lineage.expected_next_parent_block(selected)
        self.assertEqual(lineage.compact_identity({**block, "identity": {"x": 1}}), block)
        self.assertEqual(lineage.inheritance_summary({
            "status": lineage.MATCH, "reason": None, "prior_round": 1,
            "artifact_id_matches": True, "expected": block, "observed": block,
            "optimizer_verified": True, "extra": "not-kept",
        })["status"], lineage.MATCH)
        self.assertNotIn("extra", lineage.inheritance_summary({
            "status": lineage.MATCH, "reason": None, "prior_round": 1,
            "artifact_id_matches": True, "expected": block, "observed": block,
            "extra": "not-kept",
        }))


if __name__ == "__main__":
    unittest.main()
