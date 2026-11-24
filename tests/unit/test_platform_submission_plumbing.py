"""Plumbing checks for contest_submission: lineage blocks, ACK separation, policy echo.

The host is a local fake round object (no docker, no network, no real Gateway).
Training, checkpoint saving and lineage digests are the real NumPy code paths.
"""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

import numpy as np

import contest_submission
import r17_budget
import trial2_policy
from baselines.data import read_dataset
from baselines.model import Model
from contest_harness.errors import HarnessError
from contest_harness.round import ModelReceipt
import lineage

CLASSES = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]


def write_dataset(path, count, offset):
    rows = []
    for index in range(count):
        rows.append({"id": f"{path.stem}-{offset + index}",
                     "inputs": {"sensor_a": float(index) / 3.0,
                                "sensor_b": float((index * 7) % 11) / 5.0},
                     "answer": CLASSES[(offset + index) % len(CLASSES)]})
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")
    return path


class FakeData:
    def __init__(self, train_path, validation_path):
        self.train_path = str(train_path)
        self.validation_path = str(validation_path)


class FakeParent:
    def __init__(self, artifact_id, path):
        self.artifact_id = artifact_id
        self._path = Path(path)
        self.checkpoint_sha256 = "sha256:" + hashlib.sha256(self._path.read_bytes()).hexdigest()
        self.descriptor = {"checkpoint_paths": ["checkpoint.npz"]}

    def path(self, relative):
        if relative != "checkpoint.npz":
            raise AssertionError(relative)
        return self._path


class FakeRound:
    """Minimal stand-in for contest_harness.round.Round used by contest_submission.train."""

    def __init__(self, *, dataset, round_index, parent_id, parent_path, train_path,
                 validation_path, max_output_tokens=512):
        self.dataset_key = dataset
        self.round_index = round_index
        self.task = {"task": "classification" if dataset == "A" else "regression",
                     "task_type": "classification" if dataset == "A" else "regression"}
        self.max_output_tokens = max_output_tokens
        self.parent = FakeParent(parent_id, parent_path)
        self.data = FakeData(train_path, validation_path)
        self.artifacts = []
        self.restorable = {}
        self.state_source = None
        self.state_saved = None
        self.finish_calls = []
        self.model_calls = []
        self.ack_error = None
        self.candidate_path = None
        self.candidate_id = f"local-{dataset}-candidate-{round_index}"
        self.submission = None
        self.reply = "PROMOTE"

    def history(self):
        return []

    def state_workspace(self, directory):
        destination = Path(directory)
        destination.mkdir(parents=True)
        source = Path(self.state_source) if self.state_source else None
        if source is not None and source.is_dir():
            shutil.copytree(source, destination, dirs_exist_ok=True)
        return destination

    def submit_candidate(self, directory, **options):
        directory = Path(directory)
        self.submission = options
        self.candidate_path = directory / "checkpoint.npz"
        return {"artifact_id": self.candidate_id, "summary": {"metrics": {}}}

    def model(self, messages, **options):
        self.model_calls.append({"messages": messages, "options": options})
        content = None if self.reply is None else json.dumps({"action": self.reply})
        response = {"choices": [{"message": {"role": "assistant", "content": content},
                                 "finish_reason": "stop" if content is not None else "length"}],
                    "usage": {"completion_tokens": 6 if content is not None else 256}}
        return ModelReceipt("call-1", response)

    def save_state(self, directory):
        self.state_saved = Path(directory)
        if self.state_source is None:
            self.state_source = Path(tempfile.mkdtemp(prefix="host-state-",
                                                     dir=self.state_saved.parents[0]))
        shutil.copytree(self.state_saved, self.state_source, dirs_exist_ok=True)
        return "state-sha"

    def restore_artifact(self, artifact_id, directory):
        destination = Path(directory)
        destination.mkdir(parents=True)
        shutil.copyfile(self.restorable[artifact_id], destination / "checkpoint.npz")
        return destination

    def finish(self, **options):
        self.finish_calls.append(options)
        if self.ack_error is not None:
            raise self.ack_error
        return {"type": "round_ack", "accepted": True, "round": self.round_index}


class SubmissionPlumbingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._class_tmp = tempfile.TemporaryDirectory(prefix="zhixun-plumbing-")
        cls.fixture = Path(cls._class_tmp.name)
        cls.train_path = write_dataset(cls.fixture / "train.jsonl", 36, 0)
        cls.validation_path = write_dataset(cls.fixture / "validation.jsonl", 18, 3)
        train = read_dataset(cls.train_path, "classification", CLASSES)
        cls.parent_path = cls.fixture / "initial" / "checkpoint.npz"
        cls.parent_path.parent.mkdir(parents=True)
        parent = Model("classification", train["paths"], CLASSES, train["x"], train["y"],
                       hidden=32, seed=42)
        parent.meta["profile"] = "A"
        parent.save(cls.parent_path)

    @classmethod
    def tearDownClass(cls):
        cls._class_tmp.cleanup()

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(prefix="zhixun-round-")
        self.tmp = Path(self._tmp.name)
        self._env = {key: os.environ.get(key) for key in
                     ("CONTEST_WORK", "CONTEST_TRAINING_POLICY", "CONTEST_STRATEGY_THINKING")}
        os.environ["CONTEST_WORK"] = str(self.tmp)
        for key in ("CONTEST_TRAINING_POLICY", "CONTEST_STRATEGY_THINKING"):
            os.environ.pop(key, None)
        self.state_source = self.tmp / "state"
        self.guard_result = (True, None)
        # Only the deterministic guard is stubbed; receipt/metric diagnostics are the
        # real round_decision implementations from the current source tree.
        patcher = mock.patch.object(contest_submission, "candidate_guard", self.fake_candidate_guard)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        for key, value in self._env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        self._tmp.cleanup()

    # -- fake platform hooks -------------------------------------------------
    def fake_candidate_guard(self, dataset, parent, local, host):
        return self.guard_result

    # -- construction --------------------------------------------------------
    def round(self, round_index, parent_path=None, parent_id=None):
        return FakeRound(
            dataset="A", round_index=round_index,
            parent_id=parent_id or "initial-parent",
            parent_path=parent_path or self.parent_path,
            train_path=self.train_path, validation_path=self.validation_path,
        )

    def run_train(self, rnd):
        rnd.state_source = self.state_source
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            contest_submission.train(rnd)
        events = [json.loads(line) for line in stderr.getvalue().splitlines() if line.startswith("{")]
        by_event = {}
        for event in events:
            by_event.setdefault(event["event"], event)
        return by_event, events

    def decision(self, round_index):
        record = self.state_source / f"A-r{round_index:02d}" / "decision.json"
        return json.loads(record.read_text(encoding="utf-8"))

    def seed_decision(self, round_index, value):
        record = self.state_source / f"A-r{round_index:02d}"
        record.mkdir(parents=True)
        (record / "decision.json").write_text(json.dumps(value), encoding="utf-8")

    def parent_sha(self):
        return hashlib.sha256(self.parent_path.read_bytes()).hexdigest()

    # -- training path -------------------------------------------------------
    def test_legacy_round_records_policy_and_lineage(self):
        rnd = self.round(1)
        events, _ = self.run_train(rnd)
        decision = self.decision(1)
        self.assertEqual(decision["policy"]["training_policy"], "legacy")
        self.assertEqual(decision["policy"]["training_policy_source"], "default")
        self.assertIs(decision["policy"]["strategy_thinking_requested"], False)
        self.assertEqual(decision["policy"]["strategy_thinking_source"], "default")
        # R17 intentional contract change: the decision request is no longer the
        # hard-coded 256 cap; it comes from the adaptive r17_budget policy while
        # still obeying the host authorisation (FakeRound announces 512).
        expected_decision_tokens = r17_budget.decision_limit(
            rnd, model_name=getattr(rnd, "model_name", None), options_count=2)["requested"]
        self.assertEqual(decision["policy"]["decision_request"],
                         {"max_tokens": expected_decision_tokens, "temperature": 0,
                          "enable_thinking": False, "response_format": None})
        # The SDK request itself sends no response_format; only the diagnostic says
        # that none was requested.
        self.assertEqual(rnd.model_calls[0]["options"],
                         {"max_tokens": expected_decision_tokens, "temperature": 0,
                          "enable_thinking": False})
        block = decision["lineage"]
        self.assertEqual(block["format"], lineage.FORMAT)
        self.assertEqual(block["parent"]["artifact_id"], "initial-parent")
        self.assertEqual(block["parent"]["checkpoint_sha256"], self.parent_sha())
        self.assertEqual(block["candidate"]["artifact_id"], decision["candidate_artifact_id"])
        self.assertEqual(block["selected"]["source"], "candidate")
        self.assertEqual(block["expected_next_parent"],
                         {"artifact_id": block["selected"]["selected_artifact_id"],
                          "checkpoint_sha256": block["selected"]["selected_checkpoint_sha256"],
                          "steps": block["selected"]["selected_steps"],
                          "optimizer_sha256": block["selected"]["selected_optimizer_sha256"]})
        self.assertEqual(block["inheritance"]["status"], lineage.UNVERIFIED_NO_PRIOR_RECORD)
        self.assertTrue(block["continuation"]["passed"])
        self.assertGreater(block["continuation"]["final_steps"],
                           block["continuation"]["initial_steps"])
        self.assertEqual(decision["projection"]["train_sha256"],
                         read_dataset(self.train_path, "classification", CLASSES)["sha256"])
        self.assertIs(decision["deterministic_guard_passed"], True)
        self.assertEqual(decision["selected_artifact_id"], rnd.candidate_id)
        self.assertEqual(decision["model_call_id"], "call-1")
        self.assertEqual(events["round_policy"]["training_policy"], "legacy")
        self.assertEqual(events["round_lineage_inheritance"]["status"],
                         lineage.UNVERIFIED_NO_PRIOR_RECORD)
        self.assertIn("decision_prepared", events)
        acknowledged = events["decision_acknowledged"]
        self.assertEqual(acknowledged["selected_artifact_id"], decision["selected_artifact_id"])
        self.assertEqual(acknowledged["expected_next_parent"], block["expected_next_parent"])
        self.assertEqual(acknowledged["ack"]["accepted"], True)
        self.assertEqual(acknowledged["model_call_ids"], ["call-1"])
        self.assertEqual(acknowledged["parent_artifact_id"], "initial-parent")
        self.assertEqual(acknowledged["candidate_artifact_id"], rnd.candidate_id)
        configuration = rnd.finish_calls[0]["configuration"]
        self.assertEqual(configuration["lineage"]["expected_next_parent"],
                         block["expected_next_parent"])
        self.assertLess(len(json.dumps(configuration).encode()), 65536)

    def test_experiment_is_based_on_real_training_and_keep_after_invalid_reply(self):
        first = self.round(1)
        first.reply = "BANANA"
        events, _ = self.run_train(first)
        decision = self.decision(1)
        experiment = decision["experiment"]
        self.assertEqual(experiment["training_action"], "TRAIN")
        self.assertEqual(experiment["selection_action"], "KEEP")
        self.assertEqual(decision["selected_artifact_id"], "initial-parent")
        self.assertEqual(experiment["hypothesis"], first.submission["hypothesis"])
        self.assertEqual(experiment["candidate_change_summary"], first.submission["change_summary"])
        self.assertEqual(experiment["change_summary"], first.finish_calls[0]["change_summary"])
        self.assertEqual(experiment["change_summary"], events["decision_acknowledged"]["change_summary"])
        self.assertGreater(decision["training_steps"], 0)
        self.assertIn("invalid_model_reply", decision["fallback_reason"])

    def test_fixed_a_trains_with_or_without_source_batch_metadata(self):
        with mock.patch.dict(os.environ, {"CONTEST_R25_MODE": "fixed",
                                          "CONTEST_GAS_HISTORY": "off",
                                          "CONTEST_R27_MODE": "off"}):
            for batch, expected in ((None, "r25_a_quota_mild"),
                                    ("invalid", "r25_a_quota_mild"),
                                    ("batch2", "r25_a_hist_limited")):
                with self.subTest(batch=batch):
                    rows = [
                        {"id": f"fit-{index}", "inputs": [float(index % 13)] * 128,
                         "answer": CLASSES[index % 6]}
                        for index in range(120)
                    ]
                    if batch is not None:
                        for row in rows:
                            row["meta"] = {"source_batch": batch}
                    path = self.tmp / "fit.jsonl"
                    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
                    val_path = self.tmp / "val.jsonl"
                    val_path.write_text("".join(json.dumps(dict(row, id="val-" + row["id"])) + "\n"
                                                for row in rows), encoding="utf-8")
                    fit = read_dataset(path, "classification", CLASSES)
                    parent = Model("classification", fit["paths"], CLASSES, fit["x"], fit["y"],
                                   hidden=32, seed=42, batch_size=128)
                    parent.meta["profile"] = "A"
                    parent_path = self.tmp / f"checkpoint-{batch}.npz"
                    parent.save(parent_path)
                    rnd = FakeRound(dataset="A", round_index=1, parent_id="parent", parent_path=parent_path,
                                    train_path=path, validation_path=val_path)
                    rnd.reply = "KEEP"
                    self.state_source = self.tmp / f"state-{batch}"
                    events, _ = self.run_train(rnd)
                    self.assertIsNotNone(rnd.candidate_path)
                    self.assertGreater(Model.load(rnd.candidate_path).meta["steps"], 0)
                    self.assertEqual(events["round_recipe"]["recipe_id"], expected)
                    self.assertEqual("gas_recipe_fallback" in events, batch != "batch2")

    def test_training_abort_is_distinct_from_wait_without_a_training_attempt(self):
        rnd = self.round(1)
        flags = {"CONTEST_TRIAL2": "1", "CONTEST_R19_ARM_A": "historical_f1"}
        with mock.patch.dict(os.environ, flags), mock.patch.object(
                contest_submission, "train_run", side_effect=TimeoutError("local budget")):
            events, _ = self.run_train(rnd)
        experiment = self.decision(1)["experiment"]
        self.assertEqual(experiment["training_action"], "TRAIN_ABORTED")
        self.assertEqual(experiment["selection_action"], "KEEP")
        self.assertEqual(experiment["hypothesis"], events["training_intent"]["hypothesis"])
        self.assertEqual(experiment["change_summary"], rnd.finish_calls[0]["change_summary"])
        self.assertIn("local budget", experiment["change_summary"])
        self.assertIsNone(rnd.submission)

    def test_candidate_transport_failure_keeps_intent_and_never_finishes(self):
        rnd = self.round(1)
        trace = io.StringIO()
        with mock.patch.object(rnd, "submit_candidate",
                               side_effect=HarnessError("HOST_STREAM_CLOSED")), contextlib.redirect_stderr(trace):
            with self.assertRaises(HarnessError):
                contest_submission.train(rnd)
        events = {row["event"]: row for row in map(json.loads, trace.getvalue().splitlines())}
        self.assertEqual(events["training_intent"]["hypothesis"], events["candidate_request_failed"]["hypothesis"])
        self.assertEqual(events["candidate_request_prepared"]["change_summary"],
                         events["candidate_request_failed"]["change_summary"])
        self.assertEqual(rnd.finish_calls, [])

    def test_second_round_matches_previous_selection_identity(self):
        first = self.round(1)
        self.run_train(first)
        first_decision = self.decision(1)
        second = self.round(2, parent_path=first.candidate_path, parent_id=first.candidate_id)
        events, _ = self.run_train(second)
        decision = self.decision(2)
        block = decision["lineage"]
        expected = first_decision["lineage"]["expected_next_parent"]
        self.assertEqual(block["inheritance"]["status"], lineage.MATCH)
        self.assertIsNone(block["inheritance"]["reason"])
        self.assertTrue(block["inheritance"]["optimizer_verified"])
        self.assertEqual(block["parent"]["checkpoint_sha256"], expected["checkpoint_sha256"])
        self.assertEqual(block["parent"]["steps"], expected["steps"])
        self.assertEqual(block["parent"]["optimizer_sha256"], expected["optimizer_sha256"])
        self.assertEqual(events["round_lineage_inheritance"]["status"], lineage.MATCH)
        self.assertIs(decision["deterministic_guard_passed"], True)

    def test_drift_observation_detects_shift_without_changing_round_action(self):
        validation_1 = write_dataset(self.tmp / "val-first.jsonl", 60, 0)
        rows = [json.loads(line) for line in validation_1.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["inputs"]["sensor_a"] += 500.0
        validation_2 = self.tmp / "val-shifted.jsonl"
        validation_2.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        with mock.patch.dict(os.environ, {"CONTEST_OBSERVE_ROUNDS": "1"}):
            first = self.round(1)
            first.data.validation_path = str(validation_1)
            self.run_train(first)
            second = self.round(2, parent_path=first.candidate_path, parent_id=first.candidate_id)
            second.data.validation_path = str(validation_2)
            self.run_train(second)
        self.assertIn("FEATURE_SHIFT", self.decision(2)["observed_drift"]["signals"])
        self.assertEqual(self.decision(2)["experiment"]["selection_action"], "PROMOTE")
        self.assertEqual(len(second.model_calls), 1)

    # -- R30 on-demand continuation ------------------------------------------
    def class_rows(self, recall):
        return {name: {"support": 3, "predicted_support": 3, "true_positive": 3,
                       "precision": 1.0, "recall": recall, "f1": 1.0} for name in CLASSES}

    def on_demand_fixture(self):
        """An official-shape A parent (128 features, hidden 32, seed 42, batch 128).

        The rows carry only ``id``/``inputs``/``answer`` like the platform's
        minimum schema, so the round takes the existing gas-recipe fallback.
        """
        rows = [{"id": f"od-fit-{index}",
                 "inputs": [float((index * 7 + position) % 13) / 13.0 for position in range(128)],
                 "answer": CLASSES[index % 6]} for index in range(120)]
        train = self.tmp / "od-train.jsonl"
        train.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        validation = self.tmp / "od-validation.jsonl"
        validation.write_text("".join(json.dumps({**row, "id": "od-val-" + row["id"]}) + "\n"
                                     for row in rows), encoding="utf-8")
        fit = read_dataset(train, "classification", CLASSES)
        parent = Model("classification", fit["paths"], CLASSES, fit["x"], fit["y"],
                       hidden=32, seed=42, batch_size=128)
        parent.meta["profile"] = "A"
        checkpoint = self.tmp / "od-parent" / "checkpoint.npz"
        checkpoint.parent.mkdir()
        parent.save(checkpoint)
        return train, validation, checkpoint

    def shifted_validation(self, fixture, name):
        """Same official feature schema, different bytes: a new projection."""
        _, validation, _ = fixture
        rows = [json.loads(line) for line in validation.read_text(encoding="utf-8").splitlines()]
        for row in rows:
            row["inputs"] = [value + 0.25 for value in row["inputs"]]
        path = self.tmp / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def on_demand_round(self, index, fixture, parent_path=None, parent_id="initial-parent"):
        train, validation, default_parent = fixture
        return FakeRound(dataset="A", round_index=index, parent_id=parent_id,
                         parent_path=parent_path or default_parent,
                         train_path=train, validation_path=validation)

    @contextlib.contextmanager
    def on_demand_rounds(self):
        gate = {"passed": False, "decision": "PERFORMANCE_REJECT",
                "decision_reason": "unit fixture", "decision_failed": ["recall_4"],
                "checks": {"support": {}}, "parent": self.class_rows(1.0),
                "candidate": self.class_rows(0.5),
                "layer3_performance": {"passed": False, "failed": ["recall_4"],
                                       "parent": {}, "candidate": {}}}
        tradeoff = {"passed": False, "route": "standard", "collapse": False}
        with mock.patch.dict(os.environ, {"CONTEST_ON_DEMAND": "1",
                                          "CONTEST_R25_MODE": "fixed",
                                          "CONTEST_TRIAL2": "1",
                                          "CONTEST_GAS_HISTORY": "off",
                                          "CONTEST_R27_MODE": "off"}), \
                mock.patch.object(trial2_policy, "gas_risk", lambda *a, **k: dict(gate)), \
                mock.patch.object(trial2_policy, "gas_promotion_gate",
                                  lambda *a, **k: dict(tradeoff)):
            yield gate, tradeoff

    def test_on_demand_wait_keeps_parent_and_cites_its_own_receipt(self):
        fixture = self.on_demand_fixture()
        with self.on_demand_rounds():
            self.guard_result = (False, "public_guard_rejected")
            first = self.on_demand_round(1, fixture)
            first.reply = "KEEP"
            events, _ = self.run_train(first)
            self.assertEqual(events["on_demand_assessment"]["action"], "TRAIN")
            self.assertEqual(events["on_demand_assessment"]["reason"], "first_round")
            self.assertIsNotNone(first.candidate_path)
            self.assertEqual(self.decision(1)["on_demand"]["action"], "TRAIN")

            second = self.on_demand_round(2, fixture)
            second.reply = "WAIT"
            events, all_events = self.run_train(second)
            decision = self.decision(2)
            # No candidate, no training, and the round still finishes with the
            # receipt it actually received.
            self.assertIsNone(second.submission)
            self.assertIsNone(second.candidate_path)
            self.assertIsNone(decision["candidate_artifact_id"])
            self.assertIs(decision["wait_no_candidate"], True)
            self.assertEqual(decision["on_demand"]["action"], "WAIT")
            self.assertEqual(decision["on_demand"]["reason"],
                             "stable_parent_prior_normal_rejection")
            self.assertEqual(decision["on_demand"]["reference_round"], 1)
            self.assertEqual(decision["experiment"]["training_action"], "WAIT")
            self.assertEqual(events["decision_acknowledged"]["training_action"], "WAIT")
            self.assertEqual(second.finish_calls[-1]["model_call_ids"], ["call-1"])
            self.assertEqual(second.finish_calls[-1]["selected_artifact_id"], "initial-parent")
            self.assertEqual(len(second.model_calls), 1)
            self.assertEqual(second.model_calls[0]["options"]["max_tokens"], 32)
            self.assertIs(second.model_calls[0]["options"]["enable_thinking"], False)
            self.assertEqual(second.model_calls[0]["options"]["temperature"], 0)
            names = [event["event"] for event in all_events]
            self.assertLess(names.index("drift_observation"), names.index("on_demand_assessment"))
            self.assertNotIn("training_intent", names)
            self.assertNotIn("candidate_request_prepared", names)

            third = self.on_demand_round(3, fixture)
            third.data.validation_path = str(
                self.shifted_validation(fixture, "od-validation-shifted.jsonl"))
            third.reply = "KEEP"
            events, _ = self.run_train(third)
            self.assertEqual(events["on_demand_assessment"]["action"], "TRAIN")
            self.assertEqual(events["on_demand_assessment"]["reason"],
                             "validation_projection_changed")
            self.assertIsNotNone(third.candidate_path)

    def test_on_demand_trains_again_right_after_a_promotion(self):
        fixture = self.on_demand_fixture()
        with self.on_demand_rounds() as (gate, tradeoff):
            gate.update(passed=True, decision="PROMOTE_ELIGIBLE")
            tradeoff.update(passed=True, route="standard")
            self.guard_result = (True, None)
            first = self.on_demand_round(1, fixture)
            first.reply = "PROMOTE"
            self.run_train(first)
            self.assertIsNotNone(first.candidate_path)
            self.assertEqual(self.decision(1)["selected_artifact_id"], first.candidate_id)
            second = self.on_demand_round(2, fixture, parent_path=first.candidate_path,
                                          parent_id=first.candidate_id)
            second.reply = "KEEP"
            events, _ = self.run_train(second)
            self.assertEqual(events["on_demand_assessment"]["action"], "TRAIN")
            self.assertEqual(events["on_demand_assessment"]["reason"],
                             "no_prior_normal_rejection")
            self.assertIsNotNone(second.candidate_path)

    def test_inheritance_mismatch_blocks_promote_and_rollback(self):
        self.seed_decision(1, {"round": 1, "candidate_artifact_id": "candidate-x",
                               "selected_artifact_id": "candidate-x",
                               "deterministic_guard_passed": True,
                               "lineage": {"expected_next_parent": {
                                   "artifact_id": "candidate-x",
                                   "checkpoint_sha256": "f" * 64, "steps": 999,
                                   "optimizer_sha256": "e" * 64}}})
        rnd = self.round(2)
        rnd.reply = "KEEP"
        events, _ = self.run_train(rnd)
        decision = self.decision(2)
        self.assertEqual(decision["lineage"]["inheritance"]["status"], lineage.MISMATCH_SHA)
        self.assertEqual(decision["inheritance_reason"],
                         "checkpoint_sha256_differs_from_recorded_identity")
        self.assertIs(decision["inheritance_blocked"], True)
        self.assertIs(decision["deterministic_guard_passed"], False)
        self.assertEqual(decision["candidate_guard_reason"], "inheritance_identity_mismatch")
        self.assertEqual(decision["candidate_guard_reason_raw"], None)
        self.assertIs(decision["rollback"]["eligible"], False)
        content = rnd.model_calls[0]["messages"][0]["content"]
        self.assertIn('{"action":"KEEP"}', content)
        self.assertNotIn('{"action":"PROMOTE"}', content)
        self.assertNotIn('{"action":"ROLLBACK"}', content)
        self.assertEqual(decision["selected_artifact_id"], "initial-parent")
        self.assertEqual(decision["lineage"]["expected_next_parent"]["artifact_id"],
                         "initial-parent")
        self.assertEqual(events["round_lineage_inheritance"]["status"], lineage.MISMATCH_SHA)

    def test_wait_path_records_lineage_without_training(self):
        os.environ["CONTEST_TRAINING_POLICY"] = "qwen"
        os.environ["CONTEST_STRATEGY_THINKING"] = "1"
        strategy = {"drift_type": "INSUFFICIENT_EVIDENCE", "evidence_ids": ["support"],
                    "comparisons": None, "action": "WAIT", "reason": "fixture wait",
                    "origin": "model", "thinking_requested": True, "thinking_env_raw": "1",
                    "thinking_source": "env",
                    "request": {"max_tokens": 1024, "temperature": 0, "enable_thinking": True,
                                "response_format": None},
                    "receipt": {"model_call_id": "strategy-call", "parse_error": None}}
        snapshot = {"projection_sha256": "a" * 64, "validation_rows": 18,
                    "parent_metrics": {"macro_f1": 0.5, "accuracy": 0.6}}
        with mock.patch.object(contest_submission, "recommend_training",
                               return_value=(strategy, snapshot, 42)):
            rnd = self.round(1)
            events, _ = self.run_train(rnd)
        decision = self.decision(1)
        self.assertEqual(decision["policy"]["training_policy"], "qwen")
        self.assertEqual(decision["policy"]["strategy_thinking_requested"], True)
        self.assertEqual(decision["policy"]["strategy_thinking_env_raw"], "1")
        self.assertIsNone(decision["candidate_artifact_id"])
        self.assertEqual(decision["selected_artifact_id"], "initial-parent")
        self.assertIs(decision["wait_no_candidate"], True)
        self.assertEqual(decision["projection"]["trained"], False)
        self.assertIsNone(decision["projection"]["train_sha256"])
        block = decision["lineage"]
        self.assertIsNone(block["candidate"])
        self.assertEqual(block["selected"]["source"], "parent")
        self.assertEqual(block["expected_next_parent"]["artifact_id"], "initial-parent")
        self.assertEqual(block["expected_next_parent"]["steps"],
                         lineage.model_identity(Model.load(self.parent_path))["steps"])
        self.assertEqual(block["inheritance"]["status"], lineage.UNVERIFIED_NO_PRIOR_RECORD)
        self.assertIsNone(block["continuation"]["passed"])
        self.assertFalse((self.state_source / "A-r01" / "training.json").exists())
        self.assertEqual(events["decision_acknowledged"]["training_action"], "WAIT")
        self.assertEqual(events["decision_acknowledged"]["model_call_ids"], ["strategy-call"])
        self.assertIsNone(events["decision_acknowledged"]["candidate_artifact_id"])
        configuration = rnd.finish_calls[0]["configuration"]
        self.assertEqual(configuration["epochs"], 0)
        self.assertEqual(configuration["training_decision"], strategy)
        self.assertEqual(configuration["lineage"]["expected_next_parent"],
                         block["expected_next_parent"])

    # -- ACK separation ------------------------------------------------------
    def test_ack_failure_is_logged_separately_and_reraised(self):
        rnd = self.round(1)
        rnd.ack_error = HarnessError("ROUND_ACK_MISSING", "fixture-host-rejected")
        captured = []

        def capture(event, _rnd, **fields):
            captured.append({"event": event, **fields})

        with mock.patch.object(contest_submission, "log_event", capture):
            with self.assertRaises(HarnessError) as caught:
                self.run_train(rnd)
        self.assertEqual(caught.exception.code, "ROUND_ACK_MISSING")
        events = {item["event"]: item for item in captured}
        self.assertIn("decision_ack_failed", events)
        self.assertNotIn("decision_acknowledged", events)
        failure = events["decision_ack_failed"]
        decision = self.decision(1)
        self.assertEqual(failure["error"], "ROUND_ACK_MISSING")
        self.assertEqual(failure["detail"], "fixture-host-rejected")
        self.assertEqual(failure["selected_artifact_id"], decision["selected_artifact_id"])
        self.assertEqual(failure["expected_next_parent"],
                         decision["lineage"]["expected_next_parent"])
        self.assertEqual(failure["model_call_ids"], ["call-1"])

    def test_ack_success_event_contains_sanitized_ack(self):
        rnd = self.round(1)
        rnd.finish = lambda **options: {"type": "round_ack", "accepted": True,
                                        "note": "x" * 500,
                                        "nested": {"ignored": True}}
        captured = []

        def capture(event, _rnd, **fields):
            captured.append({"event": event, **fields})

        with mock.patch.object(contest_submission, "log_event", capture):
            self.run_train(rnd)
        events = {item["event"]: item for item in captured}
        acknowledged = events["decision_acknowledged"]
        self.assertEqual(acknowledged["ack"]["accepted"], True)
        self.assertEqual(len(acknowledged["ack"]["other_fields"]["note"]), 200)
        self.assertEqual(acknowledged["ack"]["other_fields"]["nested"], "dict")
        self.assertEqual(acknowledged["ack"]["ack_keys"], ["accepted", "nested", "note", "type"])

    # -- policy switches -----------------------------------------------------
    def test_invalid_policy_switch_fails_fast(self):
        os.environ["CONTEST_TRAINING_POLICY"] = "research"
        rnd = self.round(1)
        with self.assertRaises(ValueError):
            self.run_train(rnd)
        self.assertEqual(rnd.model_calls, [])
        self.assertEqual(rnd.finish_calls, [])

    def test_invalid_thinking_switch_fails_fast(self):
        os.environ["CONTEST_STRATEGY_THINKING"] = "true"
        rnd = self.round(1)
        with self.assertRaises(ValueError):
            self.run_train(rnd)
        self.assertEqual(rnd.finish_calls, [])

    # -- rollback verification ----------------------------------------------
    def rollback_fixture(self):
        parent = Model.load(self.parent_path)
        candidate = Model.load(self.parent_path)
        train = read_dataset(self.train_path, "classification", CLASSES)
        candidate.fit(train["x"], train["y"], 1)
        candidate_path = self.tmp / "candidate.npz"
        candidate.save(candidate_path)
        candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        parent_sha = hashlib.sha256(self.parent_path.read_bytes()).hexdigest()
        identity = {"artifact_id": "initial-parent", "checkpoint_sha256": parent_sha,
                    "steps": parent.meta["steps"],
                    "optimizer_sha256": lineage.optimizer_sha256(parent)}
        promotion = {"round": 1, "selected_artifact_id": "local-A-candidate-2",
                     "candidate_artifact_id": "local-A-candidate-2",
                     "checkpoint_sha256": candidate_sha,
                     "parent_artifact_id": "initial-parent",
                     "parent_checkpoint_sha256": parent_sha,
                     "initial_steps": parent.meta["steps"],
                     "lineage": {"parent": identity}}
        rnd = self.round(3, parent_path=candidate_path, parent_id="local-A-candidate-2")
        rnd.artifacts = [{"artifact_id": "initial-parent",
                          "artifact": {"checkpoint_paths": ["checkpoint.npz"]}}]
        rnd.restorable = {"initial-parent": self.parent_path}
        return rnd, promotion, identity

    def test_rollback_predecessor_identity_is_verified(self):
        rnd, promotion, identity = self.rollback_fixture()
        with mock.patch.object(contest_submission, "public_gate", return_value=True):
            rollback = contest_submission.check_rollback(rnd, [promotion], self.tmp / "rb",
                                                         {"macro_f1": 0.1, "accuracy": 0.1})
        self.assertTrue(rollback["eligible"])
        self.assertEqual(rollback["artifact_id"], "initial-parent")
        self.assertEqual(rollback["checkpoint_sha256"], identity["checkpoint_sha256"])
        self.assertEqual(rollback["steps"], identity["steps"])
        self.assertEqual(rollback["optimizer_sha256"], identity["optimizer_sha256"])
        self.assertEqual(rollback["predecessor_verification"]["status"], lineage.MATCH)
        self.assertTrue(rollback["predecessor_verification"]["optimizer_verified"])
        self.assertIn("macro_f1", rollback["local_public_metrics"])

    def test_rollback_rejects_contradicting_predecessor_identity(self):
        rnd, promotion, _ = self.rollback_fixture()
        promotion["lineage"]["parent"]["optimizer_sha256"] = "f" * 64
        with mock.patch.object(contest_submission, "public_gate", return_value=True):
            rollback = contest_submission.check_rollback(rnd, [promotion], self.tmp / "rb",
                                                         {"macro_f1": 0.1, "accuracy": 0.1})
        self.assertFalse(rollback["eligible"])
        self.assertEqual(rollback["reason"], "predecessor_identity_mismatch")
        self.assertEqual(rollback["predecessor_verification"]["status"],
                         lineage.MISMATCH_OPTIMIZER)

    def test_rollback_legacy_record_matches_without_optimizer_claim(self):
        rnd, promotion, _ = self.rollback_fixture()
        promotion.pop("lineage")
        with mock.patch.object(contest_submission, "public_gate", return_value=True):
            rollback = contest_submission.check_rollback(rnd, [promotion], self.tmp / "rb",
                                                         {"macro_f1": 0.1, "accuracy": 0.1})
        self.assertTrue(rollback["eligible"])
        verification = rollback["predecessor_verification"]
        self.assertEqual(verification["status"], lineage.MATCH)
        self.assertFalse(verification["optimizer_verified"])


if __name__ == "__main__":
    unittest.main()
