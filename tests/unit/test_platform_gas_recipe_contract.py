"""Round-2 acceptance tests: formal entry contract and guards for the R6 recipe.

Scope
-----
D. Entry consistency and safety: the single-row predict adapter vs batch
   ``Model.predict``, the formal ``contest_submission.predict`` entry (six
   scores, sum ~1, identical to the in-process model), strict ``round_policy`` /
   ``training_recipe_for`` switches, a static scan that the delivered runtime
   sources stay platform-only, and recipe training from copied inputs in a
   temporary directory outside the repository.
E. Guards are not loosened: the 193-test baseline already pinned the round-1
   public gate / candidate guard; these tests re-pin the exact legacy numbers
   (S0 parent / S0 candidate / S1 candidate from the round-2 pilot) and the
   compound conditions, without editing any existing expectation.

Boundaries: read only; the only writes are ``tempfile`` directories.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "platform_sdk"
SDK_PACKAGE = SDK_ROOT / "sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_PACKAGE)]

from baselines import train as sdk_train  # noqa: E402
from baselines.model import Model, checkpoint_digest  # noqa: E402
from baselines.predict import predict as predict_one  # noqa: E402
import contest_submission  # noqa: E402
from round_decision import EPSILON, candidate_guard, public_gate  # noqa: E402

CONFIG_PATH = SDK_ROOT / "baselines" / "configs" / "A.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
CLASSES = list(CONFIG["classes"])
RECIPE_CALIB = "r6_boundary_hard"
RECIPE_NOCALIB = "r6_boundary_hard_nocalib"
FEATURES = 128
BATCH = 128
GAS_CALIBRATION = {"tau": 0.3, "per_class_tau": {"4": 0.15},
                   "extra_boost": {"6": 1.5}}
ENV_KEYS = ("CONTEST_TRAINING_POLICY", "CONTEST_STRATEGY_THINKING",
            "CONTEST_GAS_RECIPE", "CONTEST_GAS_HISTORY",
            "CONTEST_ARTIFACT_PATH")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def small_model(seed=11):
    """A cheap six-class model with eight features (entry-level checks only)."""
    rng = np.random.default_rng(20261118)
    labels = np.array([0, 1, 2, 3, 4, 5] * 4)
    features = rng.normal(size=(len(labels), 8))
    paths = [json.dumps([["key", "f%d" % index]], separators=(",", ":"))
             for index in range(8)]
    model = Model("classification", paths, CLASSES, features, labels,
                  hidden=8, seed=seed, learning_rate=0.003, batch_size=8)
    model.fit(features, labels, 1)
    return model, features


def inputs_of(row):
    return {"f%d" % index: float(value) for index, value in enumerate(row)}


def gas_feature_paths(count=FEATURES):
    return [json.dumps([["key", "sensor_%d" % index]], separators=(",", ":"))
            for index in range(count)]


def synthetic_xy(samples=120, seed=20261118):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(CLASSES), samples)
    labels[:len(CLASSES)] = np.arange(len(CLASSES))
    return rng.normal(size=(samples, FEATURES)), labels


def write_dataset(path, features, labels, prefix):
    rows = []
    for index, (row, label) in enumerate(zip(features.tolist(), labels.tolist())):
        rows.append(json.dumps({
            "id": "%s%d" % (prefix, index),
            "inputs": {"sensor_%d" % position: float(value)
                       for position, value in enumerate(row)},
            "answer": CLASSES[int(label)],
        }, ensure_ascii=False))
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def hasher_of(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


class EnvIsolated(unittest.TestCase):
    """Keep the process environment exactly as found."""

    def setUp(self):
        self._original = {key: os.environ.get(key) for key in ENV_KEYS}

    def tearDown(self):
        for key, value in self._original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    def clear_env(self):
        for key in ENV_KEYS:
            os.environ.pop(key, None)


# ---------------------------------------------------------------------------
# D. Entry consistency and safety
# ---------------------------------------------------------------------------

class PredictEntryTests(EnvIsolated):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.features = small_model()
        calibration = sdk_train.build_calibration(
            np.array([0, 1, 2, 3, 4, 5] * 4), GAS_CALIBRATION)
        cls.model.meta["predict_calibration"] = calibration
        cls.model.validate()

    def test_single_row_entry_matches_batch_predict_and_is_deterministic(self):
        batch = self.model.predict(self.features)
        for index in range(len(self.features)):
            with self.subTest(row=index):
                entry = predict_one(self.model, inputs_of(self.features[index]))
                scores = np.asarray([item["score"] for item in entry["outputs"]])
                self.assertEqual(CLASSES,
                                 [item["label"] for item in entry["outputs"]])
                difference = float(np.max(np.abs(scores - batch[index])))
                self.assertLessEqual(difference, 1e-12)
                self.assertAlmostEqual(1.0, float(scores.sum()), places=12)
        first = predict_one(self.model, inputs_of(self.features[0]))
        second = predict_one(self.model, inputs_of(self.features[0]))
        self.assertEqual(first, second)
        self.assertEqual(json.dumps(first, allow_nan=False),
                         json.dumps(second, allow_nan=False))

    def test_formal_predict_entry_returns_six_scores_consistent_with_the_model(self):
        with tempfile.TemporaryDirectory(prefix="zhixun-predict-") as temporary:
            mount = Path(temporary)
            self.model.save(mount / "checkpoint.npz")
            os.environ["CONTEST_ARTIFACT_PATH"] = str(mount / "checkpoint.npz")
            sample = SimpleNamespace(task="classification", dataset_key=None,
                                     inputs=inputs_of(self.features[3]))
            outputs = contest_submission.predict(sample, mount)
            self.assertEqual(CLASSES, [item["label"] for item in outputs])
            self.assertEqual(6, len(outputs))
            scores = np.asarray([item["score"] for item in outputs])
            self.assertAlmostEqual(1.0, float(scores.sum()), places=12)
            expected = self.model.predict(np.asarray([self.features[3]]))[0]
            self.assertLessEqual(float(np.max(np.abs(scores - expected))), 1e-12)

    def test_formal_predict_entry_rejects_unsafe_artifact_paths(self):
        with tempfile.TemporaryDirectory(prefix="zhixun-predict-") as temporary:
            mount = Path(temporary)
            self.model.save(mount / "checkpoint.npz")
            sample = SimpleNamespace(task="classification", dataset_key=None,
                                     inputs=inputs_of(self.features[0]))
            os.environ.pop("CONTEST_ARTIFACT_PATH", None)
            with self.assertRaises(ValueError):
                contest_submission.predict(sample, mount)
            with tempfile.TemporaryDirectory(prefix="zhixun-outside-") as outside:
                self.model.save(Path(outside) / "checkpoint.npz")
                os.environ["CONTEST_ARTIFACT_PATH"] = str(Path(outside) / "checkpoint.npz")
                with self.assertRaises(ValueError):
                    contest_submission.predict(sample, mount)
            os.environ["CONTEST_ARTIFACT_PATH"] = str(mount / "missing.npz")
            with self.assertRaises(ValueError):
                contest_submission.predict(sample, mount)


class PolicySwitchTests(EnvIsolated):
    def test_round_policy_defaults_and_env_echo_are_strict(self):
        self.clear_env()
        policy = contest_submission.round_policy()
        self.assertEqual("legacy", policy["training_policy"])
        self.assertEqual("default", policy["training_policy_source"])
        self.assertEqual("legacy", policy["gas_recipe"])
        self.assertEqual("default", policy["gas_recipe_source"])
        self.assertIs(False, policy["strategy_thinking_requested"])
        self.assertEqual("default", policy["strategy_thinking_source"])
        self.assertIs(False, policy["decision_thinking_requested"])
        self.assertEqual(256, policy["decision_token_limit"])
        os.environ["CONTEST_GAS_RECIPE"] = RECIPE_CALIB
        os.environ["CONTEST_TRAINING_POLICY"] = "qwen"
        policy = contest_submission.round_policy()
        self.assertEqual(RECIPE_CALIB, policy["gas_recipe"])
        self.assertEqual("env", policy["gas_recipe_source"])
        self.assertEqual("qwen", policy["training_policy"])
        self.assertEqual("env", policy["training_policy_source"])
        for key, value in (("CONTEST_GAS_RECIPE", "r7_unknown"),
                           ("CONTEST_TRAINING_POLICY", "manual"),
                           ("CONTEST_STRATEGY_THINKING", "true")):
            with self.subTest(key=key, value=value):
                self.clear_env()
                os.environ[key] = value
                with self.assertRaises(ValueError):
                    contest_submission.round_policy()

    def test_training_recipe_for_keeps_b_c_on_legacy(self):
        self.assertEqual({"selected": "legacy", "applied": False,
                          "recipe_id": None, "reason": "legacy_default"},
                         contest_submission.training_recipe_for(
                             "A", {"gas_recipe": "legacy"}))
        for recipe_id in (RECIPE_CALIB, RECIPE_NOCALIB):
            with self.subTest(recipe_id=recipe_id):
                self.assertEqual({"selected": recipe_id, "applied": True,
                                  "recipe_id": recipe_id, "reason": None},
                                 contest_submission.training_recipe_for(
                                     "A", {"gas_recipe": recipe_id}))
        for dataset in ("B", "C"):
            for recipe_id in (RECIPE_CALIB, RECIPE_NOCALIB):
                with self.subTest(dataset=dataset, recipe_id=recipe_id):
                    self.assertEqual(
                        {"selected": recipe_id, "applied": False,
                         "recipe_id": None,
                         "reason": "recipe_registered_for_dataset_A_only"},
                        contest_submission.training_recipe_for(
                            dataset, {"gas_recipe": recipe_id}))

    def test_gas_history_switch_is_strict_and_dataset_a_only(self):
        self.clear_env()
        self.assertEqual({"gas_history": "off", "gas_history_source": "default"},
                         contest_submission.history_switch())
        os.environ["CONTEST_GAS_HISTORY"] = "state"
        self.assertEqual({"gas_history": "state", "gas_history_source": "env"},
                         contest_submission.history_switch())
        policy = contest_submission.round_policy()
        self.assertEqual("state", policy["gas_history"])
        self.assertEqual("env", policy["gas_history_source"])
        for value in ("on", "true", "1", "STATE", ""):
            with self.subTest(value=value):
                self.clear_env()
                os.environ["CONTEST_GAS_HISTORY"] = value
                with self.assertRaises(ValueError):
                    contest_submission.history_switch()
        self.assertEqual({"selected": "off", "applied": False,
                          "reason": "history_default_off"},
                         contest_submission.history_policy_for(
                             "A", {"gas_history": "off"}))
        self.assertEqual({"selected": "state", "applied": True, "reason": None},
                         contest_submission.history_policy_for(
                             "A", {"gas_history": "state"}))
        for dataset in ("B", "C"):
            with self.subTest(dataset=dataset):
                self.assertEqual(
                    {"selected": "state", "applied": False,
                     "reason": "history_registered_for_dataset_A_only"},
                    contest_submission.history_policy_for(
                        dataset, {"gas_history": "state"}))
                # B/C keep the round-1 training path: only A can apply history.
                self.assertFalse(contest_submission.history_policy_for(
                    dataset, {"gas_history": "state"})["applied"])
        self.assertEqual(("off", "state"), contest_submission.HISTORY_MODES)
        self.assertEqual("A", contest_submission.HISTORY_DATASET)
        self.assertEqual(2, len(contest_submission.HISTORY_FILES))
        self.assertTrue(all(relative.startswith("gas_history/")
                            for relative in contest_submission.HISTORY_FILES))
        # Default off must keep the exact round-1/round-2 behaviour: no dataset
        # applies history, so the unchanged legacy training path is selected.
        self.clear_env()
        default_policy = contest_submission.round_policy()
        self.assertEqual("off", default_policy["gas_history"])
        self.assertEqual("default", default_policy["gas_history_source"])
        for dataset in ("A", "B", "C"):
            with self.subTest(default_dataset=dataset):
                self.assertEqual(
                    {"selected": "off", "applied": False,
                     "reason": "history_default_off"},
                    contest_submission.history_policy_for(dataset, default_policy))
        self.assertEqual({"selected": "legacy", "applied": False,
                          "recipe_id": None, "reason": "legacy_default"},
                         contest_submission.training_recipe_for("A", default_policy))


class RuntimeSourceBoundaryTests(unittest.TestCase):
    RUNTIME_SOURCES = (
        "contest_submission.py", "lineage.py", "round_decision.py",
        "training_strategy.py", "baselines/__init__.py", "baselines/data.py",
        "baselines/history.py", "baselines/model.py", "baselines/predict.py",
        "baselines/train.py",
        "sdk/contest_harness/__init__.py", "sdk/contest_harness/__main__.py",
        "sdk/contest_harness/cli.py", "sdk/contest_harness/data.py",
        "sdk/contest_harness/errors.py", "sdk/contest_harness/predict.py",
        "sdk/contest_harness/protocol.py", "sdk/contest_harness/round.py",
        "sdk/contest_harness/transport.py", "sdk/template/harness.py",
    )

    def test_delivered_runtime_sources_stay_platform_only(self):
        self.assertGreaterEqual(len(self.RUNTIME_SOURCES), 19)
        for relative in self.RUNTIME_SOURCES:
            path = SDK_ROOT / relative
            self.assertTrue(path.is_file(), relative)
            text = path.read_text(encoding="utf-8")
            with self.subTest(source=relative):
                self.assertNotIn("zhixun_engine", text)
                self.assertNotIn("outputs/", text)
                self.assertNotIn("configs/run_modes", text)
                self.assertIsNone(
                    re.search(r"(?<![A-Za-z0-9_])[A-Za-z]:[\\/]", text),
                    "runtime source contains a Windows absolute path")


class ConfigImplementationSyncTests(unittest.TestCase):
    """Frozen recipe documentation must agree with the runtime constants.

    The implementation keeps the seed/quota/policy constants in
    ``baselines/train.py`` (not in the profile JSON) while A.json documents the
    same numbers for provenance. These assertions fail at test time if the two
    ever drift; they do not change runtime code and require no image rebuild.
    """

    def test_recipe_seed_documentation_matches_implementation_constants(self):
        self.assertEqual((42, 20261114), tuple(sdk_train.BOUNDARY_SEED))
        self.assertEqual((42, 20261112), tuple(sdk_train.QUOTA_SEED))
        self.assertEqual(0.34, sdk_train.QUOTA_POLICY_SHARE)
        self.assertEqual("contest.gas-recipe.v1", sdk_train.RECIPE_FORMAT)
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        recipes = config["training_recipes"]
        self.assertEqual(0.27, sdk_train.QUOTA_MID_SHARE)
        # R25/R26 legitimately register frozen single-factor ablations next to the
        # two R6 variants; every one of them is a derivative of the frozen R6
        # recipe (or of r25_a_hist_limited) and must document the same seeds.
        r25_ids = {recipe_id for recipe_id in recipes
                   if recipe_id.startswith("r25_a_")}
        r26_ids = {recipe_id for recipe_id in recipes
                   if recipe_id.startswith("r26_a_")}
        self.assertEqual({RECIPE_CALIB, RECIPE_NOCALIB} | r25_ids | r26_ids, set(recipes))
        for recipe_id in sorted(recipes):
            boundary = recipes[recipe_id]["mechanisms"]["boundary_hard"]
            with self.subTest(recipe_id=recipe_id):
                self.assertEqual([42, 20261114], boundary["seed"])
                self.assertEqual([42, 20261112], boundary["quota_seed"])
                self.assertEqual(boundary["seed"], list(sdk_train.BOUNDARY_SEED))
                self.assertEqual(boundary["quota_seed"], list(sdk_train.QUOTA_SEED))


class PortabilityTests(unittest.TestCase):
    def test_recipe_training_runs_on_copied_inputs_outside_the_repository(self):
        features, labels = synthetic_xy()
        with tempfile.TemporaryDirectory(prefix="zhixun-portable-source-") as source_root, \
                tempfile.TemporaryDirectory(prefix="zhixun-portable-run-") as run_root:
            source = Path(source_root)
            target = Path(run_root)
            self.assertFalse(source.resolve().is_relative_to(REPO_ROOT.resolve()))
            self.assertFalse(target.resolve().is_relative_to(REPO_ROOT.resolve()))
            write_dataset(source / "train.jsonl", features, labels, "s")
            write_dataset(source / "validation.jsonl", features[:40], labels[:40], "v")
            from baselines.data import read_dataset
            train = read_dataset(source / "train.jsonl", "classification", CLASSES)
            validation = read_dataset(source / "validation.jsonl",
                                      "classification", CLASSES)
            parent = Model("classification", train["paths"], CLASSES,
                           train["x"], train["y"], hidden=32, seed=42,
                           learning_rate=0.0003, batch_size=BATCH)
            parent.meta["profile"] = "A"
            parent.fit(train["x"], train["y"], 1)
            parent.save(source / "parent.npz")
            for name in ("train.jsonl", "validation.jsonl", "parent.npz"):
                shutil.copy2(source / name, target / name)
            parent_sha = hasher_of(target / "parent.npz")
            output = target / "candidate"
            report = sdk_train.train_run(
                "A", target / "train.jsonl", target / "validation.jsonl", output,
                resume=target / "parent.npz", recipe_id=RECIPE_NOCALIB,
                stage_id="portable")
            self.assertTrue((output / "checkpoint.npz").is_file())
            self.assertEqual(RECIPE_NOCALIB,
                             report["training_recipe"]["identity"]["recipe_id"])
            self.assertEqual(math.ceil(len(train["ids"]) / BATCH) * 5,
                             report["final_steps"] - report["initial_steps"])
            self.assertEqual(parent_sha, hasher_of(target / "parent.npz"))


# ---------------------------------------------------------------------------
# E. Guards are not loosened (legacy numbers from the round-2 pilot)
# ---------------------------------------------------------------------------

BEFORE = {
    "accuracy": 0.8786173633440515,
    "macro_f1": 0.7140297220788709,
    "macro_f1_fixed6": 0.7140297220788709,
    "macro_f1_definition": "observed_class_union",
    "macro_f1_fixed6_labels": [0, 1, 2, 3, 4, 5],
}
AFTER_S0 = {
    "accuracy": 0.8802250803858521,
    "macro_f1": 0.7150736884591663,
    "macro_f1_fixed6": 0.7150736884591663,
    "macro_f1_definition": "observed_class_union",
    "macro_f1_fixed6_labels": [0, 1, 2, 3, 4, 5],
}
AFTER_S1 = {
    "accuracy": 0.8745980707395499,
    "macro_f1": 0.7086679107510904,
    "macro_f1_fixed6": 0.7086679107510904,
    "macro_f1_definition": "observed_class_union",
    "macro_f1_fixed6_labels": [0, 1, 2, 3, 4, 5],
}


class GuardRegressionTests(unittest.TestCase):
    def test_public_gate_keeps_the_known_legacy_numbers(self):
        self.assertIs(True, public_gate("A", BEFORE, AFTER_S0))
        self.assertIs(False, public_gate("A", BEFORE, AFTER_S1))
        self.assertGreater(AFTER_S0["macro_f1_fixed6"],
                           BEFORE["macro_f1_fixed6"] + EPSILON)
        self.assertLess(AFTER_S1["macro_f1_fixed6"], BEFORE["macro_f1_fixed6"])

    def test_metric_contract_compound_conditions_are_not_loosened(self):
        # Legacy observed-class-only metrics keep their round-1 behaviour.
        self.assertIs(True, public_gate("A", dict(BEFORE, macro_f1_fixed6=None),
                                        dict(AFTER_S0, macro_f1_fixed6=None)))
        # A candidate that improves fixed-six but loses accuracy is rejected.
        self.assertIs(False, public_gate("A", BEFORE, dict(
            AFTER_S0, accuracy=BEFORE["accuracy"] - EPSILON * 10)))
        # A candidate that improves fixed-six but drops observed macro-F1 is rejected.
        self.assertIs(False, public_gate("A", BEFORE, dict(
            AFTER_S0, macro_f1=BEFORE["macro_f1"] - EPSILON * 10)))
        # An improvement smaller than EPSILON is not a pass.
        self.assertIs(False, public_gate("A", BEFORE, dict(
            BEFORE, macro_f1_fixed6=BEFORE["macro_f1_fixed6"] + EPSILON / 2)))
        # Equal metrics never pass a strict-improvement gate.
        self.assertIs(False, public_gate("A", BEFORE, dict(BEFORE)))
        # Missing or non-finite metrics are rejected instead of guessed.
        self.assertIs(False, public_gate("A", {"macro_f1": 0.7}, AFTER_S0))
        self.assertIs(False, public_gate("A", dict(BEFORE, accuracy=float("nan")),
                                         AFTER_S0))

    def test_candidate_guard_legacy_behavior_is_unchanged(self):
        self.assertEqual((True, None),
                         candidate_guard("A", BEFORE, AFTER_S0, AFTER_S0))
        self.assertEqual((False, "public_guard_rejected"),
                         candidate_guard("A", BEFORE, AFTER_S1, AFTER_S1))
        self.assertEqual(
            (False, "host_metrics_missing"),
            candidate_guard("A", BEFORE, AFTER_S0,
                            {"macro_f1": AFTER_S0["macro_f1"]}))
        self.assertEqual(
            (False, "local_metrics_missing"),
            candidate_guard("A", BEFORE, {"macro_f1": 0.7}, AFTER_S0))
        self.assertEqual(
            (False, "host_local_metrics_disagree"),
            candidate_guard("A", BEFORE, dict(AFTER_S0, accuracy=0.5), AFTER_S0))


if __name__ == "__main__":
    unittest.main()
