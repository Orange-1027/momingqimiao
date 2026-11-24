"""Round-2 acceptance tests: the migrated R6 gas training recipes (SDK side).

Scope
-----
A. Frozen recipe configuration / identity (``baselines/configs/A.json``).
B. Numerical equivalence with the research implementation
   (``zhixun_engine.tasks.gas.stream_driver`` / ``mlp_head_strategy``), matching
   the evidence recorded in ``outputs/experiments/r2-20261118/equivalence``.
C. Training artefacts: deterministic legacy path, recipe steps/metadata,
   calibration record, reload consistency and checkpoint validation.

Boundaries
----------
* Read only. The only files written are ``tempfile`` directories; no production
  source and no historical output is touched.
* A synthetic fixture (200 x 128, six classes) is the default, so the tests run
  without the official A package. The official-package tests are skipped unless
  that package is present (``unittest.skipUnless``); they only pin already
  recorded numbers and never run the research stream itself.
* Comparisons are exact (``==`` / ``np.array_equal``) wherever the research
  reference is exact; the only tolerance is the documented 12-decimal rounding
  the research record itself performs (``round(..., 12)``).
"""
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SDK_ROOT = REPO_ROOT / "platform_sdk"
RESEARCH_ROOT = REPO_ROOT / "src"
sys.path[:0] = [str(SDK_ROOT), str(RESEARCH_ROOT)]

from baselines import train as sdk_train  # noqa: E402
from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model, checkpoint_digest  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy as research_fit  # noqa: E402
from zhixun_engine.tasks.gas import stream_driver as research_stream  # noqa: E402

CONFIG_PATH = SDK_ROOT / "baselines" / "configs" / "A.json"
MANIFEST_PATH = SDK_ROOT / "delivery-identity.json"
EVIDENCE_PATH = (REPO_ROOT / "outputs" / "experiments" / "r2-20261118"
                 / "equivalence" / "equivalence.json")
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
CLASSES = list(CONFIG["classes"])
LEGACY_KEYS = {"profile", "task", "classes", "hidden", "seed",
               "learning_rate", "batch_size", "epochs"}
FEATURES = 128
BATCH = 128
SAMPLES = 200
RECIPE_CALIB = "r6_boundary_hard"
RECIPE_NOCALIB = "r6_boundary_hard_nocalib"
BOUNDARY_SPEC = {"temperature": 0.5, "quota_policy": "class46_heavy"}
CALIBRATION = {"tau": 0.3, "per_class_tau": {"4": 0.15}, "extra_boost": {"6": 1.5}}

OFFICIAL_A_CANDIDATES = []
if os.environ.get("ZHIXUN_OFFICIAL_A"):
    OFFICIAL_A_CANDIDATES.append(Path(os.environ["ZHIXUN_OFFICIAL_A"]))
OFFICIAL_A_CANDIDATES += [
    Path(r"D:\Users\1713810750\北京市“人工智能+”创新赛\baseline\cpu-a-guide-20261110-v1"),
    REPO_ROOT.parent / "baseline" / "cpu-a-guide-20261110-v1",
    REPO_ROOT / "baseline" / "cpu-a-guide-20261110-v1",
]
OFFICIAL_A = next((path for path in OFFICIAL_A_CANDIDATES
                   if (path / "checkpoint.npz").is_file()
                   and (path / "public" / "train.jsonl").is_file()), None)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def feature_paths(count=FEATURES):
    return [json.dumps([["key", f"sensor_{index}"]], separators=(",", ":"))
            for index in range(count)]


def synthetic_xy(samples=SAMPLES, seed=20261118):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, len(CLASSES), samples)
    labels[:len(CLASSES)] = np.arange(len(CLASSES))
    features = rng.normal(size=(samples, FEATURES))
    return features, labels


def gas_parent(features, labels, *, paths=None, hidden=32, seed=42,
               batch_size=BATCH):
    model = Model("classification", feature_paths() if paths is None else paths,
                  CLASSES, features, labels, hidden=hidden, seed=seed,
                  learning_rate=0.0003, batch_size=batch_size)
    model.meta["profile"] = "A"
    model.fit(features, labels, 1)
    return model


def clone_model(model):
    with tempfile.TemporaryDirectory(prefix="zhixun-clone-") as temporary:
        path = Path(temporary) / "checkpoint.npz"
        model.save(path)
        return Model.load(path)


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


def canonical_sha(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def fit_ids_sha(ids):
    raw = json.dumps(list(ids), ensure_ascii=False,
                     separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def config_with(recipe_id, recipe):
    return {"profile": "A", "task": "classification", "classes": CLASSES,
            "hidden": 32, "seed": 42, "learning_rate": 0.003,
            "batch_size": 128, "epochs": 20,
            "training_recipes": {recipe_id: recipe}}


def frozen_recipe(recipe_id=RECIPE_CALIB):
    return copy.deepcopy(CONFIG["training_recipes"][recipe_id])


def tamper_checkpoint(source, destination, mutate):
    """Copy a checkpoint archive, changing only its JSON metadata."""
    with zipfile.ZipFile(source) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    with np.load(source, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["metadata"]))
    mutate(metadata)
    payload = json.dumps(metadata, sort_keys=True, separators=(",", ":"),
                         allow_nan=False)
    with zipfile.ZipFile(destination, "w",
                         compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(entries):
            data = entries[name]
            if name == "metadata.npy":
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, np.array(payload),
                                          allow_pickle=False)
                data = buffer.getvalue()
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o600 << 16
            archive.writestr(info, data)


# ---------------------------------------------------------------------------
# A. Configuration and identity
# ---------------------------------------------------------------------------

class RecipeConfigTests(unittest.TestCase):
    R25_RECIPE_PREFIX = "r25_a_"
    R26_RECIPE_PREFIX = "r26_a_"
    # The frozen R25 A ablation matrix may only change the named single factors.
    R25_ALLOWED_WEIGHT_FORMULAS = {"inverse_sqrt", "inverse_sqrt_gentle", "uniform"}
    R25_ALLOWED_QUOTA_POLICIES = {"class46_heavy", "class46_mild", "class46_mid"}
    R25_ALLOWED_MECHANISM_PATHS = (
        "boundary_hard.enabled", "boundary_hard.temperature",
        "boundary_hard.quota_policy", "class_weights.formula",
        "history_balance", "raw_pool",
    )

    @staticmethod
    def changed_paths(base, candidate, path=""):
        """Dotted paths where two nested JSON values differ (additions included)."""
        if isinstance(base, dict) and isinstance(candidate, dict):
            changes = set()
            for key in set(base) | set(candidate):
                child = "%s.%s" % (path, key) if path else key
                if key not in base or key not in candidate:
                    changes.add(child)
                else:
                    changes |= RecipeConfigTests.changed_paths(
                        base[key], candidate[key], child)
            return changes
        return set() if base == candidate else {path}

    def assert_r25_ablation_is_a_single_factor_derivative(self, recipe_id, recipe,
                                                          frozen_nocalib):
        """R25 registered only frozen single-factor A ablations of R6-nocalib."""
        self.assertEqual("contest.gas-recipe.v1", recipe["format"])
        self.assertEqual(recipe_id, recipe["recipe_id"])
        # Legitimate R25 new fact: each ablation inherits the frozen R6 budget and
        # parent contract bit-for-bit (no hidden/feature/class/seed drift).
        self.assertEqual(frozen_nocalib["budget"], recipe["budget"])
        self.assertEqual(frozen_nocalib["parent_contract"], recipe["parent_contract"])
        mechanisms = recipe["mechanisms"]
        base = frozen_nocalib["mechanisms"]
        self.assertNotIn("calibration", mechanisms)
        self.assertLessEqual(set(mechanisms),
                             {"boundary_hard", "class_weights",
                              "label_smoothing", "history_balance", "raw_pool"})
        changed = self.changed_paths(base, mechanisms)
        for path in sorted(changed):
            self.assertTrue(
                any(path == allowed or path.startswith(allowed + ".")
                    for allowed in self.R25_ALLOWED_MECHANISM_PATHS),
                "unregistered R25 mechanism change: %s in %s" % (path, recipe_id))
        # Class weights stay enabled; only the frozen formulas may be selected.
        weights = mechanisms["class_weights"]
        self.assertIs(True, weights["enabled"])
        self.assertIn(weights["formula"], self.R25_ALLOWED_WEIGHT_FORMULAS)
        boundary = mechanisms["boundary_hard"]
        # The frozen safety fields of the boundary mechanism never move.
        for key in ("seed", "quota_seed", "margin", "weight"):
            self.assertEqual(base["boundary_hard"][key], boundary[key],
                             "%s.%s" % (recipe_id, key))
        self.assertIs(True, boundary["sample_count_unchanged"])
        raw_pool = mechanisms.get("raw_pool")
        if raw_pool is True:
            # Only the registered raw-distribution ablation disables the resample.
            self.assertEqual("r25_a_raw_pool", recipe_id)
            self.assertIs(False, boundary["enabled"])
        else:
            self.assertIsNone(raw_pool)
            self.assertIs(True, boundary["enabled"])
            self.assertTrue(0 < boundary["temperature"] <= 10)
            self.assertIn(boundary["quota_policy"], self.R25_ALLOWED_QUOTA_POLICIES)
        # Any history-balance block must itself be a legal frozen block.
        balance = mechanisms.get("history_balance")
        if balance is not None:
            self.assertIs(True, balance["enabled"])
            self.assertIn(balance["mode"], ("batch_equal", "batch_decay"))
            if balance["mode"] == "batch_decay":
                self.assertTrue(0 < balance["decay"] <= 1)
            else:
                self.assertIsNone(balance["decay"])
            share = balance.get("history_share")
            if share is not None:
                self.assertTrue(0 < share < 1)
            self.assertTrue(balance["causal_note"].strip())
        # select_recipe is the production validator: every registered recipe passes.
        validated = sdk_train.select_recipe(CONFIG, recipe_id)
        self.assertEqual(recipe_id, validated["recipe_id"])
        self.assertEqual(sdk_train.recipe_identity(recipe),
                         sdk_train.recipe_identity(validated))

    def test_two_frozen_variants_exist_with_the_frozen_core_fields(self):
        recipes = CONFIG["training_recipes"]
        # Legitimate R25 new fact: A.json registers the nine frozen r25_a_*
        # single-factor ablations next to the two frozen R6 variants, and the
        # registration set must equal the arms actually wired into train.R25_ARMS.
        r25_ids = {recipe_id for recipe_id in recipes
                   if recipe_id.startswith(self.R25_RECIPE_PREFIX)}
        r26_ids = {recipe_id for recipe_id in recipes
                   if recipe_id.startswith(self.R26_RECIPE_PREFIX)}
        self.assertEqual({RECIPE_CALIB, RECIPE_NOCALIB} | r25_ids | r26_ids, set(recipes))
        self.assertEqual({spec["recipe_id"] for spec in sdk_train.R25_ARMS["A"].values()
                          if spec["recipe_id"].startswith(self.R25_RECIPE_PREFIX)},
                         r25_ids)
        self.assertEqual({spec["recipe_id"] for spec in sdk_train.R26_ARMS["A"].values()
                          if spec["recipe_id"].startswith(self.R26_RECIPE_PREFIX)},
                         r26_ids)
        for recipe_id in (RECIPE_CALIB, RECIPE_NOCALIB):
            with self.subTest(recipe_id=recipe_id):
                recipe = recipes[recipe_id]
                self.assertEqual("contest.gas-recipe.v1", recipe["format"])
                self.assertEqual(recipe_id, recipe["recipe_id"])
                self.assertEqual({"epochs": 5, "learning_rate": 0.003,
                                  "batch_size": 128, "seed": 42},
                                 recipe["budget"])
                self.assertEqual({
                    "profile": "A", "hidden": 32, "feature_count": 128,
                    "class_count": 6, "batch_size": 128, "seed": 42,
                    "classes": CLASSES,
                }, {key: recipe["parent_contract"][key] for key in (
                    "profile", "hidden", "feature_count", "class_count",
                    "batch_size", "seed", "classes")})
                boundary = recipe["mechanisms"]["boundary_hard"]
                self.assertEqual(0.5, boundary["temperature"])
                self.assertEqual("class46_heavy", boundary["quota_policy"])
                self.assertIs(True, boundary["sample_count_unchanged"])
                self.assertIs(True, recipe["mechanisms"]["class_weights"]["enabled"])
                self.assertEqual("inverse_sqrt",
                                 recipe["mechanisms"]["class_weights"]["formula"])
                self.assertEqual(0.05, recipe["mechanisms"]["label_smoothing"]["value"])
                provenance = recipe["provenance"]
                self.assertIn("research_config_sha256", provenance)
                self.assertIn("research_evidence_sha256", provenance)
        calibration = recipes[RECIPE_CALIB]["mechanisms"]["calibration"]
        self.assertEqual({"enabled": True, "kind": "prior_boost", "tau": 0.3,
                          "per_class_tau": {"4": 0.15},
                          "extra_boost": {"6": 1.5}},
                         {key: calibration[key] for key in (
                             "enabled", "kind", "tau", "per_class_tau",
                             "extra_boost")})
        self.assertNotIn("calibration", recipes[RECIPE_NOCALIB]["mechanisms"])
        for recipe_id in sorted(r25_ids):
            with self.subTest(recipe_id=recipe_id):
                self.assert_r25_ablation_is_a_single_factor_derivative(
                    recipe_id, recipes[recipe_id], recipes[RECIPE_NOCALIB])
        for recipe_id in sorted(r26_ids):
            with self.subTest(recipe_id=recipe_id):
                self.assert_r25_ablation_is_a_single_factor_derivative(
                    recipe_id, recipes[recipe_id], recipes["r25_a_hist_limited"])

    def test_legacy_a_json_fields_are_unchanged(self):
        expected = {
            "profile": "A",
            "task": "classification",
            "classes": ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde",
                        "Acetone", "Toluene"],
            "hidden": 32,
            "seed": 42,
            "learning_rate": 0.003,
            "batch_size": 128,
            "epochs": 20,
        }
        self.assertEqual(expected, {key: CONFIG[key] for key in LEGACY_KEYS})
        # The migration may only add the frozen recipe block, the round-2b
        # cross-round history_replay block and the R17 numbers-only step_presets
        # block; nothing was renamed or removed.
        self.assertEqual({"training_recipes", "history_replay", "step_presets"},
                         set(CONFIG) - LEGACY_KEYS)

    def test_select_recipe_returns_a_deep_copy(self):
        config = config_with(RECIPE_CALIB, frozen_recipe())
        selected = sdk_train.select_recipe(config, RECIPE_CALIB)
        self.assertIsNot(selected, config["training_recipes"][RECIPE_CALIB])
        self.assertIsNot(selected["budget"],
                         config["training_recipes"][RECIPE_CALIB]["budget"])
        selected["budget"]["epochs"] = 99
        selected["mechanisms"]["boundary_hard"]["temperature"] = 9.5
        again = sdk_train.select_recipe(config, RECIPE_CALIB)
        self.assertEqual(5, again["budget"]["epochs"])
        self.assertEqual(0.5, again["mechanisms"]["boundary_hard"]["temperature"])
        self.assertEqual(5, config["training_recipes"][RECIPE_CALIB]["budget"]["epochs"])

    def test_select_recipe_rejects_unknown_or_malformed_identity(self):
        cases = [
            (CONFIG, "does-not-exist"),
            ({}, RECIPE_CALIB),
            (CONFIG, ""),
            (CONFIG, 42),
            (config_with(RECIPE_CALIB, dict(frozen_recipe(), format="contest.gas-recipe.v2")),
             RECIPE_CALIB),
            (config_with("other", frozen_recipe()), "other"),
        ]
        for config, recipe_id in cases:
            with self.subTest(recipe_id=recipe_id):
                with self.assertRaises(ValueError):
                    sdk_train.select_recipe(config, recipe_id)

    def test_select_recipe_rejects_out_of_range_budget(self):
        for field, value in (("epochs", 0), ("epochs", 51), ("epochs", True),
                             ("learning_rate", 0), ("learning_rate", 1.5),
                             ("batch_size", 0), ("batch_size", 65537),
                             ("seed", -1), ("seed", 2 ** 32)):
            with self.subTest(field=field, value=value):
                recipe = frozen_recipe()
                recipe["budget"][field] = value
                with self.assertRaises(ValueError):
                    sdk_train.select_recipe(config_with(RECIPE_CALIB, recipe),
                                            RECIPE_CALIB)

    def test_select_recipe_rejects_disabled_boundary_mechanism(self):
        for path, value in ((("enabled",), False),
                            (("temperature",), 0),
                            (("temperature",), 10.5),
                            (("temperature",), True),
                            (("quota_policy",), "balanced"),
                            (("sample_count_unchanged",), False)):
            with self.subTest(path=path, value=value):
                recipe = frozen_recipe()
                target = recipe["mechanisms"]["boundary_hard"]
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                with self.assertRaises(ValueError):
                    sdk_train.select_recipe(config_with(RECIPE_CALIB, recipe),
                                            RECIPE_CALIB)

    def test_select_recipe_rejects_malformed_loss_mechanisms_or_provenance(self):
        mutations = [
            lambda recipe: recipe["mechanisms"]["class_weights"].update(formula="balanced"),
            lambda recipe: recipe["mechanisms"]["class_weights"].update(enabled=False),
            lambda recipe: recipe["mechanisms"]["label_smoothing"].update(enabled=False),
            lambda recipe: recipe["mechanisms"]["label_smoothing"].update(value=1.0),
            lambda recipe: recipe["mechanisms"]["label_smoothing"].update(value=-0.1),
            lambda recipe: recipe["mechanisms"]["label_smoothing"].update(value="0.05"),
            lambda recipe: recipe.pop("provenance"),
            lambda recipe: recipe["provenance"].update(research_config_sha256=7),
            lambda recipe: recipe["provenance"].pop("research_evidence_sha256"),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                recipe = frozen_recipe()
                mutate(recipe)
                with self.assertRaises(ValueError):
                    sdk_train.select_recipe(config_with(RECIPE_CALIB, recipe),
                                            RECIPE_CALIB)

    def test_select_recipe_rejects_malformed_calibration_block(self):
        mutations = [
            lambda calibration: calibration.update(kind="softmax"),
            lambda calibration: calibration.update(tau=-0.1),
            lambda calibration: calibration.update(tau=2.1),
            lambda calibration: calibration.update(per_class_tau={"7": 0.1}),
            lambda calibration: calibration.update(extra_boost={"4": -1.0}),
            lambda calibration: calibration.pop("causal_note"),
            lambda calibration: calibration.update(enabled=False),
        ]
        for index, mutate in enumerate(mutations):
            with self.subTest(mutation=index):
                recipe = frozen_recipe()
                mutate(recipe["mechanisms"]["calibration"])
                with self.assertRaises(ValueError):
                    sdk_train.select_recipe(config_with(RECIPE_CALIB, recipe),
                                            RECIPE_CALIB)

    def test_recipe_identity_is_deterministic_and_timestamp_free(self):
        recipe = frozen_recipe()
        identity = sdk_train.recipe_identity(recipe)
        self.assertEqual(identity, sdk_train.recipe_identity(copy.deepcopy(recipe)))
        self.assertEqual(json.dumps(identity, sort_keys=True),
                         json.dumps(sdk_train.recipe_identity(recipe), sort_keys=True))
        self.assertEqual(canonical_sha(recipe), identity["recipe_sha256"])
        self.assertEqual({
            "epochs": 5, "learning_rate": 0.003, "batch_size": 128, "seed": 42,
        }, identity["budget"])
        self.assertEqual(RECIPE_CALIB, identity["recipe_id"])
        self.assertEqual("contest.gas-recipe.v1", identity["format"])
        self.assertEqual({"enabled": True, "kind": "prior_boost", "tau": 0.3,
                          "per_class_tau": {"4": 0.15},
                          "extra_boost": {"6": 1.5}},
                         identity["mechanisms"]["calibration"])

        def walk(value, path=""):
            if isinstance(value, dict):
                for key, child in value.items():
                    lowered = str(key).lower()
                    self.assertNotIn("timestamp", lowered, path)
                    self.assertNotIn("created_at", lowered, path)
                    self.assertFalse(lowered.endswith("_utc"), path)
                    walk(child, path + "/" + str(key))
            elif isinstance(value, list):
                for index, child in enumerate(value):
                    walk(child, path + "/%d" % index)
            elif isinstance(value, str):
                self.assertNotRegex(value, r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}",
                                    path)

        walk(identity)

    def test_the_two_variants_have_distinct_identities(self):
        calibrated = sdk_train.recipe_identity(frozen_recipe(RECIPE_CALIB))
        uncalibrated = sdk_train.recipe_identity(frozen_recipe(RECIPE_NOCALIB))
        self.assertNotEqual(calibrated["recipe_sha256"],
                            uncalibrated["recipe_sha256"])
        self.assertNotEqual(calibrated["recipe_id"], uncalibrated["recipe_id"])
        self.assertIsNotNone(calibrated["mechanisms"]["calibration"])
        self.assertIsNone(uncalibrated["mechanisms"]["calibration"])
        for shared in ("boundary_hard", "class_weights", "label_smoothing"):
            self.assertEqual(calibrated["mechanisms"][shared],
                             uncalibrated["mechanisms"][shared])
        self.assertEqual(calibrated["budget"], uncalibrated["budget"])

    def test_delivery_manifest_gas_recipe_policy_and_a_json_digest_match(self):
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        policy = manifest["policy"]["gas_recipe"]
        self.assertEqual("CONTEST_GAS_RECIPE", policy["env"])
        self.assertEqual("legacy", policy["default"])
        self.assertEqual(["legacy", RECIPE_CALIB, RECIPE_NOCALIB],
                         policy["allowed"])
        self.assertEqual("platform_sdk/contest_submission.py:gas_recipe_switch",
                         policy["read_at"])
        self.assertEqual("platform_sdk/baselines/configs/A.json:training_recipes",
                         policy["frozen_in"])
        self.assertEqual("legacy",
                         manifest["policy"]["consistency"]["source_gas_recipe_default"])
        # R25 grows the frozen runtime inventory 33 -> 35 (r25_strategy.py +
        # r25-risk.json); R27 -> 37 (r27_aux + numpy_family); R28 -> 39
        # (aux_family + r28_bearing_family); R30 -> 40 (on_demand.py).  The
        # manifest is re-rendered by the release owner.
        self.assertEqual(40, len(manifest["source_files"]))
        self.assertIn("platform_sdk/baselines/history.py", manifest["source_files"])
        history_digest = hashlib.sha256(
            (SDK_ROOT / "baselines" / "history.py").read_bytes()).hexdigest()
        self.assertEqual(history_digest,
                         manifest["source_files"]["platform_sdk/baselines/history.py"])
        history = manifest["policy"]["gas_history"]
        self.assertEqual("CONTEST_GAS_HISTORY", history["env"])
        self.assertEqual("off", history["default"])
        self.assertEqual(["off", "state"], history["allowed"])
        self.assertEqual("platform_sdk/contest_submission.py:history_switch",
                         history["read_at"])
        self.assertEqual("platform_sdk/baselines/configs/A.json:history_replay",
                         history["frozen_in"])
        self.assertEqual("off",
                         manifest["policy"]["consistency"]["source_gas_history_default"])
        digest = hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest()
        self.assertEqual(digest,
                         manifest["source_files"]["platform_sdk/baselines/configs/A.json"])
        self.assertEqual(digest,
                         manifest["config_files"]["platform_sdk/baselines/configs/A.json"]["sha256"])
        source = (SDK_ROOT / "contest_submission.py").read_text(encoding="utf-8")
        self.assertIn('GAS_RECIPE_ENV = "CONTEST_GAS_RECIPE"', source)
        self.assertIn('GAS_RECIPES = ("legacy", "r6_boundary_hard", '
                      '"r6_boundary_hard_nocalib")', source)
        self.assertIn("def gas_recipe_switch():", source)
        self.assertIn("def training_recipe_for(dataset, policy):", source)
        self.assertIn("def round_policy():", source)
        self.assertIn('HISTORY_ENV = "CONTEST_GAS_HISTORY"', source)
        self.assertIn('HISTORY_MODES = ("off", "state")', source)
        self.assertIn("def history_switch():", source)
        self.assertIn("def history_policy_for(dataset, policy):", source)


# ---------------------------------------------------------------------------
# B. Numerical equivalence with the research implementation
# ---------------------------------------------------------------------------

class ResearchEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x, cls.y = synthetic_xy()
        cls.parent = gas_parent(cls.x, cls.y)

    def test_class_weights_match_mlp_head_strategy(self):
        vector, record = sdk_train.class_weight_vector(
            self.y, {"formula": "inverse_sqrt"})
        expected = research_fit.class_weights_from_labels(
            [int(value) + 1 for value in self.y], "inverse_sqrt_balanced")
        self.assertEqual([round(float(value), 12)
                          for value in expected["normalized_weights"].values()],
                         vector)
        self.assertEqual(expected["class_counts"], record["class_counts"])
        self.assertEqual(expected["n_samples"], record["n_samples"])
        self.assertEqual(vector, record["normalized_vector"])
        research_vector, research_record = research_stream._normalized_class_weights(
            {"formula": "inverse_sqrt"}, [int(value) + 1 for value in self.y])
        self.assertEqual(vector, research_record["normalized_vector"])
        self.assertEqual(
            [round(float(value), 12) for value in research_vector], vector)

    def test_class_weights_keep_absent_classes_at_one_like_research(self):
        labels = np.where(self.y == 2, 3, self.y)  # class index 2 never occurs
        vector, record = sdk_train.class_weight_vector(
            labels, {"formula": "inverse_sqrt"})
        self.assertEqual(0, record["class_counts"]["3"])
        self.assertEqual(1.0, vector[2])
        research_vector, research_record = research_stream._normalized_class_weights(
            {"formula": "inverse_sqrt"}, [int(value) + 1 for value in labels])
        self.assertEqual(1.0, research_vector[2])
        self.assertEqual(vector, research_record["normalized_vector"])

    def test_prior_boost_matches_stream_driver(self):
        for prior in ([0.175, 0.188, 0.161, 0.168, 0.134, 0.170],
                      [1 / 6.0] * 6,
                      [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]):
            with self.subTest(prior=prior):
                self.assertEqual(
                    research_stream._prior_boost_vector(CALIBRATION, prior),
                    sdk_train.prior_boost_vector(CALIBRATION, prior))

    def test_build_calibration_boost_equals_research_formula(self):
        counts = [int(np.sum(self.y == index)) for index in range(len(CLASSES))]
        prior = [count / len(self.y) for count in counts]
        expected = research_stream._prior_boost_vector(CALIBRATION, prior)
        record = sdk_train.build_calibration(self.y, CALIBRATION)
        self.assertEqual([round(float(value), 12) for value in expected],
                         record["boost"])
        self.assertEqual([round(value, 12) for value in prior],
                         record["fit_prior"])
        self.assertEqual(len(CLASSES), len(record["boost"]))
        self.assertTrue(all(value > 0 for value in record["boost"]))
        self.assertEqual("contest.prior-boost.v1", record["format"])
        self.assertEqual("prior_boost", record["kind"])

    def test_class46_quota_counts_and_order_match_research(self):
        samples = [type("FitSample", (), {"label": int(value) + 1,
                                          "sample_id": str(index)})()
                   for index, value in enumerate(self.y.tolist())]
        research_rows = research_stream._replay_fit_samples(samples, "class46_heavy")
        research_counts = {str(label): 0 for label in range(1, len(CLASSES) + 1)}
        for sample in research_rows:
            research_counts[str(sample.label)] += 1
        by_class = {label: [] for label in range(len(CLASSES))}
        for index, label in enumerate(self.y.tolist()):
            by_class[int(label)].append(index)
        sdk_rows = sdk_train.replay_fit_indices(by_class, "class46_heavy")
        sdk_counts = {str(label + 1): int(np.sum(self.y[sdk_rows] == label))
                      for label in range(len(CLASSES))}
        self.assertEqual(research_counts, sdk_counts)
        self.assertEqual(len(self.y), len(sdk_rows))
        self.assertEqual([int(sample.sample_id) for sample in research_rows],
                         sdk_rows)

    def test_class46_quota_without_class6_preserves_the_counts(self):
        labels = np.array([0, 1, 2, 3, 4] * 10)
        samples = [type("FitSample", (), {"label": int(value) + 1,
                                          "sample_id": str(index)})()
                   for index, value in enumerate(labels.tolist())]
        research_rows = research_stream._replay_fit_samples(samples, "class46_heavy")
        research_counts = {str(label): 0 for label in range(1, len(CLASSES) + 1)}
        for sample in research_rows:
            research_counts[str(sample.label)] += 1
        self.assertEqual([int(sample.sample_id) for sample in samples],
                         [int(sample.sample_id) for sample in research_rows])
        by_class = {label: [] for label in range(len(CLASSES))}
        for index, label in enumerate(labels.tolist()):
            by_class[int(label)].append(index)
        sdk_rows = sdk_train.replay_fit_indices(by_class, "class46_heavy")
        sdk_counts = {str(label + 1): int(np.sum(labels[sdk_rows] == label))
                      for label in range(len(CLASSES))}
        self.assertEqual(research_counts, sdk_counts)
        self.assertEqual(len(labels), len(sdk_rows))

    def test_boundary_hard_selection_matches_the_research_arithmetic(self):
        probabilities = self.parent.predict(self.x)
        rows = np.arange(len(self.y))
        p_true = probabilities[rows, self.y]
        masked = probabilities.copy()
        masked[rows, self.y] = -np.inf
        margin = p_true - masked.max(axis=1)
        weights = np.exp(-np.clip(margin, -8.0, 8.0) / BOUNDARY_SPEC["temperature"])
        samples = [type("FitSample", (), {"label": int(value) + 1,
                                          "sample_id": str(index)})()
                   for index, value in enumerate(self.y.tolist())]
        quota_rows = research_stream._replay_fit_samples(samples, "class46_heavy")
        from collections import Counter
        quotas = Counter(int(sample.label) for sample in quota_rows)
        by_class = {label: [] for label in range(len(CLASSES))}
        for index, label in enumerate(self.y.tolist()):
            by_class[int(label)].append(index)
        rng = np.random.default_rng(np.random.SeedSequence([42, 20261114]))
        expected = []
        for label in range(len(CLASSES)):
            indices = by_class[label]
            need = int(quotas.get(label + 1, 0))
            if not indices or need <= 0:
                continue
            probability = weights[indices]
            probability = probability / probability.sum()
            picks = rng.choice(indices, size=need, replace=need > len(indices),
                               p=probability)
            expected.extend(int(index) for index in picks)
        selected, record = sdk_train.boundary_hard_fit_indices(
            self.parent, self.x, self.y, BOUNDARY_SPEC)
        self.assertEqual(expected, selected)
        self.assertEqual(len(self.y), record["n_before"])
        self.assertEqual(len(self.y), record["n_after"])
        self.assertEqual("boundary_hard_v1", record["kind"])
        self.assertEqual(float(margin.mean()), record["margin_stats"]["mean"])
        self.assertEqual(int(Counter(self.y[selected].tolist())[0]),
                         record["class_counts_after"]["1"])
        self.assertEqual(42, record["seed"][0])

    def test_boundary_hard_selection_is_deterministic(self):
        first, first_record = sdk_train.boundary_hard_fit_indices(
            self.parent, self.x, self.y, BOUNDARY_SPEC)
        second, second_record = sdk_train.boundary_hard_fit_indices(
            self.parent, self.x, self.y, BOUNDARY_SPEC)
        self.assertEqual(first, second)
        self.assertEqual(first_record, second_record)
        self.assertEqual(len(self.y), len(first))
        self.assertTrue(all(0 <= index < len(self.y) for index in first))

    def test_fit_recipe_matches_research_for_one_epoch(self):
        vector, _ = sdk_train.class_weight_vector(self.y, {"formula": "inverse_sqrt"})
        research_model = clone_model(self.parent)
        sdk_model = clone_model(self.parent)
        research = research_fit.fit_full_layer_weighted(
            research_model, [[float(value) for value in row] for row in self.x],
            [int(value) + 1 for value in self.y], class_weights=vector,
            epochs=1, label_smoothing=0.05)
        result = sdk_model.fit_recipe(self.x, self.y, 1, class_weights=vector,
                                      label_smoothing=0.05)
        self.assertEqual(research["epoch_losses"], result["epoch_losses"])
        for name in ("w1", "b1", "w2", "b2"):
            with self.subTest(tensor=name):
                self.assertTrue(np.array_equal(research_model.params[name],
                                               sdk_model.params[name]))
                self.assertTrue(np.array_equal(research_model.first[name],
                                               sdk_model.first[name]))
                self.assertTrue(np.array_equal(research_model.second[name],
                                               sdk_model.second[name]))
        self.assertEqual(research_model.meta["steps"], sdk_model.meta["steps"])
        self.assertEqual(research_model.meta["epochs"], sdk_model.meta["epochs"])
        self.assertEqual(research["steps_after"], result["steps_after"])
        self.assertEqual([float(value) for value in vector], result["class_weights"])
        self.assertEqual(0.05, result["label_smoothing"])

    def test_fit_recipe_matches_research_for_two_epochs(self):
        vector, _ = sdk_train.class_weight_vector(self.y, {"formula": "inverse_sqrt"})
        research_model = clone_model(self.parent)
        sdk_model = clone_model(self.parent)
        research = research_fit.fit_full_layer_weighted(
            research_model, [[float(value) for value in row] for row in self.x],
            [int(value) + 1 for value in self.y], class_weights=vector,
            epochs=2, label_smoothing=0.05)
        result = sdk_model.fit_recipe(self.x, self.y, 2, class_weights=vector,
                                      label_smoothing=0.05)
        self.assertEqual(research["epoch_losses"], result["epoch_losses"])
        for name in ("w1", "b1", "w2", "b2"):
            with self.subTest(tensor=name):
                self.assertTrue(np.array_equal(research_model.params[name],
                                               sdk_model.params[name]))
        self.assertEqual(research_model.meta["steps"], sdk_model.meta["steps"])
        self.assertEqual(self.parent.meta["steps"] + 2 * math.ceil(
            len(self.y) / BATCH), sdk_model.meta["steps"])

    def test_fit_recipe_rejects_invalid_arguments(self):
        vector, _ = sdk_train.class_weight_vector(self.y, {"formula": "inverse_sqrt"})
        cases = [
            {"epochs": 0},
            {"epochs": 1, "label_smoothing": 1.0},
            {"epochs": 1, "label_smoothing": -0.5},
            {"epochs": 1, "class_weights": vector[:-1]},
            {"epochs": 1, "class_weights": [-1.0] + vector[1:]},
        ]
        for case in cases:
            kwargs = dict(case)
            with self.subTest(case=case):
                model = clone_model(self.parent)
                with self.assertRaises(ValueError):
                    model.fit_recipe(self.x, self.y, kwargs.pop("epochs"), **kwargs)

    def test_calibrated_predict_matches_research_log_space(self):
        calibration = sdk_train.build_calibration(self.y, CALIBRATION)
        model = clone_model(self.parent)
        model.meta["predict_calibration"] = copy.deepcopy(calibration)
        model.validate()
        actual = model.predict(self.x)
        raw = self.parent.predict(self.x)
        boost = np.asarray(calibration["boost"], dtype=np.float64)
        log_probabilities = np.log(np.maximum(raw, 1e-300)) + np.log(boost)[None, :]
        log_probabilities -= log_probabilities.max(axis=1, keepdims=True)
        expected = np.exp(log_probabilities)
        expected /= expected.sum(axis=1, keepdims=True)
        self.assertTrue(np.array_equal(actual, expected))
        self.assertEqual(0.0, float(np.max(np.abs(actual - expected))))
        self.assertEqual(6, len(calibration["boost"]))
        self.assertTrue(all(value > 0 for value in calibration["boost"]))
        self.assertTrue(np.allclose(actual.sum(axis=1), 1.0, rtol=0, atol=1e-12))


@unittest.skipUnless(OFFICIAL_A is not None and EVIDENCE_PATH.is_file(),
                     "official A package or round-2 equivalence evidence is absent")
class OfficialPackageEquivalenceTests(unittest.TestCase):
    """Pin the exact numbers recorded in the round-2 equivalence evidence."""

    @classmethod
    def setUpClass(cls):
        cls.parent = Model.load(OFFICIAL_A / "checkpoint.npz")
        cls.train = read_dataset(OFFICIAL_A / "public" / "train.jsonl",
                                 "classification", cls.parent.meta["classes"])
        cls.evidence = json.loads(EVIDENCE_PATH.read_text(encoding="utf-8"))
        cls.prior = [0.175, 0.188, 0.161, 0.168, 0.134, 0.170]

    def test_quota_prior_boost_and_calibration_match_recorded_evidence(self):
        y = np.asarray(self.train["y"], dtype=np.int64)
        by_class = {label: [] for label in range(len(CLASSES))}
        for index, label in enumerate(y.tolist()):
            by_class[int(label)].append(index)
        rows = sdk_train.replay_fit_indices(by_class, "class46_heavy")
        counts = {str(label + 1): int(np.sum(y[rows] == label))
                  for label in range(len(CLASSES))}
        self.assertEqual(self.evidence["quota_counts"]["sdk"], counts)
        self.assertEqual(self.evidence["prior_boost"]["sdk"],
                         sdk_train.prior_boost_vector(CALIBRATION, self.prior))
        calibration = sdk_train.build_calibration(y, CALIBRATION)
        self.assertEqual(self.evidence["calibration_detail"]["boost"],
                         calibration["boost"])

    def test_fit_loss_and_boundary_detail_match_recorded_evidence(self):
        y = np.asarray(self.train["y"], dtype=np.int64)
        vector, record = sdk_train.class_weight_vector(
            y, {"formula": "inverse_sqrt"})
        model = Model.load(OFFICIAL_A / "checkpoint.npz")
        result = model.fit_recipe(self.train["x"], y, 1, class_weights=vector,
                                  label_smoothing=0.05)
        self.assertEqual(self.evidence["fit_recipe_detail"]["sdk_loss"],
                         result["epoch_losses"])
        _, detail = sdk_train.boundary_hard_fit_indices(
            self.parent, self.train["x"], y, BOUNDARY_SPEC)
        self.assertEqual(self.evidence["boundary_detail"]["n"], detail["n_before"])
        self.assertEqual(self.evidence["boundary_detail"]["counts"],
                         detail["class_counts_after"])
        self.assertEqual(self.evidence["boundary_detail"]["margin_mean_sdk"],
                         detail["margin_stats"]["mean"])


# ---------------------------------------------------------------------------
# C. Training and artefacts
# ---------------------------------------------------------------------------

class TrainingArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._temporary = tempfile.TemporaryDirectory(prefix="zhixun-gas-recipe-")
        cls.tmp = Path(cls._temporary.name)
        features, labels = synthetic_xy()
        cls.train_path = cls.tmp / "train.jsonl"
        cls.validation_path = cls.tmp / "validation.jsonl"
        write_dataset(cls.train_path, features, labels, "s")
        write_dataset(cls.validation_path, features[:60], labels[:60], "v")
        cls.train = read_dataset(cls.train_path, "classification", CLASSES)
        cls.validation = read_dataset(cls.validation_path, "classification", CLASSES)
        cls.parent = gas_parent(cls.train["x"], cls.train["y"],
                                paths=cls.train["paths"])
        cls.parent_path = cls.tmp / "parent.npz"
        cls.parent.save(cls.parent_path)
        cls.parent_sha = checkpoint_digest(cls.parent_path)

        def arm(name, **kwargs):
            output = cls.tmp / name
            resume = kwargs.pop("resume", cls.parent_path)
            report = sdk_train.train_run(
                "A", cls.train_path, cls.validation_path, output,
                resume=resume, stage_id="unit-" + name, **kwargs)
            return {"report": report, "output": output,
                    "model": Model.load(output / "checkpoint.npz")}

        cls.legacy_a = arm("legacy-a", epochs=1, learning_rate=0.0003)
        cls.legacy_b = arm("legacy-b", epochs=1, learning_rate=0.0003)
        cls.nocalib = arm("nocalib", recipe_id=RECIPE_NOCALIB)
        cls.calib = arm("calib", recipe_id=RECIPE_CALIB)
        cls.calib_parent_nocalib = arm(
            "calib-parent-nocalib", resume=cls.calib["output"] / "checkpoint.npz",
            recipe_id=RECIPE_NOCALIB)

    @classmethod
    def tearDownClass(cls):
        cls._temporary.cleanup()

    def test_legacy_training_is_deterministic_and_stays_legacy(self):
        first, second = self.legacy_a, self.legacy_b
        self.assertEqual(checkpoint_digest(first["output"] / "checkpoint.npz"),
                         checkpoint_digest(second["output"] / "checkpoint.npz"))
        ignored = ("training_seconds", "created_at", "stage_id")
        self.assertEqual({key: value for key, value in first["report"].items()
                          if key not in ignored},
                         {key: value for key, value in second["report"].items()
                          if key not in ignored})
        self.assertNotIn("training_recipe", first["report"])
        self.assertNotIn("history_fit", first["report"])
        self.assertNotIn("history.py", first["report"]["source_sha256"])
        self.assertNotIn("predict_calibration", first["model"].meta)
        self.assertEqual(math.ceil(len(self.train["ids"]) / BATCH),
                         first["report"]["final_steps"]
                         - first["report"]["initial_steps"])
        self.assertEqual(self.parent_sha, checkpoint_digest(self.parent_path))
        history = (first["output"] / "history.jsonl").read_text(
            encoding="utf-8").splitlines()
        self.assertEqual(1, len(history))
        self.assertEqual(first["report"]["validation_after"],
                         sdk_train.metrics(first["model"], self.validation))

    def test_nocalib_recipe_records_sampling_loss_and_frozen_steps(self):
        recipe = frozen_recipe(RECIPE_NOCALIB)
        report = self.nocalib["report"]
        training = report["training_recipe"]
        self.assertEqual(RECIPE_NOCALIB, training["identity"]["recipe_id"])
        self.assertEqual(math.ceil(len(self.train["ids"]) / BATCH) * 5,
                         report["final_steps"] - report["initial_steps"])
        fit = training["fit"]
        self.assertEqual(len(self.train["ids"]), fit["n_samples"])
        self.assertIs(True, fit["sample_count_unchanged"])
        self.assertEqual(len(self.train["ids"]), sum(fit["class_counts"].values()))
        self.assertEqual(set(str(index + 1) for index in range(len(CLASSES))),
                         set(fit["class_counts"]))
        selected, _ = sdk_train.boundary_hard_fit_indices(
            self.parent, self.train["x"], self.train["y"],
            recipe["mechanisms"]["boundary_hard"])
        self.assertEqual(fit["fit_ids_sha256"],
                         fit_ids_sha([self.train["ids"][index] for index in selected]))
        resample = fit["resample"]
        self.assertEqual("boundary_hard_v1", resample["kind"])
        self.assertEqual(len(self.train["ids"]), resample["n_before"])
        self.assertEqual(len(self.train["ids"]), resample["n_after"])
        self.assertEqual(len(self.train["ids"]),
                         sum(resample["class_quotas"].values()))
        self.assertIs(True, resample["sample_count_unchanged"])
        self.assertEqual([42, 20261114], resample["seed"])
        self.assertEqual(len(CLASSES), len(fit["class_weights"]["normalized_vector"]))
        self.assertEqual(1.0, fit["class_weights"]["mean_normalized"])
        self.assertIsNone(training["calibration"])
        self.assertIsNone(training["calibration_boost_sha256"])
        self.assertIs(False, training["parent_calibration_present"])
        self.assertNotIn("predict_calibration", self.nocalib["model"].meta)

    def test_calib_recipe_stores_the_frozen_priors_in_the_candidate(self):
        recipe = frozen_recipe(RECIPE_CALIB)
        report = self.calib["report"]
        training = report["training_recipe"]
        selected, _ = sdk_train.boundary_hard_fit_indices(
            self.parent, self.train["x"], self.train["y"],
            recipe["mechanisms"]["boundary_hard"])
        expected = sdk_train.build_calibration(
            self.train["y"][selected], recipe["mechanisms"]["calibration"])
        model = self.calib["model"]
        self.assertEqual(expected, training["calibration"])
        self.assertEqual(expected, model.meta["predict_calibration"])
        self.assertEqual(expected["boost"], model.meta["predict_calibration"]["boost"])
        self.assertEqual(6, len(model.meta["predict_calibration"]["boost"]))
        self.assertTrue(all(value > 0
                            for value in model.meta["predict_calibration"]["boost"]))
        self.assertEqual(sdk_train.calibration_boost_sha256(expected),
                         training["calibration_boost_sha256"])
        self.assertIs(False, training["parent_calibration_present"])
        self.assertEqual(math.ceil(len(self.train["ids"]) / BATCH) * 5,
                         report["final_steps"] - report["initial_steps"])

    def test_calibrated_checkpoint_reload_is_identical_and_metrics_consistent(self):
        model = self.calib["model"]
        reloaded = Model.load(self.calib["output"] / "checkpoint.npz")
        self.assertTrue(np.array_equal(reloaded.predict(self.validation["x"]),
                                       model.predict(self.validation["x"])))
        self.assertEqual(self.calib["report"]["validation_after"],
                         sdk_train.metrics(reloaded, self.validation))
        plain = clone_model(model)
        plain.meta.pop("predict_calibration")
        plain.validate()
        self.assertFalse(np.array_equal(plain.predict(self.validation["x"]),
                                        model.predict(self.validation["x"])))
        self.assertTrue(np.allclose(reloaded.predict(self.validation["x"]).sum(axis=1),
                                    1.0, rtol=0, atol=1e-12))

    def test_calibrated_parent_then_nocalib_clears_calibration(self):
        report = self.calib_parent_nocalib["report"]
        training = report["training_recipe"]
        self.assertIs(True, training["parent_calibration_present"])
        self.assertIsNone(training["calibration"])
        self.assertIsNone(training["calibration_boost_sha256"])
        self.assertNotIn("predict_calibration",
                         self.calib_parent_nocalib["model"].meta)

    def test_recipe_requires_resume_and_rejects_frozen_budget_overrides(self):
        with self.assertRaisesRegex(ValueError, "continue from the platform parent"):
            sdk_train.train_run("A", self.train_path, self.validation_path,
                                self.tmp / "no-resume", recipe_id=RECIPE_CALIB)
        for overrides in ({"epochs": 6}, {"learning_rate": 0.01},
                          {"batch_size": 64}, {"seed": 43}):
            with self.subTest(overrides=overrides):
                output = self.tmp / ("override-" + "_".join(overrides))
                with self.assertRaises(ValueError):
                    sdk_train.train_run("A", self.train_path,
                                        self.validation_path, output,
                                        resume=self.parent_path,
                                        recipe_id=RECIPE_CALIB, **overrides)

    def test_recipe_rejects_a_non_a_profile_even_if_recipes_are_present(self):
        config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        config["profile"] = "B"
        config_path = self.tmp / "B-with-recipes.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "profile A classification"):
            sdk_train.train_run(str(config_path), self.train_path,
                                self.validation_path, self.tmp / "wrong-profile",
                                resume=self.parent_path, recipe_id=RECIPE_CALIB)

    def test_recipe_rejects_a_parent_contract_mismatch(self):
        bad_batch = gas_parent(self.train["x"], self.train["y"],
                               paths=self.train["paths"], batch_size=64)
        bad_batch_path = self.tmp / "parent-batch64.npz"
        bad_batch.save(bad_batch_path)
        with self.assertRaisesRegex(ValueError, "batch size"):
            sdk_train.train_run("A", self.train_path, self.validation_path,
                                self.tmp / "bad-batch", resume=bad_batch_path,
                                recipe_id=RECIPE_CALIB)
        bad_profile = gas_parent(self.train["x"], self.train["y"],
                                 paths=self.train["paths"])
        bad_profile.meta["profile"] = "B"
        bad_profile.save(self.tmp / "parent-profile-b.npz")
        with self.assertRaisesRegex(ValueError, "profile"):
            sdk_train.train_run("A", self.train_path, self.validation_path,
                                self.tmp / "bad-profile",
                                resume=self.tmp / "parent-profile-b.npz",
                                recipe_id=RECIPE_CALIB)

    def test_malformed_prediction_calibration_is_rejected_on_load(self):
        source = self.calib["output"] / "checkpoint.npz"
        cases = {
            "negative-boost": lambda meta: meta["predict_calibration"].update(
                boost=[1.0, 1.0, 1.0, 1.0, 1.0, -1.0]),
            "short-boost": lambda meta: meta["predict_calibration"].update(
                boost=[1.0, 1.0, 1.0, 1.0]),
            "wrong-kind": lambda meta: meta["predict_calibration"].update(
                kind="softmax"),
            "wrong-format": lambda meta: meta["predict_calibration"].update(
                format="contest.calibration.v0"),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                target = self.tmp / ("tampered-" + name + ".npz")
                tamper_checkpoint(source, target, mutate)
                with self.assertRaises(ValueError):
                    Model.load(target)


if __name__ == "__main__":
    unittest.main()
