"""T3 regression coverage: frozen delivery entry, identity manifest and Git review.

No network, no docker, no A-package raw data.  Checks (``unittest`` only):

* the stored ``platform_sdk/delivery-identity.json`` equals a recomputation
  from the current working tree (i.e. ``delivery_identity.py --check`` passes)
  and is byte-deterministic (no timestamp drift);
* the official SDK 1.0.2 files still equal the pristine sha256 expectations
  pinned from the first-round SDK source archive;
* ``source_files`` and the Dockerfile COPY instructions cover each other in
  both directions, including directory recursion, and never include
  data/outputs/secrets/``*.npz``;
* the source policy defaults (legacy / thinking 0 / decision tokens 256) and
  the Dockerfile ``TRAINING_POLICY`` wiring agree with the manifest;
* the submission module still declares ``train``/``predict``/``TASKS`` and the
  protocol / SDK version of the installed ``contest_harness`` package;
* ``.gitignore`` excludes dynamic outputs/data/secrets but keeps source,
  configs, tests and ``platform_sdk`` sources versionable.

Run from the repository root (PowerShell)::

    $env:PYTHONUTF8 = '1'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    .\\.venv\\Scripts\\python.exe -m unittest tests.unit.test_platform_delivery_identity -v
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from unittest.mock import patch

# Importing platform_sdk modules must not create __pycache__ under the image
# COPY sources; delivery identity is about source bytes, not interpreter caches.
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
PLATFORM_SDK = REPO_ROOT / "platform_sdk"
SDK_ROOT = PLATFORM_SDK / "sdk"
MANIFEST_PATH = PLATFORM_SDK / "delivery-identity.json"
DOCKERFILE = PLATFORM_SDK / "Dockerfile"
GITIGNORE = REPO_ROOT / ".gitignore"

sys.path.insert(0, str(PLATFORM_SDK))
import delivery_identity as di  # noqa: E402


def read_text(path):
    return Path(path).read_text(encoding="utf-8")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_check_ignore(path):
    """0 = ignored, 1 = not ignored, 128/other = git unavailable/error."""
    result = subprocess.run(
        ["git", "check-ignore", "-q", "--", path], cwd=str(REPO_ROOT),
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    return result.returncode


def parse_copy_instructions_independently():
    """Second, simple implementation of the Dockerfile COPY parser for the test."""
    logical = []
    buffer = ""
    for raw in read_text(DOCKERFILE).splitlines():
        stripped = raw.strip()
        if not buffer and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buffer += stripped[:-1] + " "
            continue
        buffer += stripped
        logical.append(buffer)
        buffer = ""
    if buffer:
        logical.append(buffer)
    instructions = []
    for line in logical:
        tokens = line.split()
        if tokens and tokens[0].upper() == "COPY":
            arguments = tokens[1:]
            instructions.append((arguments[:-1], arguments[-1]))
    return instructions


def dockerfile_copy_set():
    copied = set()
    for sources, _destination in parse_copy_instructions_independently():
        for source in sources:
            target = PLATFORM_SDK / source
            if target.is_dir():
                for child in target.rglob("*"):
                    if (child.is_file()
                            and not di._is_build_artifact(child)):
                        copied.add("platform_sdk/"
                                   + child.relative_to(PLATFORM_SDK).as_posix())
            else:
                copied.add("platform_sdk/" + Path(source).as_posix())
    return copied


def manifest_sdk_paths(manifest):
    return set((manifest.get("sdk_pristine") or {}).get("files") or {})


def no_forbidden_manifest_paths(testcase, manifest):
    for section in ("source_files", "config_files"):
        for path in manifest.get(section) or {}:
            testcase.assertFalse(di._is_forbidden_path(path),
                                 "forbidden %s entry: %s" % (section, path))
    for path in manifest_sdk_paths(manifest):
        testcase.assertFalse(di._is_forbidden_path(path),
                             "forbidden sdk_pristine entry: %s" % path)
    dependency = manifest.get("dependency") or {}
    for key in ("requirements_lock", "sdk_pyproject"):
        testcase.assertFalse(
            di._is_forbidden_path((dependency.get(key) or {}).get("path", "")),
            "forbidden dependency entry: %s" % key)
    serialized = json.dumps(manifest, ensure_ascii=False)
    testcase.assertNotRegex(serialized, r"[A-Za-z]:[\\/]",
                            "manifest must not contain Windows host paths")


class ManifestRecomputeTests(unittest.TestCase):
    """The frozen delivery must match current source and recorded provenance."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = di.load_manifest(MANIFEST_PATH)

    def test_stored_manifest_equals_recomputation(self):
        generated = di.build_manifest(
            self.manifest["sdk_pristine"]["files"],
            self.manifest["sdk_pristine"].get("provenance"),
            git_provenance=self.manifest["git"])
        diff = di.diff_manifests(self.manifest, generated)
        self.assertEqual([], diff["added"], diff)
        self.assertEqual([], diff["removed"], diff)
        self.assertEqual([], diff["changed"], diff)
        self.assertEqual(self.manifest, generated)

    def test_check_reports_no_drift(self):
        report = di.check_manifest()
        self.assertTrue(report["ok"],
                        "delivery identity check failed: %r" % report["problems"])
        self.assertEqual({"added": [], "removed": [], "changed": []},
                         report["drift"])
        self.assertEqual(40, len(self.manifest["source_files"]))

    def test_git_provenance_is_live_for_a_tracked_manifest(self):
        # Legitimate new fact: the repository now has commits, so the frozen
        # manifest records the real tracked Git state instead of the R18
        # "unversioned_no_commits" placeholder.  Two protections stay:
        #   * a tracked manifest is checked against the live Git state, so a
        #     changed HEAD is reported as delivery drift (never silently kept);
        #   * an unversioned (historical R18) manifest still preserves its own
        #     recorded provenance during a source check.
        live_git = {"status": "tracked", "commit": "a" * 40,
                    "tracked_file_count": 570}
        with patch.object(di, "git_state", return_value=live_git):
            report = di.check_manifest()
            self.assertFalse(report["ok"])
            self.assertTrue(any("git.commit" in problem
                                for problem in report["problems"]),
                            report["problems"])
            self.assertEqual(live_git, report["generated"]["git"])
        pre_git = {"status": "unversioned_no_commits", "commit": None,
                   "tracked_file_count": 0}
        historical = json.loads(json.dumps(self.manifest))
        historical["git"] = pre_git
        with patch.object(di, "git_state", return_value=live_git), \
                patch.object(di, "load_manifest", return_value=historical):
            report = di.check_manifest()
            self.assertTrue(report["ok"], report["problems"])
            self.assertEqual(pre_git, report["generated"]["git"])

    def test_manifest_is_byte_deterministic_and_has_no_timestamp(self):
        generated = di.build_manifest(
            self.manifest["sdk_pristine"]["files"],
            self.manifest["sdk_pristine"].get("provenance"),
            git_provenance=self.manifest["git"])
        again = di.build_manifest(
            self.manifest["sdk_pristine"]["files"],
            self.manifest["sdk_pristine"].get("provenance"),
            git_provenance=self.manifest["git"])
        self.assertEqual(generated, again)
        rendered = di.render_manifest(generated)
        self.assertEqual(read_text(MANIFEST_PATH), rendered,
                         "stored manifest text is not render_manifest output")
        for path, value in di._walk_leaves(self.manifest):
            key = path.rsplit(".", 1)[-1]
            self.assertIsNone(
                re.fullmatch(r"(?i)generated_at|written_at|updated_at|"
                             r"created_at|timestamp", key),
                "timestamp-like manifest key: %s" % path)

    def test_check_cli_is_stable_and_exit_zero(self):
        command = [sys.executable, str(PLATFORM_SDK / "delivery_identity.py"), "--check"]
        environment = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")
        first = subprocess.run(command, cwd=str(REPO_ROOT), capture_output=True,
                               text=True, encoding="utf-8", errors="replace",
                               env=environment)
        second = subprocess.run(command, cwd=str(REPO_ROOT), capture_output=True,
                                text=True, encoding="utf-8", errors="replace",
                                env=environment)
        self.assertEqual(0, first.returncode, first.stdout + first.stderr)
        self.assertEqual(0, second.returncode, second.stdout + second.stderr)
        self.assertEqual(first.stdout, second.stdout, "--check output drifted")
        self.assertIn("OK: delivery identity is consistent", first.stdout)

    def test_json_option_reproduces_the_manifest(self):
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "recomputed.json"
            report = di.check_manifest()
            self.assertTrue(report["ok"], report["problems"])
            generated = report["generated"]
            target.write_text(di.render_manifest(generated), encoding="utf-8")
            self.assertEqual(self.manifest, json.loads(read_text(target)))

    def test_diff_detects_added_removed_changed(self):
        diff = di.diff_manifests(
            {"source_files": {"a": "1", "b": "2"},
             "config_files": {"A": {"sha256": "x"}}},
            {"source_files": {"a": "9", "c": "3"},
             "config_files": {"A": {"sha256": "x"}}})
        self.assertEqual([("source_files.c", "3")], diff["added"])
        self.assertEqual([("source_files.b", "2")], diff["removed"])
        self.assertEqual([("source_files.a", "1", "9")], diff["changed"])


class SdkPristineTests(unittest.TestCase):
    """The official SDK 1.0.2 must stay byte-identical to the archive pins."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = di.load_manifest(MANIFEST_PATH)
        cls.pinned = cls.manifest["sdk_pristine"]["files"]
        cls.actual = di.sdk_file_hashes()

    def test_pinned_hashes_match_current_files(self):
        self.assertEqual(set(self.pinned), set(self.actual),
                         "official SDK file set changed vs pinned 1.0.2")
        for path, digest in sorted(self.pinned.items()):
            self.assertEqual(digest, sha256_file(REPO_ROOT / path),
                             "official SDK file was modified: %s" % path)

    def test_pin_count_and_required_members(self):
        self.assertEqual(18, len(self.pinned))
        self.assertEqual(18, self.manifest["sdk_pristine"]["file_count"])
        required = ("platform_sdk/sdk/pyproject.toml",
                    "platform_sdk/sdk/HARNESS_SDK.md",
                    "platform_sdk/sdk/contest_harness/__init__.py",
                    "platform_sdk/sdk/contest_harness/cli.py",
                    "platform_sdk/sdk/template/harness.py")
        for path in required:
            self.assertIn(path, self.pinned)
        for path in self.actual:
            self.assertRegex(path, r"^platform_sdk/sdk/.+\.py$|^platform_sdk/sdk/(pyproject\.toml|HARNESS_SDK\.md)$")

    def test_pristine_provenance_names_the_first_round_archive(self):
        provenance = self.manifest["sdk_pristine"]["provenance"]
        self.assertEqual("zhixun-engine-r11-sdk-source.zip", provenance["archive_name"])
        self.assertEqual("platform_sdk/sdk/", provenance["member_prefix"])
        self.assertRegex(provenance["archive_sha256"], r"^[0-9a-f]{64}$")
        self.assertNotRegex(json.dumps(provenance, ensure_ascii=False),
                            r"[A-Za-z]:[\\/]", "provenance must not leak a host path")

    def test_protocol_and_sdk_version_match_package(self):
        if str(SDK_ROOT) not in sys.path:
            sys.path.insert(0, str(SDK_ROOT))
        import contest_harness.protocol as protocol  # noqa: E402
        entry = self.manifest["entry"]
        self.assertEqual(protocol.PROTOCOL, entry["protocol"])
        self.assertEqual(protocol.PROTOCOL, "contest.harness.workspace.v2")
        self.assertEqual(protocol.SDK_NAME, entry["sdk"]["name"])
        self.assertEqual(protocol.SDK_VERSION, entry["sdk"]["version"])
        self.assertEqual(protocol.SDK_VERSION, "1.0.2")
        pyproject = tomllib.loads(read_text(SDK_ROOT / "pyproject.toml"))
        self.assertEqual(pyproject["project"]["version"], protocol.SDK_VERSION)
        self.assertEqual([], pyproject["project"]["dependencies"])


class DockerfileCoverageTests(unittest.TestCase):
    """source_files <-> Dockerfile COPY must be a bijection, with no bad source."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = di.load_manifest(MANIFEST_PATH)
        cls.source_files = cls.manifest["source_files"]

    def test_manifest_matches_dockerfile_copy_both_directions(self):
        copied = dockerfile_copy_set()
        self.assertEqual(copied, set(self.source_files),
                         "manifest and Dockerfile COPY disagree: "
                         "missing=%r unrecorded=%r"
                         % (sorted(copied - set(self.source_files)),
                            sorted(set(self.source_files) - copied)))
        # R25 grows the runtime COPY inventory 33 -> 35 (r25_strategy.py +
        # r25-risk.json); R27 adds r27_aux.py + numpy_family.py -> 37; R28 adds
        # aux_family.py + r28_bearing_family.py -> 39; R30 adds on_demand.py
        # -> 40.  The release owner re-renders the stored manifest from the
        # same current tree.
        self.assertEqual(40, len(copied),
                         "runtime source file count changed; update the confirmed "
                         "delivery list and the manifest deliberately")

    def test_expected_runtime_files_are_copied(self):
        for path in ("platform_sdk/sdk/template/harness.py",
                     "platform_sdk/contest_submission.py",
                     "platform_sdk/round_decision.py",
                     "platform_sdk/training_strategy.py",
                     "platform_sdk/lineage.py",
                     "platform_sdk/r3_history_guard.py",
                     # R17 runtime additions: layered gate + adaptive token budget.
                     "platform_sdk/trial2_policy.py",
                     "platform_sdk/trial2-gas-risk.json",
                     "platform_sdk/r17_budget.py",
                     "platform_sdk/eval_adequacy.py",
                     "platform_sdk/baselines/configs/A.json",
                     "platform_sdk/baselines/configs/B.json",
                     "platform_sdk/baselines/configs/C.json",
                     "platform_sdk/sdk/pyproject.toml",
                     "platform_sdk/sdk/README.md"):
            self.assertIn(path, self.source_files)

    def test_copy_sources_contain_no_data_outputs_or_secrets(self):
        instructions = parse_copy_instructions_independently()
        self.assertTrue(instructions)
        for sources, _destination in instructions:
            for source in sources:
                normalized = source.replace("\\", "/")
                self.assertFalse(
                    normalized.startswith(("data", "outputs", "logs")),
                    "Dockerfile COPYs dynamic data: %s" % source)
                self.assertNotRegex(
                    normalized, r"\.(npz|sqlite3?|db|log|pem|key)$|\.env($|\.)",
                    "Dockerfile COPYs a forbidden artifact: %s" % source)

    def test_manifest_contains_no_forbidden_entries(self):
        no_forbidden_manifest_paths(self, self.manifest)
        self.assertEqual([], di.validate_manifest(self.manifest))

    def test_runtime_imports_are_covered_by_copied_files(self):
        problems, count = di._runtime_import_requirements(self.source_files)
        self.assertEqual([], problems)
        # R25 adds r25_strategy (9 -> 10); R27 adds r27_aux (-> 11); R28 keeps
        # 11 because the nested-family backend modules (aux_family,
        # r28_bearing_family, numpy_family) are imported lazily by r27_aux and
        # are therefore not counted by this direct-import check of the
        # submission entry itself.  Their presence in the image is verified by
        # the bidirectional Dockerfile COPY <-> manifest check (40/40) instead.
        # R30 adds the on-demand continuation module on_demand.py (-> 12).
        self.assertEqual(12, count,
                         "unexpected local runtime import count; the image may be "
                         "missing a module the submission imports")


class PolicyContractTests(unittest.TestCase):
    """Image policy switch/defaults must agree with the source and Dockerfile."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = di.load_manifest(MANIFEST_PATH)
        cls.policy = cls.manifest["policy"]
        cls.submission_source = read_text(PLATFORM_SDK / "contest_submission.py")
        cls.strategy_source = read_text(PLATFORM_SDK / "training_strategy.py")
        cls.dockerfile = read_text(DOCKERFILE)

    def test_training_policy_default_and_allowed(self):
        training = self.policy["training_policy"]
        self.assertEqual("legacy", training["default"])
        self.assertEqual({"legacy", "qwen"}, set(training["allowed"]))
        self.assertEqual("CONTEST_TRAINING_POLICY", training["env"])
        self.assertRegex(self.submission_source,
                         r"CONTEST_TRAINING_POLICY")
        self.assertRegex(self.submission_source,
                         r"\(\s*\"legacy\"\s*,\s*\"qwen\"\s*\)")
        self.assertTrue(
            re.search(r'\"legacy\"\s+if\s+[A-Za-z_][\w.]*\s+is\s+None\s+else',
                      self.submission_source)
            or re.search(r'os\.environ\.get\(\s*"CONTEST_TRAINING_POLICY"\s*,\s*"legacy"',
                         self.submission_source),
            "training-policy default is no longer readable as legacy")
        self.assertIn(":", training["read_at"])
        self.assertTrue(training["read_at"].startswith("platform_sdk/"))

    def test_dockerfile_policy_arg_wiring_defaults_to_legacy(self):
        self.assertRegex(self.dockerfile, r"(?m)^ARG TRAINING_POLICY=legacy\s*$")
        self.assertIn("CONTEST_TRAINING_POLICY=${TRAINING_POLICY}", self.dockerfile)
        self.assertEqual("legacy",
                         self.policy["training_policy"]["image_arg"]["default"])

    def test_strategy_thinking_defaults_to_zero(self):
        thinking = self.policy["strategy_thinking"]
        self.assertEqual("0", thinking["default"])
        self.assertIs(False, thinking["default_requested"])
        self.assertEqual(["0", "1"], thinking["allowed_values"])
        self.assertIn('THINKING_ENV = "CONTEST_STRATEGY_THINKING"', self.strategy_source)
        self.assertRegex(self.strategy_source,
                         r"if\s+[A-Za-z_]\w*\s+is\s+None\s*:\s*\n\s*return\s+False")

    def test_decision_token_limit_is_256(self):
        limit = self.policy["decision_token_limit"]
        self.assertEqual(256, limit["value"])
        tree = ast.parse(self.submission_source, filename="contest_submission.py")
        assigned = None
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "DECISION_TOKEN_LIMIT"
                    for target in node.targets):
                assigned = ast.literal_eval(node.value)
        self.assertEqual(256, assigned)

    def test_training_steps_switch_is_off_by_default_and_frozen_per_profile(self):
        steps = self.policy["training_steps"]
        self.assertEqual("CONTEST_TRAINING_STEPS", steps["env"])
        self.assertEqual("off", steps["default"])
        self.assertEqual("platform_sdk/contest_submission.py:steps_switch",
                         steps["read_at"])
        self.assertIn('STEPS_ENV = "CONTEST_TRAINING_STEPS"',
                      self.submission_source)
        self.assertIn('STEPS_OFF = "off"', self.submission_source)
        self.assertIn("def step_preset_for(", self.submission_source)
        registered = steps["registered_presets"]
        self.assertEqual({"A", "B", "C"}, set(registered))
        self.assertEqual({"r17_default": {"epochs": 1, "learning_rate": 0.003}},
                         registered["A"])
        self.assertEqual({}, registered["B"])
        self.assertEqual({"r17_default": {"epochs": 10, "learning_rate": 0.0002}},
                         registered["C"])

    def test_token_budget_contract_replaces_the_legacy_soft_caps(self):
        budget = self.policy["token_budget"]
        self.assertEqual("platform_sdk/r17_budget.py", budget["module"])
        self.assertEqual("r17-v1", budget["policy_version"])
        self.assertIn("r17_budget.decision_limit",
                      self.policy["decision_token_limit"]["effective_request"])
        self.assertIn("token_budget_policy", self.submission_source)
        budget_source = read_text(PLATFORM_SDK / "r17_budget.py")
        self.assertIn('POLICY_VERSION = "r17-v1"', budget_source)
        self.assertIn('SCHEMA = "zhixun-r17-token-budget/1.0"', budget_source)

    def test_consistency_block_matches_the_sources(self):
        consistency = self.policy["consistency"]
        self.assertEqual("legacy", consistency["source_training_policy_default"])
        self.assertEqual("legacy",
                         consistency["dockerfile_training_policy_arg_default"])
        self.assertEqual("0", consistency["source_strategy_thinking_default"])


class EntryContractTests(unittest.TestCase):
    """The formal entry module keeps train/predict/TASKS and the frozen names."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = di.load_manifest(MANIFEST_PATH)
        cls.entry = cls.manifest["entry"]
        cls.source = read_text(PLATFORM_SDK / "contest_submission.py")
        cls.tree = ast.parse(cls.source, filename="contest_submission.py")

    def assignments(self):
        result = {}
        for node in self.tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        try:
                            result[target.id] = ast.literal_eval(node.value)
                        except (ValueError, TypeError):
                            continue
        return result

    def test_submission_module_defines_entry_contract(self):
        functions = {node.name for node in self.tree.body
                     if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.assertIn("train", functions)
        self.assertIn("predict", functions)
        literals = self.assignments()
        self.assertEqual(("classification", "regression"), literals["TASKS"])
        self.assertEqual(["python3", "/app/harness.py", "predict"],
                         literals["PREDICT_ARGV"])
        self.assertEqual(256, literals["DECISION_TOKEN_LIMIT"])
        self.assertEqual(literals["TASKS"],
                         tuple(self.entry["submission"]["declared_tasks"]))
        self.assertEqual(literals["PREDICT_ARGV"], self.entry["predict_argv"])

    def test_entrypoint_and_commands_are_frozen(self):
        self.assertEqual(["python3", "/app/harness.py"],
                         self.entry["formal_entrypoint"])
        self.assertEqual(["describe", "train", "predict"], self.entry["commands"])
        self.assertEqual(["describe"], self.entry["cmd_default"])
        dockerfile = read_text(DOCKERFILE)
        entrypoint = re.search(r"(?m)^ENTRYPOINT\s+(\[[^\]]*\])\s*$", dockerfile)
        command = re.search(r"(?m)^CMD\s+(\[[^\]]*\])\s*$", dockerfile)
        self.assertIsNotNone(entrypoint)
        self.assertIsNotNone(command)
        self.assertEqual(self.entry["formal_entrypoint"], json.loads(entrypoint.group(1)))
        self.assertEqual(self.entry["cmd_default"], json.loads(command.group(1)))
        self.assertEqual("contest_submission",
                         self.entry["submission"]["default"])
        self.assertIn("CONTEST_SUBMISSION=contest_submission", dockerfile)
        for command_name in ("describe", "train", "predict"):
            self.assertIn(command_name, self.entry["command_lines"])

    def test_entry_files_are_copied_into_the_image(self):
        for path in ("platform_sdk/sdk/template/harness.py",
                     "platform_sdk/contest_submission.py",
                     "platform_sdk/sdk/contest_harness/__init__.py"):
            self.assertIn(path, self.manifest["source_files"])

    def test_image_identity_is_build_entry_only(self):
        image = self.entry["image"]
        self.assertIs(False, image["image_id_recorded_here"])
        self.assertNotIn("image_id", image)
        self.assertRegex(image["dockerfile_sha256"], r"^[0-9a-f]{64}$")
        self.assertEqual(sha256_file(DOCKERFILE), image["dockerfile_sha256"])
        self.assertEqual("zhixun-r11-delivery:local", image["base_image"]["default"])
        self.assertEqual("BASE_IMAGE", image["base_image"]["arg"])
        self.assertFalse(any(key.lower() in ("imageid", "image_id", "tar_digest")
                             for key in image))

    def test_git_identity_is_truthful_not_fabricated(self):
        git = self.manifest["git"]
        # Legitimate new fact: the repository now carries commits, so the
        # manifest records a real tracked Git state.  The assertion still fails
        # if the recorded commit/count is fabricated or stale.
        self.assertIn(git["status"], ("tracked", "unversioned_no_commits"))
        self.assertIsInstance(git.get("note"), str)
        if git["status"] == "tracked":
            self.assertRegex(git["commit"], r"^[0-9a-f]{40}$")
            live_head = subprocess.run(["git", "rev-parse", "HEAD"],
                                       cwd=str(REPO_ROOT), capture_output=True,
                                       text=True, encoding="utf-8").stdout.strip()
            self.assertEqual(live_head, git["commit"],
                             "manifest git commit is not the real HEAD")
            live_tracked = subprocess.run(["git", "ls-files"],
                                          cwd=str(REPO_ROOT), capture_output=True,
                                          text=True, encoding="utf-8"
                                          ).stdout.splitlines()
            self.assertEqual(len([line for line in live_tracked if line.strip()]),
                             git["tracked_file_count"])
        else:
            self.assertIsNone(git["commit"])
            self.assertEqual(0, git["tracked_file_count"])


class IdentityPolicyTests(unittest.TestCase):
    """Forbidden COPY sources and manifest drift must be rejected in-process."""

    @classmethod
    def setUpClass(cls):
        cls.manifest = di.load_manifest(MANIFEST_PATH)

    def test_forbidden_copy_sources_are_rejected(self):
        forbidden = (
            "data/raw", "data/processed/split.json", "outputs/experiments/x",
            "logs/run.log", "reports/report.md", ".env", "configs/.env.local",
            "model.npz", "ledger.sqlite3", "server.key", "cert.pem",
            "notes.log", "state/runtime.json", "history/run.json",
            "archive/old.bin",
        )
        for source in forbidden:
            with self.subTest(source=source):
                with self.assertRaises(di.ForbiddenCopyError):
                    di._check_copy_source_policy(source)

    def test_escaping_or_absolute_copy_sources_are_rejected(self):
        for source in ("../data/raw", "/data/raw", "C:\\data\\raw",
                       "..\\outputs", "baselines/../../data"):
            with self.subTest(source=source):
                with self.assertRaises(di.ForbiddenCopyError):
                    di._check_copy_source_policy(source)

    def test_copy_parser_reads_every_instruction(self):
        instructions = di.parse_copy_instructions(read_text(DOCKERFILE))
        self.assertEqual(5, len(instructions),
                         "expected 5 COPY instructions; update the frozen list "
                         "deliberately if the image layout changed")
        flattened = [source for instruction in instructions
                     for source in instruction["sources"]]
        self.assertIn("sdk/pyproject.toml", flattened)
        self.assertIn("sdk/README.md", flattened)
        self.assertIn("sdk/contest_harness", flattened)
        self.assertIn("baselines", flattened)
        self.assertIn("lineage.py", flattened)

    def test_check_detects_a_tampered_manifest(self):
        tampered = json.loads(json.dumps(self.manifest))
        first_path = sorted(tampered["source_files"])[0]
        tampered["source_files"][first_path] = "0" * 64
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tampered.json"
            path.write_text(di.render_manifest(tampered), encoding="utf-8")
            report = di.check_manifest(path)
        self.assertFalse(report["ok"])
        self.assertEqual(1, len(report["drift"]["changed"]))
        self.assertTrue(any(first_path in problem for problem in report["problems"]))

    def test_validate_manifest_rejects_excluded_entries(self):
        tampered = json.loads(json.dumps(self.manifest))
        tampered["source_files"]["data/raw/gas.csv"] = "1" * 64
        problems = di.validate_manifest(tampered)
        self.assertTrue(any("forbidden" in problem for problem in problems),
                        problems)


class GitignoreReviewTests(unittest.TestCase):
    """Dynamic data is excluded, but source/configs/tests stay versionable."""

    REQUIRED_PATTERNS = (
        ".venv*", "__pycache__/", "*.py[cod]", ".pytest_cache/",
        "outputs/*", "!outputs/.gitkeep", "logs/*", "!logs/.gitkeep",
        "data/raw/*", "!data/raw/.gitkeep",
        "data/processed/*", "!data/processed/.gitkeep",
        "*.npz", "*.sqlite", "*.log", ".swanlab/",
        "/state/", "/history/", "/archive/", ".env", "*.pem", "*.key",
    )
    SOURCE_PATHS = (
        "platform_sdk/delivery_identity.py",
        "platform_sdk/delivery-identity.json",
        "platform_sdk/DELIVERY.md",
        "platform_sdk/README.md",
        "platform_sdk/Dockerfile",
        "platform_sdk/.dockerignore",
        "platform_sdk/contest_submission.py",
        "platform_sdk/round_decision.py",
        "platform_sdk/training_strategy.py",
        "platform_sdk/lineage.py",
        "platform_sdk/baselines/configs/A.json",
        "platform_sdk/sdk/contest_harness/cli.py",
        "platform_sdk/sdk/tests/test_sdk.py",
        "configs/data_protocol.json",
        "src/zhixun_engine/core/contracts.py",
        "tests/unit/test_platform_delivery_identity.py",
        "scripts/run_unified_harness.py",
        "requirements.lock.txt",
        ".gitignore",
        ".dockerignore",
        "README.md",
        "AGENTS.md",
        "data/raw/.gitkeep",
        "data/processed/.gitkeep",
        "logs/.gitkeep",
        "outputs/.gitkeep",
        "configs/.gitkeep",
    )
    DYNAMIC_PATHS = (
        ".venv/lib/python3.11/site-packages/x.py",
        ".venv-d01/Scripts/python.exe",
        "__pycache__/x.pyc",
        "src/zhixun_engine/__pycache__/x.pyc",
        ".pytest_cache/v/cache/x",
        "outputs/experiments/d0-1/run.json",
        "logs/full_suite_run.log",
        "data/raw/gas/a.csv",
        "data/processed/split.npz",
        "state/runtime.json",
        "history/run.json",
        "archive/old.bin",
        ".swanlab/config.yaml",
        ".env",
        ".env.local",
        "checkpoint.npz",
        "ledger.sqlite3",
        "run.log",
        "private.pem",
        "id_ed25519.key",
    )

    @classmethod
    def setUpClass(cls):
        cls.lines = [line.strip() for line in read_text(GITIGNORE).splitlines()]

    def test_required_exclusion_patterns_exist(self):
        joined = "\n".join(self.lines)
        for pattern in self.REQUIRED_PATTERNS:
            if pattern == ".venv*":
                self.assertTrue(any(line.startswith(".venv") and "*" in line
                                    for line in self.lines))
            elif pattern.startswith("!"):
                self.assertIn(pattern, self.lines)
            else:
                self.assertIn(pattern, self.lines, "missing .gitignore pattern: %s" % pattern)

    def test_source_configs_tests_and_delivery_files_are_not_ignored(self):
        if shutil.which("git") is None:
            self.skipTest("git executable unavailable")
        if subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                          cwd=str(REPO_ROOT), capture_output=True).returncode != 0:
            self.skipTest("not a git work tree")
        for path in self.SOURCE_PATHS:
            self.assertEqual(1, git_check_ignore(path),
                             "source file is mistakenly ignored: %s" % path)

    def test_dynamic_outputs_and_secrets_are_ignored(self):
        if shutil.which("git") is None:
            self.skipTest("git executable unavailable")
        if subprocess.run(["git", "rev-parse", "--is-inside-work-tree"],
                          cwd=str(REPO_ROOT), capture_output=True).returncode != 0:
            self.skipTest("not a git work tree")
        for path in self.DYNAMIC_PATHS:
            self.assertEqual(0, git_check_ignore(path),
                             "dynamic artifact is not ignored: %s" % path)

    def test_no_dataset_or_model_artifacts_are_versionable(self):
        ignored_dirs = {".git", ".venv", ".venv-d01", "outputs", "logs", "data"}
        forbidden_suffixes = (".npz", ".sqlite", ".sqlite3", ".db", ".log",
                              ".pem", ".key")
        suspects = []
        for path in REPO_ROOT.rglob("*"):
            if not path.is_file():
                continue
            relative = path.relative_to(REPO_ROOT)
            if relative.parts and relative.parts[0] in ignored_dirs:
                continue
            if any(part == "__pycache__" for part in relative.parts):
                continue
            if path.name in (".env",) or path.name.startswith(".env."):
                suspects.append(str(relative))
            elif path.suffix.lower() in forbidden_suffixes:
                suspects.append(str(relative))
        self.assertEqual([], suspects,
                         "dataset/model/secret artifacts would become versionable: %r"
                         % suspects)


if __name__ == "__main__":
    unittest.main()
