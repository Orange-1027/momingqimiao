"""Local 3-round mock-host check for the cross-round history replay path.

This is a *host-side development tool*: it is excluded from the delivery identity
and the image build context. It builds no docker image, opens no network, calls
no real model and reads only the official public A package (public
``train.jsonl`` / ``validation.jsonl``), never the local batch3-10 research data.

What it does
------------
Runs ``contest_submission.train`` in-process against a fake workspace-v2 host
whose only real components are the official protocol hooks used by the
submission:

* read-only ``/data/train.jsonl`` + ``/data/validation.jsonl`` mounts,
* a read-only previous-artifact mount with declared digests,
* a read-only state mount whose files the submission may rewrite via
  ``save_state``,
* model-receipt and candidate-receipt RPCs, ``finish`` + round ACK.

The official public A train projection (445 rows) is split deterministically into
three consecutive round projections (150 / 150 / 145 rows); the validation
projection is a fixed 256-row official public validation subset. Two arms run:

* ``state`` + ``legacy`` recipe,
* ``state`` + ``r6_boundary_hard`` recipe.

Each arm runs 3 rounds and checks: canonical pool order (previous pool order
first, only new rows appended: round N = ``[round1..., ..., roundN...]``), pool
growth (150 -> 300 -> 445 after dedupe), state mount cross-round continuity,
step/inheritance continuity, decision ``history`` evidence, bounded finish
configuration, candidate-carried pool files and sizes, predict-entry consistency,
and one forced parent-artifact fallback (the previous state mount is removed for
round 2 of the legacy arm). A separate no-pool run reproduces the round-2 legacy
checkpoint anchor, and a synthetic caps-scale check shows the frozen safety caps
do not prune replay-scale pools (2935 / 3096 / 5593 rows, largest class 1492).

The deterministic promote guard is stubbed to ``True`` for the *chain* runs so
the parent lineage advances and step/Adam inheritance can be checked; the real
guard verdict for every round is still computed and recorded honestly
(``honest_candidate_guard``). No metric or host-scoring claim is made: host
scores are recomputed from the candidate checkpoint with the same public
validation projection, exactly like the offline smoke fixture.

``--image <tag>`` switches to the real-image mode: the same 3-round state chain
is driven through ``offline_smoke.round_trip`` (docker, 4C/8GB, network none,
read-only, tmpfs ``/workspace``) with KEEP decisions, plus one fallback round
whose parent is the round-1 candidate artifact, so the multi-file candidate
(``checkpoint.npz`` + declared ``gas_history/*``) and the parent ``code_paths``
recovery run against the actual image.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
from unittest import mock

import numpy as np

PLATFORM_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PLATFORM_ROOT.parent
SDK_PACKAGE = PLATFORM_ROOT / "sdk"
sys.path[:0] = [str(PLATFORM_ROOT), str(SDK_PACKAGE)]

from baselines import history as gas_history  # noqa: E402
from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model, checkpoint_digest  # noqa: E402
from baselines.train import metrics, train_run  # noqa: E402
from contest_harness.errors import HarnessError  # noqa: E402
from contest_harness.round import ModelReceipt  # noqa: E402
from round_decision import candidate_guard, summary_metrics  # noqa: E402
import contest_submission  # noqa: E402

EVIDENCE_FORMAT = "zhixun-r2b-history-offline-check/1"
EVIDENCE_CLASS = "LOCAL_OFFLINE_HOST_STUB_IN_PROCESS"
PACKAGE_NAME = "cpu-a-guide-20261110-v1"
DATASET = "A"
TASK = "classification"
PROTOCOL = "contest.harness.workspace.v2"
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
SEGMENTS = (150, 150, 145)
VALIDATION_ROWS = 256
MAX_OUTPUT_TOKENS = 512
LEGACY_ANCHOR = "sha256:1f63de5cb3d07317fa996f1e3dc6cb0cb683e9ab676793bf4a7b943854be8161"
FALLBACK_ROUND = 2
FALLBACK_ARM = "legacy"
ENV_KEYS = ("CONTEST_GAS_HISTORY", "CONTEST_GAS_RECIPE", "CONTEST_WORK",
            "CONTEST_TRAINING_POLICY", "CONTEST_STRATEGY_THINKING")
SAFE_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                 "0123456789_./-")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def digest_bytes(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def digest_file(path):
    return digest_bytes(Path(path).read_bytes())


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def file_table(directory):
    """[{path, size_bytes, sha256}] for every regular file under directory."""
    directory = Path(directory)
    table = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        raw = path.read_bytes()
        table.append({"path": path.relative_to(directory).as_posix(),
                      "size_bytes": len(raw), "sha256": digest_bytes(raw)})
    return table


def table_digest(table):
    return digest_bytes(canonical_json(table).encode("utf-8"))


def safe_path(name):
    return (isinstance(name, str) and 1 <= len(name) <= 180
            and set(name) <= SAFE_CHARS and not name.startswith("/")
            and all(part not in ("", ".", "..") for part in name.split("/")))


def read_rows(path):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                            for row in rows), encoding="utf-8")
    return path


def public_identity(package):
    return {
        "package_leaf": package.name,
        "train_rows": len(read_rows(package / "public" / "train.jsonl")),
        "validation_rows": len(read_rows(package / "public" / "validation.jsonl")),
        "train_sha256": digest_file(package / "public" / "train.jsonl"),
        "validation_sha256": digest_file(package / "public" / "validation.jsonl"),
        "parent_checkpoint_sha256": digest_file(package / "checkpoint.npz"),
    }


class Checks:
    """Collect pass/fail facts instead of stopping at the first failure."""

    def __init__(self):
        self.items = []

    def add(self, name, passed, detail=None):
        self.items.append({"check": name, "passed": bool(passed),
                           "detail": detail})
        return bool(passed)

    def equal(self, name, observed, expected):
        return self.add(name, observed == expected,
                        {"observed": observed, "expected": expected})

    def fail(self, name, detail):
        return self.add(name, False, detail)

    def passed(self):
        return all(item["passed"] for item in self.items)

    def failures(self):
        return [item for item in self.items if not item["passed"]]


# ---------------------------------------------------------------------------
# fixture host
# ---------------------------------------------------------------------------

class HostArtifact:
    def __init__(self, artifact_id, directory, descriptor):
        self.artifact_id = artifact_id
        self.directory = Path(directory)
        self.descriptor = {"checkpoint_paths": list(descriptor["checkpoint_paths"]),
                           "code_paths": list(descriptor.get("code_paths") or []),
                           "predict_argv": list(descriptor["predict_argv"])}
        self.files = file_table(self.directory)
        checkpoint = self.files[0] if self.files else None
        names = [item["path"] for item in self.files]
        if "checkpoint.npz" not in names:
            raise ValueError("artifact %s has no checkpoint.npz" % artifact_id)
        self.checkpoint_sha256 = next(
            item["sha256"] for item in self.files if item["path"] == "checkpoint.npz")
        self.receipt = {"artifact_id": artifact_id, "artifact": self.descriptor,
                        "files": self.files,
                        "artifact_sha256": table_digest(self.files)}

    def checkpoint_path(self):
        return self.directory / "checkpoint.npz"

    def find(self, relative):
        return next((item for item in self.files if item["path"] == relative), None)


class HostParent:
    """Same declared-path/digest semantics as the official ``ParentView``."""

    def __init__(self, artifact):
        self.artifact = artifact
        self.artifact_id = artifact.artifact_id
        self.checkpoint_sha256 = artifact.checkpoint_sha256
        self.receipt = artifact.receipt
        self.descriptor = artifact.descriptor
        self.root = artifact.directory

    def declared_paths(self):
        return (list(self.descriptor["checkpoint_paths"])
                + list(self.descriptor["code_paths"]))

    def path(self, relative, root=None):
        if not safe_path(relative):
            raise HarnessError("PARENT_PATH_UNSAFE", str(relative))
        item = self.artifact.find(relative)
        if item is None or relative not in self.declared_paths():
            raise HarnessError("PARENT_FILE_NOT_DECLARED", relative)
        base = self.root if root is None else Path(root)
        path = base / relative
        if path.is_symlink() or not path.is_file():
            raise HarnessError("PARENT_PATH_UNSAFE", str(relative))
        if digest_file(path) != item["sha256"]:
            raise HarnessError("PARENT_DIGEST_MISMATCH", relative)
        return path


class HostData:
    def __init__(self, train_path, validation_path):
        self.train_path = str(train_path)
        self.validation_path = str(validation_path)


class HostRound:
    """Minimal in-process stand-in for ``contest_harness.round.Round``."""

    def __init__(self, host, *, round_index, parent_artifact, train_path,
                 validation_path, state_source, reply, call_prefix):
        self.host = host
        self.dataset_key = DATASET
        self.round_index = round_index
        self.task = {"task": TASK, "task_type": TASK}
        self.max_output_tokens = MAX_OUTPUT_TOKENS
        self.limits = dict(host.limits)
        self.parent = HostParent(parent_artifact)
        self.data = HostData(train_path, validation_path)
        self.artifacts = [artifact.receipt for artifact in host.offered_artifacts()]
        self._state_source = (Path(state_source) if state_source is not None else None)
        self._reply = reply
        self._call_prefix = call_prefix
        self.model_calls = []
        self.finish_calls = []
        self.state_saved = None
        self.state_files = []
        self.state_sha256 = None
        self.submission = None
        self.candidate_id = None

    def history(self):
        return [{"id": item["id"], "round": index}
                for index, item in enumerate(self.host.history[:self.round_index - 1], 1)]

    def state_workspace(self, directory):
        destination = Path(directory)
        if destination.exists():
            raise ValueError("state destination already exists")
        destination.mkdir(parents=True)
        if self._state_source is not None and self._state_source.is_dir():
            shutil.copytree(self._state_source, destination, dirs_exist_ok=True)
        return destination

    def submit_candidate(self, directory, *, hypothesis, change_summary,
                         configuration, seed, checkpoint_paths, code_paths=(),
                         predict_argv):
        descriptor = {"checkpoint_paths": list(checkpoint_paths),
                      "code_paths": list(code_paths),
                      "predict_argv": list(predict_argv)}
        candidate_id = "%s-candidate-r%02d" % (self._call_prefix, self.round_index)
        artifact = self.host.store_artifact(candidate_id, directory, descriptor)
        self.candidate_id = candidate_id
        self.submission = {"hypothesis": hypothesis,
                           "change_summary": change_summary,
                           "configuration": configuration, "seed": seed,
                           "artifact": descriptor}
        scores = self.host.score_candidate(artifact, self.data.validation_path)
        return {"artifact_id": candidate_id, "summary": {"metrics": scores}}

    def model(self, messages, **options):
        content = json.dumps({"action": self._reply})
        response = {"choices": [{"message": {"role": "assistant",
                                             "content": content},
                                 "finish_reason": "stop"}],
                    "usage": {"completion_tokens": 6}}
        call_id = "%s-call-r%02d" % (self._call_prefix, self.round_index)
        self.model_calls.append({"call_id": call_id, "messages": messages,
                                 "options": options})
        return ModelReceipt(call_id, response)

    def save_state(self, directory):
        directory = Path(directory)
        self.state_files = file_table(directory)
        target = self.host.state_store / ("round-%02d" % self.round_index)
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(directory, target)
        self.state_saved = target
        self.state_sha256 = table_digest([
            {"path": item["path"], "sha256": item["sha256"]}
            for item in self.state_files])
        return self.state_sha256

    def restore_artifact(self, artifact_id, directory):
        artifact = self.host.artifacts[artifact_id]
        destination = Path(directory)
        destination.mkdir(parents=True)
        shutil.copytree(artifact.directory, destination, dirs_exist_ok=True)
        return destination

    def finish(self, **options):
        self.finish_calls.append(options)
        return {"type": "round_ack", "accepted": True,
                "round": self.round_index}


class MockHost:
    """Host-side fixture that owns artifacts, state mounts and public scoring."""

    def __init__(self, *, package, scratch, classes):
        self.package = Path(package)
        self.scratch = Path(scratch)
        self.classes = list(classes)
        self.artifacts = {}
        self.state_store = self.scratch / "host-state"
        self.history = [{"id": "fixture-history-%d" % index}
                        for index in range(1, 8)]
        self.limits = {}
        self.state_sources = {}

    def add_initial_parent(self):
        directory = self.scratch / "initial"
        directory.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.package / "checkpoint.npz",
                        directory / "checkpoint.npz")
        descriptor = {"checkpoint_paths": ["checkpoint.npz"],
                      "code_paths": [], "predict_argv": list(PREDICT_ARGV)}
        artifact = HostArtifact("local-A-initial", directory, descriptor)
        self.artifacts[artifact.artifact_id] = artifact
        return artifact

    def store_artifact(self, artifact_id, directory, descriptor):
        target = self.scratch / "artifacts" / artifact_id
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(directory, target)
        artifact = HostArtifact(artifact_id, target, descriptor)
        self.artifacts[artifact_id] = artifact
        return artifact

    def offered_artifacts(self):
        return [self.artifacts[key] for key in sorted(self.artifacts)]

    def state_source(self, round_index):
        return self.state_sources.get(round_index)

    def drop_state(self, round_index):
        """Simulate a host state mount that is unavailable for one round."""
        self.state_sources.pop(round_index, None)

    def score_candidate(self, artifact, validation_path):
        import r27_aux
        model = r27_aux.load_checkpoint_predictor(artifact.checkpoint_path())
        data = read_dataset(validation_path, model.meta["task"],
                            model.meta["classes"], model.meta["paths"])
        return summary_metrics(metrics(model, data))


# ---------------------------------------------------------------------------
# data fixture
# ---------------------------------------------------------------------------

def prepare_data(package, scratch, segments, validation_rows):
    rows = read_rows(package / "public" / "train.jsonl")
    if sum(segments) > len(rows):
        raise ValueError("public train projection is smaller than the requested segments")
    paths, start = [], 0
    for index, count in enumerate(segments, 1):
        path = write_rows(scratch / "data" / ("round-%02d-train.jsonl" % index),
                          rows[start:start + count])
        paths.append(path)
        start += count
    validation = write_rows(scratch / "data" / "validation.jsonl",
                            read_rows(package / "public" / "validation.jsonl")[:validation_rows])
    # The pool-growth expectation assumes the segments contain no duplicate content.
    identities = {}
    for path in paths:
        for row in read_rows(path):
            key = canonical_json([row["answer"], row["inputs"]])
            if key in identities:
                raise ValueError("official public train projection has duplicate content")
            identities[key] = row["id"]
    return paths, validation


# ---------------------------------------------------------------------------
# one arm / one round
# ---------------------------------------------------------------------------

def run_round(host, checks, *, round_index, train_path, validation_path,
              state_source, reply, prefix, expected):
    parent = host.artifacts[host.parent_id]
    round_fixture = HostRound(host, round_index=round_index,
                              parent_artifact=parent, train_path=train_path,
                              validation_path=validation_path,
                              state_source=state_source, reply=reply,
                              call_prefix=prefix)
    stderr = io.StringIO()
    started = time.perf_counter()
    with mock.patch.object(contest_submission, "candidate_guard",
                           lambda *args, **options: (True, None)), \
            contextlib.redirect_stderr(stderr):
        # The chain check needs the host-selected parent to advance; the real
        # deterministic guard verdict is recomputed below from the same records.
        contest_submission.train(round_fixture)
    elapsed = time.perf_counter() - started
    events = [json.loads(line) for line in stderr.getvalue().splitlines()
              if line.startswith("{")]
    by_event = {}
    for event in events:
        by_event.setdefault(event["event"], event)
    state_dir = round_fixture.state_saved
    record_dir = state_dir / ("A-r%02d" % round_index)
    decision = json.loads((record_dir / "decision.json").read_text(encoding="utf-8"))
    training = json.loads((record_dir / "training.json").read_text(encoding="utf-8"))
    candidate_id = decision["selected_artifact_id"]
    if candidate_id != round_fixture.candidate_id:
        checks.fail("round%02d.promote_chain" % round_index,
                    {"selected": candidate_id,
                     "candidate": round_fixture.candidate_id})
    candidate = host.artifacts[round_fixture.candidate_id]
    host.parent_id = decision["selected_artifact_id"]
    host.state_sources[round_index + 1] = state_dir

    round_checks = Checks()
    history = decision.get("history") or {}
    pool = (history.get("merge_record") or {})
    merge = history.get("merge") or {}

    round_checks.equal("policy.history_mode", decision["policy"]["gas_history"], "state")
    round_checks.equal("policy.history_source",
                       decision["policy"]["gas_history_source"], "env")
    round_checks.equal("stderr.round_policy.history",
                       (by_event.get("round_policy") or {}).get("gas_history"), "state")
    round_checks.equal("decision.round", decision["round"], round_index)
    round_checks.equal("decision.candidate_guard_passed",
                       decision["deterministic_guard_passed"], True)
    round_checks.equal("history.applied", history.get("mode"), "state")

    # Pool growth / dedupe / eligibility evidence.
    round_checks.equal("history.source", history.get("source"), expected["source"])
    round_checks.equal("history.records.fallback_attempts",
                       len(history.get("recovery_attempts") or []) >= 1, True)
    round_checks.equal("pool.n_after", pool.get("n_after"), expected["n_after"])
    round_checks.equal("pool.row_count", history.get("n_samples"), expected["n_after"])
    round_checks.equal("pool.n_current", merge.get("n_current"),
                       expected["n_current"])
    round_checks.equal("pool.n_history",
                       decision["history"]["training_fit"]["n_history"],
                       expected["n_history"])
    round_checks.equal("pool.n_merged",
                       decision["history"]["training_fit"]["n_merged"],
                       expected["n_merged"])
    round_checks.equal("pool.dedupe",
                       pool.get("dedupe"),
                       {"added": expected["n_current"],
                        "duplicate_id": 0, "duplicate_content": 0,
                        "conflict": 0})
    round_checks.equal("pool.row_order", pool.get("row_order"),
                       gas_history.ROW_ORDER)
    round_checks.equal("pool.pruned", pool.get("pruned"),
                       {"per_class": 0, "total": 0, "bytes": 0})
    round_checks.equal("pool.caps", history.get("caps"),
                       {"max_samples": 8000, "per_class_cap": 3000,
                        "max_state_bytes": 16777216})
    round_checks.equal("pool.eligibility_rule",
                       bool(pool.get("eligibility_rule")), True)
    round_checks.equal("pool.source_rounds", pool.get("source_rounds"),
                       expected["source_rounds"])
    state_pool = round_fixture.state_saved / "gas_history"
    round_checks.equal("state.pool_files",
                       sorted(["pool.npz", "manifest.json"]),
                       sorted(path.name for path in state_pool.iterdir()))
    manifest = json.loads((state_pool / "manifest.json").read_text(encoding="utf-8"))
    round_checks.equal("state.npz_sha256_matches_decision",
                       manifest["npz_sha256"], history.get("npz_sha256"))
    round_checks.equal("state.manifest_sha256_matches_decision",
                       gas_history.manifest_digest(manifest),
                       history.get("manifest_sha256"))
    loaded, loaded_manifest = gas_history.load_pool(round_fixture.state_saved)
    round_checks.equal("state.pool_reloads", len(loaded), expected["n_after"])
    round_checks.equal("pool.canonical_order", loaded.ids_list(),
                       expected["canonical_order"])

    # Training report: FIT composition, budget and step continuity.
    history_fit = training.get("history_fit") or {}
    round_checks.equal("training.history_fit_present", bool(history_fit), True)
    round_checks.equal("training.fit.pool_source",
                       history_fit.get("pool_source"), expected["source"])
    round_checks.equal("training.fit.n_merged",
                       history_fit.get("n_merged"), expected["n_merged"])
    batch = training["configuration"]["batch_size"]
    epochs = training["final_epochs"] - training["initial_epochs"]
    expected_steps = -(-expected["n_merged"] // batch) * epochs
    round_checks.equal("training.steps", training["final_steps"] - training["initial_steps"],
                       expected_steps)
    parent_model = Model.load(parent.checkpoint_path())
    round_checks.equal("inheritance.initial_steps", training["initial_steps"],
                       parent_model.meta["steps"])
    inheritance_status = (decision.get("lineage") or {}).get("inheritance", {}).get("status")
    round_checks.equal("inheritance.status", inheritance_status,
                       expected["inheritance_status"])
    round_checks.equal("training.train_rows_semantics", training["train_rows"],
                       expected["n_current"])
    round_checks.equal("training.recipe",
                       (decision.get("policy") or {}).get("gas_recipe"),
                       expected["recipe"])

    # Candidate-carried pool files / bounded declarations.
    code_paths = candidate.descriptor["code_paths"]
    round_checks.equal("candidate.code_paths", code_paths,
                       ["gas_history/pool.npz", "gas_history/manifest.json"])
    round_checks.equal("candidate.files", sorted(candidate.receipt["files"][i]["path"]
                                                 for i in range(len(candidate.files))),
                       sorted(["checkpoint.npz", "gas_history/pool.npz",
                               "gas_history/manifest.json"]))
    carried = {item["path"]: item for item in candidate.files}
    round_checks.equal("candidate.pool_bytes_match_state",
                       carried["gas_history/pool.npz"]["sha256"],
                       manifest["npz_sha256"])
    round_checks.equal("candidate.bytes",
                       (history.get("candidate") or {}).get("bytes"),
                       sum(item["size_bytes"] for item in candidate.files))
    round_checks.equal("candidate.bytes_under_limit",
                       (history.get("candidate") or {}).get("bytes", 1 << 62)
                       < 64 * 1024 * 1024, True)
    finish = round_fixture.finish_calls[0]
    configuration_bytes = len(json.dumps(finish["configuration"],
                                         ensure_ascii=False, allow_nan=False).encode())
    round_checks.add("finish.configuration_bounded", configuration_bytes < 65536,
                     {"bytes": configuration_bytes})
    round_checks.equal("finish.history_summary",
                       (finish["configuration"].get("history") or {}).get("mode"), "state")
    round_checks.equal("finish.history_ids",
                       finish["history_ids"],
                       [item["id"] for item in host.history[:round_index - 1]])
    round_checks.equal("finish.model_call_ids",
                       finish["model_call_ids"], [round_fixture.model_calls[0]["call_id"]])
    round_checks.equal("finish.training_action",
                       (by_event.get("decision_acknowledged") or {}).get("training_action"),
                       "PROMOTE")

    # Backup parent recovery actually used the declared parent artifact files.
    if expected["source"] == "parent_fallback":
        recovery = (history.get("recovery") or {})
        round_checks.equal("fallback.parent_status", recovery.get("parent_status"), "loaded")
        round_checks.equal("fallback.state_status", recovery.get("state_status"),
                           "unavailable")
        round_checks.equal("fallback.fallback_reason", history.get("fallback_reason"), None)

    # Honest deterministic guard verdict on the recorded numbers (not stubbed).
    honest = candidate_guard(DATASET, decision["local_public_parent"],
                             decision["local_public_candidate"],
                             decision["host_public_candidate"])

    # Predict-entry consistency for the candidate checkpoint.
    predict = predict_consistency(candidate, validation_path)
    round_checks.equal("predict.consistent", predict["consistent"], True)
    round_checks.equal("predict.classes", predict["classes"], len(host.classes))

    state_bytes = sum(item["size_bytes"] for item in round_fixture.state_files)
    return {
        "round": round_index,
        "duration_seconds_local_in_process": elapsed,
        "state": {
            "file_count": len(round_fixture.state_files),
            "bytes": state_bytes,
            "pool_bytes": manifest["npz_bytes"],
            "manifest_bytes": (state_pool / "manifest.json").stat().st_size,
            "sha256": round_fixture.state_sha256,
        },
        "candidate": {
            "artifact_id": round_fixture.candidate_id,
            "file_count": len(candidate.files),
            "bytes": sum(item["size_bytes"] for item in candidate.files),
            "pool_files": list(code_paths),
        },
        "history": {
            "source": history.get("source"),
            "fallback_reason": history.get("fallback_reason"),
            "recovery": history.get("recovery"),
            "row_order": history.get("row_order"),
            "caps": history.get("caps"),
            "caps_note": history.get("caps_note"),
            "n_after": pool.get("n_after"),
            "n_current": merge.get("n_current"),
            "n_history": decision["history"]["training_fit"]["n_history"],
            "n_merged": decision["history"]["training_fit"]["n_merged"],
            "dedupe": pool.get("dedupe"),
            "pruned": pool.get("pruned"),
            "class_counts": history.get("class_counts"),
            "source_rounds": pool.get("source_rounds"),
            "pool_fingerprint": history.get("pool_fingerprint"),
            "manifest_sha256": history.get("manifest_sha256"),
            "npz_sha256": history.get("npz_sha256"),
            "canonical_order": loaded.ids_list(),
            "canonical_order_matches": loaded.ids_list() == expected["canonical_order"],
        },
        "training": {
            "initial_steps": training["initial_steps"],
            "final_steps": training["final_steps"],
            "initial_epochs": training["initial_epochs"],
            "final_epochs": training["final_epochs"],
            "train_rows": training["train_rows"],
            "validation_rows": training["validation_rows"],
            "recipe": (decision.get("policy") or {}).get("gas_recipe"),
            "parent_checkpoint_sha256": training["parent_checkpoint_sha256"],
            "checkpoint_sha256": training["checkpoint_sha256"],
        },
        "lineage": {
            "inheritance_status": inheritance_status,
            "inheritance_reason": decision.get("inheritance_reason"),
            "selected_artifact_id": decision["selected_artifact_id"],
        },
        "honest_candidate_guard": {"passed": honest[0], "reason": honest[1]},
        "predict_consistency": predict,
        "finish_configuration_bytes": configuration_bytes,
        "checks": round_checks.items,
        "checks_passed": round_checks.passed(),
    }


def predict_consistency(artifact, validation_path):
    """Two predict-entry calls on freshly loaded models must be byte-identical."""
    mount = artifact.directory
    rows = read_rows(validation_path)
    if not rows:
        raise ValueError("validation fixture is empty for the predict check")
    row = rows[0]
    sample = SimpleNamespace(task=TASK, dataset_key=DATASET, inputs=row["inputs"])
    previous = os.environ.get("CONTEST_ARTIFACT_PATH")
    os.environ["CONTEST_ARTIFACT_PATH"] = "checkpoint.npz"
    try:
        contest_submission.load_prediction_model.cache_clear()
        first = contest_submission.predict(sample, mount)
        contest_submission.load_prediction_model.cache_clear()
        second = contest_submission.predict(sample, mount)
    finally:
        if previous is None:
            os.environ.pop("CONTEST_ARTIFACT_PATH", None)
        else:
            os.environ["CONTEST_ARTIFACT_PATH"] = previous
        contest_submission.load_prediction_model.cache_clear()
    model = Model.load(artifact.checkpoint_path())
    expected = model.predict(read_dataset(
        validation_path, model.meta["task"], model.meta["classes"],
        model.meta["paths"])["x"][:1])[0]
    scores = [item["score"] for item in first]
    consistent = (json.dumps(first, ensure_ascii=False) ==
                  json.dumps(second, ensure_ascii=False))
    matches_model = all(abs(score - float(value)) <= 1e-12
                        for score, value in zip(scores, expected))
    return {"consistent": consistent and matches_model,
            "rows": 1, "classes": len(scores),
            "labels": [item["label"] for item in first],
            "outputs_sha256": hashlib.sha256(
                json.dumps(first, ensure_ascii=False).encode()).hexdigest()}


# ---------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------

def run_arm(name, *, recipe, package, scratch, round_paths, validation_path,
            fallback_round, classes, checks):
    template = scratch / ("arm-" + name)
    template.mkdir(parents=True, exist_ok=True)
    host = MockHost(package=package, scratch=template, classes=classes)
    host.add_initial_parent()
    host.parent_id = "local-A-initial"
    if recipe is None:
        os.environ.pop("CONTEST_GAS_RECIPE", None)
    else:
        os.environ["CONTEST_GAS_RECIPE"] = recipe
    os.environ["CONTEST_GAS_HISTORY"] = "state"
    os.environ["CONTEST_WORK"] = str(template / "work")
    Path(os.environ["CONTEST_WORK"]).mkdir(parents=True, exist_ok=True)
    os.environ.pop("CONTEST_TRAINING_POLICY", None)
    os.environ.pop("CONTEST_STRATEGY_THINKING", None)
    rounds = []
    cumulative = 0
    canonical_order = []
    for index, train_path in enumerate(round_paths, 1):
        train_ids = [row["id"] for row in read_rows(train_path)]
        segment_rows = len(train_ids)
        canonical_order.extend(train_ids)
        cumulative += segment_rows
        n_history = cumulative - segment_rows
        state_source = host.state_source(index)
        if index == 1:
            source = "empty"
        elif index == fallback_round:
            host.drop_state(index)
            state_source = None
            source = "parent_fallback"
        elif state_source is None:
            source = "parent_fallback"
        else:
            source = "state"
        expected_rounds = {}
        for round_number in range(1, index + 1):
            expected_rounds[str(round_number)] = len(
                read_rows(round_paths[round_number - 1]))
        expected = {
            "source": source,
            "n_after": cumulative,
            "n_current": segment_rows,
            "n_history": n_history,
            "n_merged": cumulative,
            "source_rounds": expected_rounds,
            "canonical_order": list(canonical_order),
            "inheritance_status": ("UNVERIFIED_NO_PRIOR_RECORD"
                                   if state_source is None
                                   else "MATCH"),
            "recipe": "legacy" if recipe is None else recipe,
        }
        result = run_round(host, checks, round_index=index,
                           train_path=train_path,
                           validation_path=validation_path,
                           state_source=state_source, reply="PROMOTE",
                           prefix="%s-r%02d" % (name, index), expected=expected)
        rounds.append(result)
        for item in result["checks"]:
            checks.add("%s.round%02d.%s" % (name, index, item["check"]),
                       item["passed"], item["detail"])
    return {"arm": name, "recipe": "legacy" if recipe is None else recipe,
            "history_mode": "state", "env": {
                "CONTEST_GAS_HISTORY": "state",
                "CONTEST_GAS_RECIPE": ("legacy" if recipe is None else recipe)},
            "rounds": rounds,
            "rounds_passed": all(item["checks_passed"] for item in rounds),
            "final_pool_rows": rounds[-1]["history"]["n_after"],
            "fallback_round": fallback_round}


def check_anchor(package, scratch, checks):
    """The no-pool legacy path must reproduce the round-2 checkpoint anchor."""
    output = scratch / "anchor-run"
    report = train_run(DATASET, package / "public" / "train.jsonl",
                       package / "public" / "validation.jsonl", output,
                       resume=package / "checkpoint.npz", epochs=1,
                       learning_rate=0.0003, stage_id="r2b-history-anchor")
    digest = checkpoint_digest(output / "checkpoint.npz")
    checks.equal("anchor.legacy_checkpoint_sha256", digest, LEGACY_ANCHOR)
    checks.equal("anchor.no_history_block", "history_fit" in report, False)
    checks.equal("anchor.legacy_steps", report["final_steps"] - report["initial_steps"], 4)
    return {"source": "official public A full train/validation, no history pool",
            "checkpoint_sha256": digest, "anchor": LEGACY_ANCHOR,
            "matches": digest == LEGACY_ANCHOR,
            "initial_steps": report["initial_steps"],
            "final_steps": report["final_steps"],
            "train_rows": report["train_rows"],
            "validation_rows": report["validation_rows"]}


CAPS_SCALE_SIZES = (2935, 3096, 5593)
CAPS_SCALE_LARGEST_CLASS = 1492
# Deterministic class shape of the frozen R6 replay pool (sum = 5593).
CAPS_SCALE_BASE_CLASSES = (1492, 1200, 1000, 800, 600, 501)


def _scale_class_counts(total):
    total_rows = sum(CAPS_SCALE_BASE_CLASSES)
    counts = [int(round(value * total / total_rows))
              for value in CAPS_SCALE_BASE_CLASSES]
    counts[0] += total - sum(counts)
    return counts


def caps_scale_check(checks, profile_config, scratch):
    """Show the safety caps do not prune replay-scale pools (synthetic data only).

    The frozen R6 replay pool reaches 2935 / 3096 / 5593 rows with the largest
    class at 1492 rows.  The real research pool is not read here (batch3-10 is
    out of scope for this role); same-shape synthetic arrays are used to verify
    the frozen caps (`per_class_cap=3000`, `max_samples=8000`,
    `max_state_bytes=16 MiB`) leave such pools unpruned and serialized below the
    byte cap.
    """
    config = gas_history.pool_config(profile_config)
    configured = {"max_samples": config["max_samples"],
                  "per_class_cap": config["per_class_cap"],
                  "max_state_bytes": config["max_state_bytes"]}
    checks.equal("caps.configured", configured,
                 {"max_samples": 8000, "per_class_cap": 3000,
                  "max_state_bytes": 16777216})
    rng = np.random.default_rng(20261118)
    features = 128
    largest = max(CAPS_SCALE_SIZES)
    feature_block = rng.normal(size=(largest, features))
    evidence = {"source": "synthetic same-shape arrays (no research/batch3-10 data)",
                "largest_class": CAPS_SCALE_LARGEST_CLASS, "pools": []}
    for total in CAPS_SCALE_SIZES:
        counts = _scale_class_counts(total)
        if max(counts) > CAPS_SCALE_LARGEST_CLASS:
            raise AssertionError("synthetic class shape exceeds the replay largest class")
        y = np.concatenate([np.full(count, label, dtype=np.int64)
                            for label, count in enumerate(counts)])
        merged, record = gas_history.merge_pool(
            gas_history.empty_pool(features), feature_block[:total], y,
            ["scale%05d" % index for index in range(total)],
            round_index=1, config=config)
        raw = gas_history.encode_pool(merged)
        pool = {"rows": total, "class_counts": counts,
                "largest_class": int(max(counts)),
                "n_after": len(merged),
                "pruned": dict(record["pruned"]),
                "npz_bytes": len(raw),
                "max_state_bytes": config["max_state_bytes"],
                "no_prune": (len(merged) == total
                             and not any(record["pruned"].values())),
                "bytes_under_cap": len(raw) < config["max_state_bytes"]}
        checks.equal("caps.scale.%d.rows" % total, pool["n_after"], total)
        checks.equal("caps.scale.%d.no_prune" % total, pool["no_prune"], True)
        checks.equal("caps.scale.%d.bytes_under_cap" % total,
                     pool["bytes_under_cap"], True)
        checks.add("caps.scale.%d.largest_class_le_cap" % total,
                   pool["largest_class"] <= config["per_class_cap"],
                   {"largest_class": pool["largest_class"],
                    "per_class_cap": config["per_class_cap"]})
        evidence["pools"].append(pool)
    evidence["all_unpruned"] = all(item["no_prune"] for item in evidence["pools"])
    return evidence


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def save_environment():
    return {key: os.environ.get(key) for key in ENV_KEYS}


def restore_environment(saved):
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def dir_bytes(directory):
    directory = Path(directory)
    files = [path for path in directory.rglob("*") if path.is_file()]
    return sum(path.stat().st_size for path in files), len(files)


def image_mode(args):
    """Real-image mode: 3-round state chain + one parent-artifact fallback round.

    Uses ``offline_smoke.round_trip`` (docker, 4C/8GB, ``--network none``,
    ``--read-only``, tmpfs workspace) with KEEP decisions.  The main chain keeps
    the state mount so pool growth, decision ``history`` evidence and lineage can
    be read; the fallback phase removes the state mount and mounts the declared
    round-1 candidate as the parent artifact, which is the only way to exercise
    the parent ``code_paths`` recovery branch while decisions stay KEEP.
    """
    import offline_smoke as smoke  # host-side tool; imported only for image mode

    script_started = time.perf_counter()
    package = (Path(args.baseline) / PACKAGE_NAME).resolve()
    if not (package / "checkpoint.npz").is_file() \
            or not (package / "public" / "train.jsonl").is_file():
        raise SystemExit("official public A package not found under --baseline")
    output_path = Path(args.image_output) if args.image_output else \
        Path(args.output).parent / "image-history-check.json"
    output_path = output_path.resolve()
    saved = save_environment()
    temporary = None
    if args.workdir:
        scratch = Path(args.workdir).resolve()
        scratch.mkdir(parents=True, exist_ok=True)
    else:
        temporary = tempfile.TemporaryDirectory(prefix="zhixun-history-image-")
        scratch = Path(temporary.name).resolve()
    try:
        checks = Checks()
        profile_config = json.loads(
            (PLATFORM_ROOT / "baselines" / "configs" / "A.json")
            .read_text(encoding="utf-8"))
        segments = tuple(int(part) for part in args.segments.split(",") if part)
        round_paths, validation_path = prepare_data(
            package, scratch, segments, args.validation_rows)
        expected_order = []
        for path in round_paths:
            expected_order.extend(row["id"] for row in read_rows(path))
        image_identity = smoke.docker_image_identity(args.image)
        checks.add("image.identity", bool(image_identity.get("id")),
                   {"tag": image_identity.get("tag"),
                    "id": image_identity.get("id"),
                    "size_bytes": image_identity.get("size_bytes")})
        baseline_id, artifacts = smoke.initial_artifact(package, scratch, "A")
        stderr_dir = scratch / "stderr"
        stderr_dir.mkdir()
        history = []
        state = (None, "")
        parent_id = baseline_id
        rounds = []
        for index, train_path in enumerate(round_paths, 1):
            root = scratch / ("round-%02d" % index)
            root.mkdir()
            observed, state = smoke.round_trip(
                args.image, DATASET, index, MAX_OUTPUT_TOKENS, validation_path,
                train_path, root, parent_id, artifacts, history, state,
                '{"action":"KEEP"}', parent_id, None,
                stderr_dir / ("A-%02d.stderr.jsonl" % index),
                score_via_prediction=False, gas_history="state", accept_ack=True)
            decision = smoke.read_decision(state[0], DATASET, index)
            candidate_id = observed["candidate_artifact_id"]
            candidate_checkpoint = artifacts[candidate_id][0]
            candidate_descriptor = artifacts[candidate_id][1]["artifact"]
            _, consistency = smoke.predict_consistency(
                args.image, DATASET, candidate_checkpoint, validation_path,
                candidate_id, candidate_descriptor, limit=2)
            state_size, state_files = dir_bytes(state[0])
            history_evidence = decision.get("history") or {}
            merge = history_evidence.get("merge_record") or {}
            rounds.append({
                "round": index,
                "container_wall_seconds": observed["wall_seconds"],
                "state": {"bytes": state_size, "file_count": state_files,
                          "sha256": observed["proposed_state_sha256"]},
                "candidate": {"artifact_id": candidate_id,
                              "file_count": len(observed["candidate_files"]),
                              "bytes": observed["candidate_bytes"],
                              "files": observed["candidate_files"],
                              "pool_files": [item["path"] for item in
                                             observed["candidate_files"]
                                             if item["path"].startswith("gas_history/")]},
                "history": {"source": history_evidence.get("source"),
                            "fallback_reason": history_evidence.get("fallback_reason"),
                            "recovery": history_evidence.get("recovery"),
                            "row_order": history_evidence.get("row_order"),
                            "caps": history_evidence.get("caps"),
                            "n_samples": history_evidence.get("n_samples"),
                            "n_after": merge.get("n_after"),
                            "n_current": merge.get("n_current"),
                            "n_history": (history_evidence.get("training_fit") or {}).get("n_history"),
                            "dedupe": merge.get("dedupe"),
                            "pruned": merge.get("pruned"),
                            "source_rounds": merge.get("source_rounds"),
                            "pool_fingerprint": history_evidence.get("pool_fingerprint"),
                            "manifest_sha256": history_evidence.get("manifest_sha256"),
                            "npz_sha256": history_evidence.get("npz_sha256")},
                "lineage": {"inheritance_status": (decision.get("lineage") or {}).get(
                                "inheritance", {}).get("status"),
                            "inheritance_reason": decision.get("inheritance_reason"),
                            "continuation": (decision.get("lineage") or {}).get("continuation"),
                            "parent_checkpoint_sha256": (decision.get("lineage") or {}).get(
                                "parent", {}).get("checkpoint_sha256"),
                            "candidate_checkpoint_sha256": (decision.get("lineage") or {}).get(
                                "candidate", {}).get("checkpoint_sha256")},
                "decision_sha256": hashlib.sha256(
                    json.dumps(decision, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
                "predict_consistency": consistency,
                "round_policy": observed["round_policy"],
            })
            checks.equal("state_chain.round%02d.pool_rows" % index,
                         merge.get("n_after"),
                         sum(segments[:index]))
            checks.equal("state_chain.round%02d.history_source" % index,
                         history_evidence.get("source"),
                         "empty" if index == 1 else "state")
            checks.equal("state_chain.round%02d.dedupe" % index,
                         merge.get("dedupe"),
                         {"added": segments[index - 1], "duplicate_id": 0,
                          "duplicate_content": 0, "conflict": 0})
            checks.equal("state_chain.round%02d.no_capacity_pruning" % index,
                         not any((merge.get("pruned") or {}).values()), True)
            checks.equal("state_chain.round%02d.row_order" % index,
                         history_evidence.get("row_order"), gas_history.ROW_ORDER)
            checks.equal("state_chain.round%02d.caps" % index,
                         history_evidence.get("caps"),
                         {"max_samples": 8000, "per_class_cap": 3000,
                          "max_state_bytes": 16777216})
            checks.equal("state_chain.round%02d.state_bytes_under_cap" % index,
                         state_size < profile_config["history_replay"]["max_state_bytes"],
                         True)
            checks.equal("state_chain.round%02d.candidate_has_pool_files" % index,
                         sorted(item["path"] for item in observed["candidate_files"]),
                         sorted(["checkpoint.npz"] + list(gas_history.relative_paths())))
            checks.equal("state_chain.round%02d.candidate_bytes_under_cap" % index,
                         observed["candidate_bytes"] < 64 * 1024 * 1024, True)
            checks.equal("state_chain.round%02d.predict_consistency" % index,
                         consistency["passed"], True)
            checks.equal("state_chain.round%02d.inheritance" % index,
                         (decision.get("lineage") or {}).get("inheritance", {}).get("status"),
                         "UNVERIFIED_NO_PRIOR_RECORD" if index == 1 else "MATCH")
            checks.equal("state_chain.round%02d.continuation" % index,
                         (decision.get("lineage") or {}).get("continuation", {}).get("passed"),
                         True)
            checks.equal("state_chain.round%02d.selection_keep" % index,
                         observed["effective_artifact_id"], parent_id)
            checks.add("state_chain.round%02d.decision_history_evidence" % index,
                       bool(history_evidence.get("merge_record"))
                       and bool(history_evidence.get("row_order")),
                       {"source": history_evidence.get("source"),
                        "row_order": history_evidence.get("row_order")})
            checks.equal("state_chain.round%02d.candidate_bytes_match_decision" % index,
                         observed["candidate_bytes"],
                         (history_evidence.get("candidate") or {}).get("bytes"))
            state_manifest_path = Path(state[0]) / "gas_history" / "manifest.json"
            state_manifest = json.loads(
                state_manifest_path.read_text(encoding="utf-8"))
            checks.equal("state_chain.round%02d.state_pool_bytes_match_decision" % index,
                         state_manifest.get("npz_bytes"),
                         history_evidence.get("state_bytes"))
            # offline_smoke.round_trip appends the round history record itself.
            parent_id = observed["effective_artifact_id"]
        state_pool, state_manifest = gas_history.load_pool(state[0])
        checks.equal("state_chain.final_pool_rows", len(state_pool), sum(segments))
        checks.equal("state_chain.canonical_order", state_pool.ids_list(), expected_order)
        checks.equal("state_chain.final_pool_pruned", dict(
            (state_manifest.get("pruned") or {})),
            {"per_class": 0, "total": 0, "bytes": 0})
        # Fallback phase: no state mount, parent is the declared round-1 candidate.
        # Only the baseline and that candidate are offered to this fixture so the
        # mock-host candidate ID space differs from the main chain (the submission
        # refuses an artifact ID that the host already offers).
        round_one_candidate = rounds[0]["candidate"]["artifact_id"]
        fallback_root = scratch / "fallback-round-02"
        fallback_root.mkdir()
        fallback_artifacts = {baseline_id: artifacts[baseline_id],
                             round_one_candidate: artifacts[round_one_candidate]}
        observed, fallback_state = smoke.round_trip(
            args.image, DATASET, 2, MAX_OUTPUT_TOKENS, validation_path,
            round_paths[1], fallback_root, round_one_candidate, fallback_artifacts,
            history, (None, ""), '{"action":"KEEP"}', round_one_candidate, None,
            stderr_dir / "A-02-fallback.stderr.jsonl",
            score_via_prediction=False, gas_history="state", accept_ack=True)
        fallback_decision = smoke.read_decision(fallback_state[0], DATASET, 2)
        fallback_history = fallback_decision.get("history") or {}
        fallback_merge = fallback_history.get("merge_record") or {}
        fallback_state_bytes, fallback_state_files = dir_bytes(fallback_state[0])
        fallback_parent_descriptor = artifacts[round_one_candidate][1]["artifact"]
        fallback_evidence = {
            "round": 2,
            "fixture_note": ("KEEP decisions do not advance the host parent, so this "
                             "fixture removes the state mount and mounts the declared "
                             "round-1 candidate artifact as the parent; the real host "
                             "would mount the selected artifact. The recovery branch is "
                             "the same."),
            "container_wall_seconds": observed["wall_seconds"],
            "parent_artifact_id": round_one_candidate,
            "state_mounted": False,
            "history_source": fallback_history.get("source"),
            "fallback_reason": fallback_history.get("fallback_reason"),
            "recovery": fallback_history.get("recovery"),
            "n_after": fallback_merge.get("n_after"),
            "n_history": (fallback_history.get("training_fit") or {}).get("n_history"),
            "dedupe": fallback_merge.get("dedupe"),
            "pruned": fallback_merge.get("pruned"),
            "source_rounds": fallback_merge.get("source_rounds"),
            "state_bytes": fallback_state_bytes,
            "state_file_count": fallback_state_files,
            "predict_consistency": None,
            "round_policy": observed["round_policy"],
        }
        checks.equal("fallback.history_source", fallback_history.get("source"),
                     "parent_fallback")
        checks.equal("fallback.parent_status",
                     (fallback_history.get("recovery") or {}).get("parent_status"), "loaded")
        checks.equal("fallback.state_status",
                     (fallback_history.get("recovery") or {}).get("state_status"),
                     "unavailable")
        checks.equal("fallback.fallback_reason", fallback_history.get("fallback_reason"), None)
        checks.equal("fallback.pool_rows", fallback_merge.get("n_after"),
                     sum(segments[:2]))
        checks.equal("fallback.n_history",
                     (fallback_history.get("training_fit") or {}).get("n_history"),
                     sum(segments[:1]))
        checks.equal("fallback.no_capacity_pruning",
                     not any((fallback_merge.get("pruned") or {}).values()), True)
        checks.equal("fallback.state_was_absent", len(list(
            fallback_state[0].glob("A-r*/decision.json"))), 1)
        checks.equal("fallback.parent_declared_code_paths",
                     sorted(fallback_parent_descriptor.get("code_paths") or []),
                     sorted(gas_history.relative_paths()))
        checks.equal("fallback.state_bytes_under_cap",
                     fallback_state_bytes < 16 * 1024 * 1024, True)
        checks.equal("fallback.dedupe", fallback_merge.get("dedupe"),
                     {"added": segments[1], "duplicate_id": 0,
                      "duplicate_content": 0, "conflict": 0})
        scale = None if args.skip_scale else caps_scale_check(
            checks, profile_config, scratch)
        evidence = {
            "format": "zhixun-r2b-history-image-check/1",
            "evidence_class": "LOCAL_OFFLINE_HOST_STUB_IMAGE",
            "purpose": ("real image + offline_smoke workspace-v2 host stub: 3-round "
                        "state chain (KEEP) and one state-less parent code_paths "
                        "fallback round for the cross-round history replay"),
            "image": image_identity,
            "container": {"command_prefix": smoke.BASE_RUN,
                          "cpus": 4, "memory": "8g", "network": "none",
                          "read_only": True,
                          "tmpfs": ["/workspace:rw,mode=1777", "/tmp:rw,mode=1777"],
                          "round_timeout_seconds": smoke.ROUND_TIMEOUT,
                          "docker_timeout_seconds": smoke.DOCKER_TIMEOUT},
            "fixture": {
                "dataset": DATASET,
                "package": public_identity(package),
                "segments": list(segments),
                "validation_rows": args.validation_rows,
                "decisions": "KEEP",
                "environment": {"CONTEST_GAS_HISTORY": "state"},
                "row_order": gas_history.ROW_ORDER,
                "caps": {"max_samples": 8000, "per_class_cap": 3000,
                         "max_state_bytes": 16777216},
                "caps_note": profile_config["history_replay"].get("caps_note"),
            },
            "state_chain": {"rounds": rounds, "final_pool_rows": len(state_pool),
                            "canonical_order_matches": state_pool.ids_list() == expected_order},
            "fallback": fallback_evidence,
            "caps_scale_check": scale,
            "checks": checks.items,
            "checks_passed": checks.passed(),
            "failures": checks.failures(),
            "duration_seconds_host": time.perf_counter() - script_started,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evidence, ensure_ascii=False,
                                          allow_nan=False, indent=2) + "\n",
                               encoding="utf-8")
        print(json.dumps({
            "evidence_class": evidence["evidence_class"],
            "image": image_identity,
            "checks_passed": evidence["checks_passed"],
            "check_count": len(evidence["checks"]),
            "failures": evidence["failures"],
            "pool_growth": [item["history"]["n_after"] for item in rounds],
            "fallback": {"source": fallback_history.get("source"),
                         "n_after": fallback_merge.get("n_after")},
            "output": str(output_path),
        }, ensure_ascii=False, indent=2))
        return 0 if evidence["checks_passed"] else 1
    finally:
        restore_environment(saved)
        if temporary is not None and not args.keep_work:
            temporary.cleanup()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True,
                        help="baseline directory that contains %s" % PACKAGE_NAME)
    parser.add_argument("--output", required=True,
                        help="evidence JSON path (host side, outside the image)")
    parser.add_argument("--workdir", help="scratch directory (default: temp dir)")
    parser.add_argument("--segments", default=",".join(str(v) for v in SEGMENTS),
                        help="comma separated public-train row counts per round")
    parser.add_argument("--validation-rows", type=int, default=VALIDATION_ROWS)
    parser.add_argument("--keep-work", action="store_true",
                        help="keep the scratch directory for inspection")
    parser.add_argument("--skip-anchor", action="store_true")
    parser.add_argument("--skip-scale", action="store_true",
                        help="skip the synthetic caps-scale (2935/3096/5593) check")
    parser.add_argument("--image", metavar="TAG",
                        help="run the real-image mode through offline_smoke.round_trip")
    parser.add_argument("--image-output",
                        help="evidence JSON path for --image mode "
                             "(default: <output dir>/image-history-check.json)")
    args = parser.parse_args(argv)
    if args.image:
        return image_mode(args)
    segments = tuple(int(part) for part in args.segments.split(",") if part)
    if len(segments) < 2 or any(count < 1 for count in segments):
        parser.error("at least two positive round segments are required")
    package = Path(args.baseline) / PACKAGE_NAME
    if not (package / "checkpoint.npz").is_file() \
            or not (package / "public" / "train.jsonl").is_file():
        raise SystemExit("official public A package not found under --baseline")
    output_path = Path(args.output)
    started = time.perf_counter()
    saved = save_environment()
    temporary = None
    if args.workdir:
        scratch = Path(args.workdir)
        scratch.mkdir(parents=True, exist_ok=True)
    else:
        temporary = tempfile.TemporaryDirectory(prefix="zhixun-history-e2e-")
        scratch = Path(temporary.name)
    try:
        profile_config = json.loads(
            (PLATFORM_ROOT / "baselines" / "configs" / "A.json")
            .read_text(encoding="utf-8"))
        classes = profile_config["classes"]
        round_paths, validation_path = prepare_data(
            package, scratch, segments, args.validation_rows)
        checks = Checks()
        checks.equal("data.segments", [len(read_rows(path)) for path in round_paths],
                     list(segments))
        checks.equal("data.validation_rows",
                     len(read_rows(validation_path)), args.validation_rows)
        arms = []
        fallback_round = FALLBACK_ROUND if len(segments) >= FALLBACK_ROUND else None
        for name, recipe, arm_fallback in (
                ("legacy", None, fallback_round),
                ("recipe", "r6_boundary_hard", None)):
            arms.append(run_arm(name, recipe=recipe, package=package,
                                scratch=scratch, round_paths=round_paths,
                                validation_path=validation_path,
                                fallback_round=arm_fallback,
                                classes=classes, checks=checks))
        for arm in arms:
            checks.equal("%s.final_pool_rows" % arm["arm"],
                         arm["final_pool_rows"], sum(segments))
            checks.equal("%s.rounds_all_checks" % arm["arm"],
                         arm["rounds_passed"], True)
            checks.equal("%s.pool_growth" % arm["arm"],
                         [item["history"]["n_after"] for item in arm["rounds"]],
                         [sum(segments[:index + 1])
                          for index in range(len(segments))])
            checks.equal("%s.canonical_order_all_rounds" % arm["arm"],
                         all(item["history"].get("canonical_order_matches", False)
                             for item in arm["rounds"]), True)
            checks.equal("%s.no_capacity_pruning" % arm["arm"],
                         all(not any((item["history"].get("pruned") or {}).values())
                             for item in arm["rounds"]), True)
        anchor = None
        if not args.skip_anchor:
            anchor = check_anchor(package, scratch, checks)
        scale = None
        if not args.skip_scale:
            scale = caps_scale_check(checks, profile_config, scratch)
        identity = public_identity(package)
        checks.equal("identity.parent_checkpoint_sha256",
                     identity["parent_checkpoint_sha256"],
                     digest_file(package / "checkpoint.npz"))
        evidence = {
            "format": EVIDENCE_FORMAT,
            "evidence_class": EVIDENCE_CLASS,
            "purpose": ("local host-side verification of the cross-round history "
                        "replay path (canonical pool order + state pool + parent "
                        "fallback + candidate carrying); no image, no network, no "
                        "real model"),
            "limits": {
                "docker": False, "network": False, "real_model": False,
                "official_public_data_only": True,
                "local_research_data_read": False,
                "image_runtime_seconds_recorded": False,
                "note": ("本角色不构建镜像，因此没有镜像内运行时间；记录的是同一轮次"
                         "在主机进程内的等价运行时间"),
            },
            "fixture": {
                "protocol": PROTOCOL,
                "dataset": DATASET,
                "parent": identity,
                "segments": list(segments),
                "validation_rows": args.validation_rows,
                "rounds": len(segments),
                "row_order": gas_history.ROW_ORDER,
                "caps": {"max_samples": profile_config["history_replay"]["max_samples"],
                         "per_class_cap": profile_config["history_replay"]["per_class_cap"],
                         "max_state_bytes":
                             profile_config["history_replay"]["max_state_bytes"]},
                "caps_note": profile_config["history_replay"].get("caps_note"),
                "promote_guard": ("stubbed True for the chain runs; the honest "
                                  "deterministic guard verdict is recorded per round"),
                "state_fallback": {"arm": FALLBACK_ARM, "round": fallback_round},
                "environment": {
                    "CONTEST_GAS_HISTORY": "state",
                    "CONTEST_GAS_RECIPE": ["legacy (unset)", "r6_boundary_hard"],
                },
            },
            "arms": arms,
            "anchor": anchor,
            "caps_scale_check": scale,
            "checks": checks.items,
            "checks_passed": checks.passed(),
            "failures": checks.failures(),
            "duration_seconds_local_in_process": time.perf_counter() - started,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(evidence, ensure_ascii=False,
                                          allow_nan=False, indent=2) + "\n",
                               encoding="utf-8")
        summary = {
            "evidence_class": EVIDENCE_CLASS,
            "checks_passed": evidence["checks_passed"],
            "check_count": len(evidence["checks"]),
            "failures": evidence["failures"],
            "row_order": gas_history.ROW_ORDER,
            "caps": evidence["fixture"]["caps"],
            "arms": [{"arm": arm["arm"], "recipe": arm["recipe"],
                      "final_pool_rows": arm["final_pool_rows"],
                      "pool_growth": [round_["history"]["n_after"]
                                      for round_ in arm["rounds"]],
                      "sources": [round_["history"]["source"]
                                  for round_ in arm["rounds"]],
                      "canonical_order_all_rounds": all(
                          round_["history"].get("canonical_order_matches", False)
                          for round_ in arm["rounds"]),
                      "no_capacity_pruning": all(
                          not any((round_["history"].get("pruned") or {}).values())
                          for round_ in arm["rounds"])}
                     for arm in arms],
            "caps_scale_all_unpruned": (scale or {}).get("all_unpruned"),
            "anchor_matches": (anchor or {}).get("matches"),
            "output": str(output_path),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if evidence["checks_passed"] else 1
    finally:
        restore_environment(saved)
        if temporary is not None and not args.keep_work:
            temporary.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
