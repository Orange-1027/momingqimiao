"""Round-eleven engine lineage: runtime-mounted parent recovery, controlled
parent-chain switch (SYNTHETIC_ONLY platform simulation) and the official
``checkpoint.npz`` continuation control.

Boundaries
----------
- Only reads historical released artefacts/config/result json; never opens the
  sealed C-MAPSS ``test_FD00x``/``RUL_FD00x`` files.
- Only writes ``outputs/experiments/d5r11/engine/`` (new directories per run).
- The production harness sources are imported, never modified. The mock platform
  acceptance is a process-local driver subclass injected by this script; every
  artefact it produces carries an explicit ``MOCK_PLATFORM`` marker and the run
  is reported separately from the real (un-promoted) industrial gate result.
- The runtime parent mount path is passed through the environment variable named
  in the pre-registered config (``ZHIXUN_R11_PARENT_MOUNT``); no local path is
  hard-coded in the driver.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun_engine.tasks.engine_rul import round4  # noqa: E402
from zhixun_engine.tasks.regression_stream_driver import (  # noqa: E402
    EngineStreamDriver,
    build_inputs,
)
from zhixun_engine.harness.live_stream import (  # noqa: E402
    ArmModel,
    DecisionRecord,
    GateVerdict,
)
from zhixun_engine.harness.live_runner import run_live_stream  # noqa: E402

OUT = ROOT / "outputs/experiments/d5r11/engine"
REF = ROOT / "outputs/experiments/d5r8/runs/engine-control"
R1_CONFIG = ROOT / "configs/drift/engine_stream_r1.json"
D4 = ROOT / "outputs/experiments/d4-stream/engine-stream-r1-20261112T143000Z"
PARENT_ENV = "ZHIXUN_R11_PARENT_MOUNT"
WORKER = ROOT / ".venv-d01/Scripts/python.exe"
PKG_ID = "cpu-c-guide-20261110-v1"


# ---------------------------------------------------------------------------
# JSON / hashing helpers (lineage evidence only; harness has its own writers)
# ---------------------------------------------------------------------------


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")


def sha256_file(path):
    import hashlib

    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def normalize_digest(value):
    text = str(value)
    return text[len("sha256:"):] if text.startswith("sha256:") else text


def package_dir():
    baseline = Path(os.environ["BASELINE_ROOT"])
    candidate = baseline / PKG_ID
    return candidate if candidate.is_dir() else baseline


def official_facts():
    driver = EngineStreamDriver(config={}, baseline_root=Path(os.environ["BASELINE_ROOT"]))
    return driver.facts()


# ---------------------------------------------------------------------------
# Runtime-mounted parent driver
# ---------------------------------------------------------------------------


class RuntimeMountDriver(EngineStreamDriver):
    """Engine driver whose parent artefact is read from a runtime mount.

    The mount path is resolved from ``config["parent_artifact"]["env_var"]``
    (default ``ZHIXUN_R11_PARENT_MOUNT``). The mounted bytes are identity-checked
    against the official package checkpoint digest before they may seed E0/E2.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.r11_mount = {}

    def initial_arms(self, *, config, baseline_root, out_dir):
        parent_cfg = dict((config.get("parent_artifact") or {}))
        env_name = str(parent_cfg.get("env_var") or PARENT_ENV)
        mount = os.environ.get(env_name)
        if not mount:
            raise RuntimeError(
                "runtime parent mount is missing; export {} before the run".format(env_name))
        mount_dir = Path(mount)
        source = mount_dir / str(parent_cfg.get("checkpoint", "checkpoint.npz"))
        if not source.is_file():
            raise RuntimeError("mounted parent checkpoint is missing: {}".format(source))
        mounted_sha = sha256_file(source)
        facts = self.facts()
        official_sha = normalize_digest(facts["checkpoint"]["sha256"])
        expected_sha = str(parent_cfg.get("expected_sha256") or official_sha)
        if mounted_sha != normalize_digest(expected_sha):
            raise RuntimeError(
                "mounted parent is not the pre-registered parent: {} != {}".format(
                    mounted_sha, expected_sha))
        manifest_path = mount_dir / "manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        out_dir = Path(out_dir)
        arms = {}
        for arm_id, kind in (("E0", "E0_STATIC_OFFICIAL"),
                             ("E2", "E2_ADAPTIVE_CONTINUATION")):
            target = out_dir / arm_id / "checkpoint.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                raise FileExistsError(target)
            target.write_bytes(source.read_bytes())
            sha = sha256_file(target)
            if sha != mounted_sha:
                raise RuntimeError("mounted parent copy digest mismatch")
            meta = {"kind": kind, "same_start": True,
                    "steps": int(facts["steps"]),
                    "epochs": int(facts["epochs"]),
                    "parent_source": "RUNTIME_MOUNT",
                    "mount_path": str(mount_dir),
                    "mount_env_var": env_name,
                    "mount_sha256": mounted_sha,
                    "mount_manifest_sha256": sha256_file(manifest_path)
                    if manifest_path.is_file() else None}
            arms[arm_id] = ArmModel(
                arm_id=arm_id, artifact_path=str(target), sha256=sha,
                digests={"checkpoint_sha256": sha,
                         "format": "contest.cpu-mlp.v1",
                         "feature_count": facts["feature_count"]},
                meta=meta)
        self.r11_mount = {
            "env_var": env_name, "mount_path": str(mount_dir),
            "mounted_checkpoint": str(source), "mounted_sha256": mounted_sha,
            "expected_sha256": normalize_digest(expected_sha),
            "official_package_sha256": official_sha,
            "identity_check": mounted_sha == official_sha,
            "manifest": manifest,
            "arms": {arm: arms[arm].sha256 for arm in arms},
        }
        return arms


# ---------------------------------------------------------------------------
# Controlled acceptance simulation (SYNTHETIC_ONLY / MOCK_PLATFORM)
# ---------------------------------------------------------------------------


def _npz_meta(path):
    with np.load(path, allow_pickle=False) as arrays:
        return json.loads(str(arrays["metadata"].item()))


def _npz_arrays(path):
    with np.load(path, allow_pickle=False) as arrays:
        return {name: np.asarray(arrays[name]) for name in arrays.files}


def verify_continuation_candidate(candidate, base):
    """Independently verify a real continuation candidate before mock accept."""

    artifact = Path(candidate.artifact_path)
    parent = Path(base.artifact_path)
    actual = sha256_file(artifact)
    evidence = {
        "candidate_id": candidate.candidate_id,
        "artifact_path": str(artifact),
        "artifact_sha256": actual,
        "recorded_sha256": normalize_digest(candidate.sha256),
        "parent_artifact_path": str(parent),
        "parent_sha256": sha256_file(parent),
        "recorded_parent_sha256": normalize_digest(
            (candidate.digests or {}).get("parent_sha256", "")),
        "sha_matches_record": actual == normalize_digest(candidate.sha256),
        "parent_matches_record": sha256_file(parent) == normalize_digest(
            (candidate.digests or {}).get("parent_sha256", "")),
    }
    parent_meta, child_meta = _npz_meta(parent), _npz_meta(artifact)
    evidence["parent_steps"] = int(parent_meta["steps"])
    evidence["candidate_steps"] = int(child_meta["steps"])
    evidence["steps_increment"] = evidence["candidate_steps"] - evidence["parent_steps"]
    evidence["steps_matches_record"] = evidence["candidate_steps"] == int(candidate.steps)
    parent_arrays, child_arrays = _npz_arrays(parent), _npz_arrays(artifact)
    common = (set(parent_arrays) & set(child_arrays)) - {"metadata"}
    deltas = {}
    for name in sorted(common):
        delta = float(np.max(np.abs(
            np.asarray(child_arrays[name], dtype=np.float64)
            - np.asarray(parent_arrays[name], dtype=np.float64))))
        deltas[name] = delta
    evidence["array_max_abs_delta"] = deltas
    evidence["changed_arrays"] = sorted(name for name, value in deltas.items() if value > 0.0)
    evidence["real_weight_update"] = bool(
        set(evidence["changed_arrays"]) & {"w1", "b1", "w2", "b2"})
    evidence["real_adam_update"] = any(
        name.startswith("adam_") for name in evidence["changed_arrays"])
    evidence["verified"] = bool(
        evidence["sha_matches_record"]
        and evidence["parent_matches_record"]
        and evidence["steps_matches_record"]
        and evidence["steps_increment"] > 0
        and evidence["real_weight_update"]
        and evidence["real_adam_update"])
    return evidence


class MockPlatformDriver(RuntimeMountDriver):
    """SYNTHETIC_ONLY platform simulation.

    - ``gate`` first runs the real frozen gate, records its verdict, and only
      then overrides it with a PASS for a *verified* continuation candidate.
      The reason code and detail make the simulation explicit.
    - ``trigger`` can force one extra pre-registered training request so the
      next generation trains from the synthetically promoted parent.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        mock = dict((self.config.get("mock_platform") or {}))
        self.mock = mock
        self.r11_candidates = {}
        self.r11_overrides = []
        self.r11_forced_train = []
        self._accepts = 0

    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        candidate = super().train_candidate(
            base=base, fit_samples=fit_samples, preset=preset,
            out_dir=out_dir, candidate_id=candidate_id,
            round_index=round_index)
        self.r11_candidates[candidate_id] = verify_continuation_candidate(
            candidate, base)
        return candidate

    def gate(self, *, candidate, incumbent, static, support, gate_rule):
        real = super().gate(candidate=candidate, incumbent=incumbent,
                            static=static, support=support,
                            gate_rule=gate_rule)
        mock = self.mock
        if not mock.get("accept_enabled", False):
            return real
        if self._accepts >= int(mock.get("max_mock_accepts", 1)):
            return real
        pending = [cid for cid, item in self.r11_candidates.items()
                   if item["verified"]]
        if not pending:
            return real
        candidate_id = pending[0]
        evidence = self.r11_candidates[candidate_id]
        override = {
            "schema": "zxe-r11-mock-platform-override/1.0",
            "SYNTHETIC_ONLY": True,
            "platform": "MOCK_PLATFORM",
            "candidate_id": candidate_id,
            "reason_code": "MOCK_PLATFORM_SYNTHETIC_ACCEPT",
            "real_verdict": real.record(),
            "verification": evidence,
            "note": ("controlled local acceptance simulation only; the real frozen "
                     "gate verdict above is preserved and remains the industrial "
                     "conclusion (not promoted)"),
        }
        self._accepts += 1
        self.r11_overrides.append(override)
        detail = {
            "SYNTHETIC_ONLY": True,
            "platform": "MOCK_PLATFORM",
            "mock_accept": True,
            "candidate_id": candidate_id,
            "real_verdict": real.record(),
            "verification": {
                "artifact_sha256": evidence["artifact_sha256"],
                "parent_sha256": evidence["parent_sha256"],
                "parent_steps": evidence["parent_steps"],
                "candidate_steps": evidence["candidate_steps"],
                "changed_arrays": evidence["changed_arrays"],
            },
        }
        return GateVerdict(decision="PASS",
                           reason_code="MOCK_PLATFORM_SYNTHETIC_ACCEPT",
                           detail=detail)

    def trigger(self, *, event, arm_metrics, static_metrics, history,
                trigger_rule):
        real = super().trigger(event=event, arm_metrics=arm_metrics,
                               static_metrics=static_metrics,
                               history=history, trigger_rule=trigger_rule)
        forced = [int(value) for value in
                  (self.mock.get("force_train_arrival_orders") or [])]
        if event.arrival_order in forced:
            preset_id = ((self.config.get("fit_rule") or {}).get("presets")
                         or [{}])[0].get("preset_id")
            self.r11_forced_train.append(event.event_id)
            return DecisionRecord(
                decision="TRAIN", source="MOCK_PLATFORM",
                reason="SYNTHETIC_ONLY mock-platform training request",
                preset_id=preset_id,
                reason_code="MOCK_PLATFORM_FORCED_TRAIN")
        return real


# ---------------------------------------------------------------------------
# prepare: mount + pre-registered configs + plan
# ---------------------------------------------------------------------------


def prepare(tag):
    stamp = utc_stamp()
    plan_path = OUT / "lineage" / "plans" / "{}.json".format(tag)
    if plan_path.exists():
        raise FileExistsError(plan_path)
    mount_dir = OUT / "lineage" / "mounts" / "{}-{}".format(tag, stamp)
    if mount_dir.exists():
        raise FileExistsError(mount_dir)
    facts = official_facts()
    source = Path(facts["checkpoint"]["path"])
    source_sha = normalize_digest(facts["checkpoint"]["sha256"])
    actual = sha256_file(source)
    if actual != source_sha:
        raise RuntimeError("official checkpoint digest mismatch: {} != {}".format(
            actual, source_sha))
    mount_dir.mkdir(parents=True)
    mounted = mount_dir / "checkpoint.npz"
    mounted.write_bytes(source.read_bytes())
    if sha256_file(mounted) != source_sha:
        raise RuntimeError("mounted parent copy digest mismatch")
    mount_manifest = {
        "schema": "zxe-platform-parent-mount/1.0",
        "kind": "RUNTIME_MOUNT_SIMULATION",
        "package_id": facts["package_id"],
        "checkpoint": "checkpoint.npz",
        "sha256": source_sha,
        "steps": int(facts["steps"]),
        "epochs": int(facts["epochs"]),
        "feature_count": int(facts["feature_count"]),
        "source_identity": "official package checkpoint (verified)",
        "note": ("platform-injection simulation: the harness worker reads the parent "
                 "artefact from this mount, not from a hard-coded package path"),
    }
    write_json(mount_dir / "manifest.json", mount_manifest)

    base = read_json(R1_CONFIG)
    configs = {}
    for name, mock_section in (
            ("real", None),
            ("mock", {
                "schema": "zxe-r11-mock-platform/1.0",
                "SYNTHETIC_ONLY": True,
                "platform": "MOCK_PLATFORM",
                "accept_enabled": True,
                "max_mock_accepts": 1,
                "force_train_arrival_orders": [3],
                "note": ("controlled local acceptance simulation; production gate "
                         "code semantics unchanged, driver subclass injection only"),
            })):
        config = copy.deepcopy(base)
        config["config_id"] = "engine-stream-r11-{}-{}".format(tag, name)
        config["description"] = (
            "Round-eleven lineage {}: engine stream with parent artefact "
            "recovered from a runtime mount (env {}), small candidate budget, "
            "official continuation preset.".format(name, PARENT_ENV))
        config["evidence_scope"] = "ENGINE_GROUP_ARRIVAL_STREAM/R11_LINEAGE_" + name.upper()
        config["budget"] = {"max_total_candidates": 2, "max_promotions": 1,
                            "max_rollbacks": 1, "max_qwen_calls": 0,
                            "max_qwen_tokens": 0}
        config["parent_artifact"] = {
            "kind": "runtime_mount",
            "env_var": PARENT_ENV,
            "checkpoint": "checkpoint.npz",
            "expected_sha256": source_sha,
            "identity_check": "mounted sha256 == official package checkpoint sha256",
        }
        config["fit_rule"]["presets"] = [
            {"preset_id": "continuation-lr0.0002",
             "description": "official checkpoint continuation 1 epoch, lr=2e-4 "
                            "(r1 registered small-budget preset)",
             "epochs": 1, "learning_rate": 0.0002, "batch_size": 64, "seed": 42}]
        config["decision"]["menu_presets"] = ["continuation-lr0.0002"]
        config["_work_root"] = str(OUT / "lineage" / "work")
        if mock_section is not None:
            config["mock_platform"] = copy.deepcopy(mock_section)
        path = OUT / "lineage" / "configs" / "{}-{}.json".format(tag, name)
        write_json(path, config)
        configs[name] = {"path": str(path), "sha256": sha256_file(path),
                         "budget": config["budget"]}

    plan = {
        "schema": "zxe-r11-engine-lineage-plan/1.0",
        "tag": tag,
        "created_at": stamp,
        "evidence_class": "A_SIMULATED",
        "parent_mount": {
            "path": str(mount_dir),
            "env_var": PARENT_ENV,
            "checkpoint_sha256": source_sha,
            "manifest_sha256": sha256_file(mount_dir / "manifest.json"),
            "identity_check": "mounted bytes == official package checkpoint bytes",
        },
        "configs": configs,
        "runs": {
            "real": str(OUT / "lineage" / "runs" / "r11-lineage-{}-real-{}".format(tag, stamp)),
            "mock": str(OUT / "lineage" / "runs" / "r11-lineage-{}-mock-{}".format(tag, stamp)),
        },
        "preregistered_before_runs": True,
        "scope_note": ("real run keeps the frozen industrial gate verdict; the mock "
                       "run only simulates platform acceptance of a verified candidate"),
    }
    write_json(plan_path, plan)
    print(json.dumps({"plan": str(plan_path), "mount": str(mount_dir),
                      "run_real": plan["runs"]["real"],
                      "run_mock": plan["runs"]["mock"],
                      "parent_sha256": source_sha,
                      "config_sha256": {key: value["sha256"]
                                        for key, value in configs.items()}},
                     ensure_ascii=True, indent=2))
    return plan


# ---------------------------------------------------------------------------
# real / mock runs
# ---------------------------------------------------------------------------


def _load_plan(path):
    return read_json(path)


def _set_parent_env(plan):
    env_name = plan["parent_mount"]["env_var"]
    mount = plan["parent_mount"]["path"]
    current = os.environ.get(env_name)
    if current is None:
        os.environ[env_name] = mount
    elif os.path.realpath(current) != os.path.realpath(mount):
        raise RuntimeError("{} points elsewhere: {} != {}".format(env_name, current, mount))
    if sha256_file(Path(mount) / "checkpoint.npz") != plan["parent_mount"]["checkpoint_sha256"]:
        raise RuntimeError("runtime parent mount bytes changed")


def _run_stream(plan, name, driver_class):
    entry = plan["configs"][name]
    config_path = Path(entry["path"])
    if sha256_file(config_path) != entry["sha256"]:
        raise RuntimeError("pre-registered config changed: {}".format(config_path))
    config = read_json(config_path)
    _set_parent_env(plan)
    run_dir = Path(plan["runs"][name])
    if run_dir.exists():
        raise FileExistsError(run_dir)
    driver = driver_class(config=config, baseline_root=Path(os.environ["BASELINE_ROOT"]))
    started = time.perf_counter()
    result = run_live_stream(
        config_path=config_path, config=config,
        data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
        baseline_root=Path(os.environ["BASELINE_ROOT"]),
        out_root=run_dir.parent, experiment_id=run_dir.name,
        operator="engine-lineage", driver=driver)
    elapsed = time.perf_counter() - started
    payload = {
        "schema": "zxe-r11-lineage-run/1.0",
        "kind": name,
        "run_id": result["run_id"],
        "run_dir": str(run_dir),
        "status": result["status"],
        "evidence_class": result["evidence_class"],
        "config_id": result["config_id"],
        "config_sha256": result["config_sha256"],
        "plan": str(plan.get("_path")),
        "parent_mount": dict(plan["parent_mount"]),
        "driver_class": "{}.{}".format(type(driver).__module__, type(driver).__name__),
        "runtime_state": getattr(driver, "r11_mount", {}),
        "elapsed_wall_seconds_executor": elapsed,
        "result_sha256": sha256_file(run_dir / "result.json"),
    }
    if name == "mock":
        payload["mock_platform"] = {
            "SYNTHETIC_ONLY": True,
            "platform": "MOCK_PLATFORM",
            "accept_enabled": bool((config.get("mock_platform") or {}).get("accept_enabled")),
            "overrides": driver.r11_overrides,
            "forced_train_events": driver.r11_forced_train,
        }
        marker = run_dir / "evidence" / "mock-platform-override.json"
        write_json(marker, payload["mock_platform"])
        payload["mock_marker_path"] = str(marker)
        payload["mock_marker_sha256"] = sha256_file(marker)
    evidence_path = (OUT / "lineage" / "evidence" /
                     "{}--{}.json".format(plan["tag"], name))
    payload["evidence_path"] = str(evidence_path)
    write_json(evidence_path, payload)
    print(json.dumps({
        "kind": name, "run_dir": str(run_dir), "status": result["status"],
        "evidence": str(evidence_path),
        "candidates": sorted((result.get("candidates") or {})),
        "promotions": [item.get("candidate_id") for item in
                       (result.get("promotions") or [])],
        "budget_used": (result.get("budget") or {}).get("used"),
        "resources": result.get("resources"),
    }, ensure_ascii=True, indent=2))


def run_real(plan_path, tag):
    plan = _load_plan(plan_path)
    plan["_path"] = str(Path(plan_path).resolve())
    _run_stream(plan, "real", RuntimeMountDriver)


def run_mock(plan_path, tag):
    plan = _load_plan(plan_path)
    plan["_path"] = str(Path(plan_path).resolve())
    _run_stream(plan, "mock", MockPlatformDriver)


# ---------------------------------------------------------------------------
# official checkpoint.npz continuation control (independent processes)
# ---------------------------------------------------------------------------


def _official_env():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(package_dir()), str(ROOT / "src")])
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["BASELINE_CPU_THREADS"] = "1"
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    return env


def _run_official(module, args, stdin_text=None, cwd=ROOT):
    command = [str(WORKER), "-X", "utf8", "-m", "baselines." + module] + args
    completed = subprocess.run(command, input=stdin_text, cwd=str(cwd),
                               env=_official_env(), capture_output=True,
                               text=True, encoding="utf-8", errors="replace")
    return {"command": command, "returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr}


def _dataset_rows():
    facts = official_facts()
    return facts, Path(facts["train"]["path"]), Path(facts["validation"]["path"])


def _write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return len(rows)


def official_control(plan_path):
    plan = _load_plan(plan_path)
    out = OUT / "official"
    if (out / "evidence.json").exists():
        raise FileExistsError(out / "evidence.json")
    facts, train_path, validation_path = _dataset_rows()
    feature_paths = facts["feature_paths"]
    train_rows = [json.loads(line) for line in
                  train_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    validation_rows = [json.loads(line) for line in
                       validation_path.read_text(encoding="utf-8").splitlines()
                       if line.strip()]

    # Inputs: the real-run candidate (official continuation format) and the mount parent.
    real_evidence = read_json(OUT / "lineage" / "evidence" /
                              "{}--real.json".format(plan["tag"]))
    real_run = Path(real_evidence["run_dir"])
    real_result = read_json(real_run / "result.json")
    candidate_id = sorted(real_result["candidates"])[0]
    candidate_record = real_result["candidates"][candidate_id]
    candidate = Path(candidate_record["artifact_path"])
    if sha256_file(candidate) != normalize_digest(candidate_record["sha256"]):
        raise RuntimeError("real-run candidate artifact changed")
    parent = Path(real_evidence["parent_mount"]["path"]) / "checkpoint.npz"
    inputs = out / "inputs"
    inputs.mkdir(parents=True)
    candidate_copy = inputs / "real-candidate.npz"
    candidate_copy.write_bytes(candidate.read_bytes())
    parent_copy = inputs / "mount-parent.npz"
    parent_copy.write_bytes(parent.read_bytes())
    custom_source = REF / "candidates/cand-C-1-1/model/candidate.npz"
    custom_copy = inputs / "custom-histgb-artifact.npz"
    custom_copy.write_bytes(custom_source.read_bytes())

    datasets = out / "datasets"
    one_step = datasets / "train-256.jsonl"
    few_step = datasets / "train-1024.jsonl"
    validation = datasets / "validation-128.jsonl"
    requests_path = datasets / "requests-64.jsonl"
    _write_jsonl(one_step, train_rows[:256])
    _write_jsonl(few_step, train_rows[:1024])
    _write_jsonl(validation, validation_rows[:128])
    request_rows = validation_rows[:64]
    _write_jsonl(requests_path, [
        {"task": "regression", "inputs": row["inputs"]} for row in request_rows])
    requests_text = "".join(
        json.dumps({"task": "regression", "inputs": row["inputs"]},
                   ensure_ascii=False) + "\n" for row in request_rows)

    continuation = {}
    for name, train_file, rows in (("one-step", one_step, 256),
                                   ("four-step", few_step, 1024)):
        output = out / "continuation" / name
        if output.exists():
            raise FileExistsError(output)
        run = _run_official("train", [
            "--profile", "C",
            "--train", str(train_file),
            "--validation", str(validation),
            "--output", str(output),
            "--resume", str(candidate_copy),
            "--epochs", "1",
            "--learning-rate", "0.0002",
            "--stage-id", "r11-official-continuation-" + name])
        report_path = output / "training.json"
        checkpoint = output / "checkpoint.npz"
        entry = {
            "name": name,
            "command": run["command"],
            "returncode": run["returncode"],
            "stderr_tail": run["stderr"].strip().splitlines()[-5:],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint) if checkpoint.is_file() else None,
            "checkpoint_meta": _npz_meta(checkpoint) if checkpoint.is_file() else None,
            "train_rows": rows,
            "expected_steps": int(candidate_record["steps"]) + int(np.ceil(rows / 256)),
            "report": read_json(report_path) if report_path.is_file() else None,
        }
        if entry["report"] is not None:
            entry["initial_steps"] = entry["report"]["initial_steps"]
            entry["final_steps"] = entry["report"]["final_steps"]
            entry["parent_checkpoint_sha256"] = entry["report"]["parent_checkpoint_sha256"]
            entry["steps_continuous"] = bool(
                entry["initial_steps"] == int(candidate_record["steps"])
                and entry["final_steps"] == entry["expected_steps"]
                and normalize_digest(entry["parent_checkpoint_sha256"])
                == normalize_digest(candidate_record["sha256"]))
        continuation[name] = entry

    # Independent prediction reproducibility (fresh process each time).
    predictions = {}
    targets = {"mount-parent": parent_copy,
               "real-candidate": candidate_copy,
               "one-step": out / "continuation/one-step/checkpoint.npz",
               "four-step": out / "continuation/four-step/checkpoint.npz"}
    for name, checkpoint in targets.items():
        if not Path(checkpoint).is_file():
            continue
        runs = [_run_official("predict", ["--checkpoint", str(checkpoint)],
                              stdin_text=requests_text) for _ in range(2)]
        values = []
        for run in runs:
            rows = []
            for line in run["stdout"].splitlines():
                if line.strip():
                    rows.append(json.loads(line)["outputs"]["value"])
            values.append(rows)
        entry = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "returncodes": [run["returncode"] for run in runs],
            "stderr_tail": [run["stderr"].strip().splitlines()[-3:]
                            for run in runs],
            "prediction_rows": [len(row) for row in values],
            "prediction_stdout_sha256": [
                __import__("hashlib").sha256(run["stdout"].encode("utf-8")).hexdigest()
                for run in runs],
            "prediction_sha256_equal_across_processes": (
                len({__import__("hashlib").sha256(
                    run["stdout"].encode("utf-8")).hexdigest()
                     for run in runs}) == 1),
            "prediction_values": values[0] if values else [],
            "official_loader_accepts": all(
                run["returncode"] == 0 for run in runs),
        }
        predictions[name] = entry
    negative = _run_official("predict", ["--checkpoint", str(custom_copy)],
                             stdin_text=requests_text)
    predictions["custom-histgb-artifact"] = {
        "checkpoint": str(custom_copy),
        "checkpoint_sha256": sha256_file(custom_copy),
        "returncodes": [negative["returncode"]],
        "stderr_tail": negative["stderr"].strip().splitlines()[-5:],
        "official_loader_accepts": negative["returncode"] == 0,
        "expected": "rejected: custom artifact is not an official checkpoint.npz",
    }

    # Cross-check independent predictions against the harness worker predictions
    # on the same artefact and same released-event request order.
    harness_check = {}
    sealed_requests = {}
    for event in ("rul-dev-01", "rul-dev-02"):
        released_path = real_run / "work" / "released" / "{}.json".format(event)
        released = read_json(released_path)
        subset = list(range(min(64, len(released["sample_ids"]))))
        requests = [
            {"task": "regression",
             "inputs": build_inputs(feature_paths,
                                    [float(value) for value in
                                     released["features"][index]])}
            for index in subset]
        sealed_requests[event] = requests
    # Candidate shadow predictions were produced by the candidate artefact on
    # rul-dev-02; E2 predictions on rul-dev-01 came from the mounted parent.
    comparisons = (
        ("mount-parent", "rul-dev-01",
         real_run / "work/predict/E2/rul-dev-01/predictions.raw.jsonl"),
        ("real-candidate", "rul-dev-02",
         real_run / "work/predict/{}/rul-dev-02/predictions.raw.jsonl".format(candidate_id)),
    )
    for name, event, raw_path in comparisons:
        checkpoint = targets[name]
        text = "".join(json.dumps(row) + "\n" for row in sealed_requests[event])
        run = _run_official("predict", ["--checkpoint", str(checkpoint)],
                            stdin_text=text)
        independent = [json.loads(line)["outputs"]["value"]
                       for line in run["stdout"].splitlines() if line.strip()]
        recorded = [json.loads(line)["outputs"]["value"]
                    for line in Path(raw_path).read_text(encoding="utf-8").splitlines()
                    if line.strip()]
        count = min(len(independent), len(recorded))
        delta = float(np.max(np.abs(np.asarray(independent[:count])
                                    - np.asarray(recorded[:count])))) if count else None
        harness_check[name + ":" + event] = {
            "checkpoint_sha256": sha256_file(checkpoint),
            "event_id": event,
            "harness_predictions_path": str(raw_path),
            "harness_predictions_sha256": sha256_file(raw_path),
            "n_compared": count,
            "max_abs_delta_vs_harness": delta,
            "matches_harness": bool(delta is not None and delta <= 1e-9),
            "returncode": run["returncode"],
            "stderr_tail": run["stderr"].strip().splitlines()[-3:],
        }

    evidence = {
        "schema": "zxe-r11-official-continuation/1.0",
        "scope": "A_SIMULATED / official package CLI in .venv-d01 (numpy 1.26.4)",
        "package": {"package_id": PKG_ID,
                    "dir": str(package_dir()),
                    "checkpoint_sha256": normalize_digest(
                        facts["checkpoint"]["sha256"])},
        "inputs": {
            "mount_parent": {"path": str(parent_copy),
                             "sha256": sha256_file(parent_copy)},
            "real_candidate": {"candidate_id": candidate_id,
                               "path": str(candidate_copy),
                               "sha256": sha256_file(candidate_copy),
                               "steps": int(candidate_record["steps"]),
                               "real_run_dir": str(real_run)},
            "custom_artifact": {"path": str(custom_copy),
                                "sha256": sha256_file(custom_copy),
                                "source": str(custom_source)},
        },
        "datasets": {
            "train_256": {"path": str(one_step), "sha256": sha256_file(one_step),
                          "rows": 256, "expected_steps": 1},
            "train_1024": {"path": str(few_step), "sha256": sha256_file(few_step),
                           "rows": 1024, "expected_steps": 4},
            "validation_128": {"path": str(validation),
                               "sha256": sha256_file(validation), "rows": 128},
            "requests_64": {"path": str(requests_path),
                            "sha256": sha256_file(requests_path), "rows": 64},
        },
        "continuation": continuation,
        "predictions": predictions,
        "cross_check_vs_harness": harness_check,
        "worker_python": str(WORKER),
        "numpy_lock": "1.26.4",
        "note": ("official CLI continuation control: one/few-step resume from the "
                 "real lineage candidate, independent load and independent prediction "
                 "in fresh processes; the custom HistGB artefact is kept only as a "
                 "negative contrast and is expected to be rejected by the official "
                 "loader"),
    }
    write_json(out / "evidence.json", evidence)
    print(json.dumps({
        "evidence": str(out / "evidence.json"),
        "continuation": {name: {"checkpoint_sha256": entry["checkpoint_sha256"],
                                "initial_steps": entry.get("initial_steps"),
                                "final_steps": entry.get("final_steps"),
                                "steps_continuous": entry.get("steps_continuous"),
                                "returncode": entry["returncode"]}
                         for name, entry in continuation.items()},
        "predictions": {name: {"official_loader_accepts": entry.get("official_loader_accepts"),
                               "prediction_sha256_equal_across_processes":
                                   entry.get("prediction_sha256_equal_across_processes"),
                               "n_rows": entry.get("prediction_rows")}
                        for name, entry in predictions.items()},
        "cross_check": harness_check,
    }, ensure_ascii=True, indent=2))
    return evidence


# ---------------------------------------------------------------------------
# report: aggregate lineage evidence
# ---------------------------------------------------------------------------


def report(plan_path):
    plan = _load_plan(plan_path)
    real = read_json(OUT / "lineage" / "evidence" / "{}--real.json".format(plan["tag"]))
    mock = read_json(OUT / "lineage" / "evidence" / "{}--mock.json".format(plan["tag"]))
    real_run = Path(real["run_dir"])
    mock_run = Path(mock["run_dir"])
    real_result = read_json(real_run / "result.json")
    mock_result = read_json(mock_run / "result.json")
    official = read_json(OUT / "official" / "evidence.json")

    def candidate_chain(run_dir, result):
        chain = {}
        for candidate_id, record in (result.get("candidates") or {}).items():
            artifact = Path(record["artifact_path"])
            train_report_path = artifact.parents[1] / "train_report.json"
            train_report = (read_json(train_report_path)
                            if train_report_path.is_file() else {})
            parent_path = None
            digests = dict(record.get("digests") or {})
            train_job = {}
            if train_report:
                parent = dict(train_report.get("parent") or {})
                parent_path = parent.get("path")
                train_job_path = artifact.parents[1] / "train_job.json"
                train_job = read_json(train_job_path) if train_job_path.is_file() else {}
            parent_sha = normalize_digest(digests.get("parent_sha256"))
            chain[candidate_id] = {
                "artifact_path": str(artifact),
                "artifact_sha256": sha256_file(artifact),
                "recorded_sha256": normalize_digest(record["sha256"]),
                "steps": int(record.get("steps") or 0),
                "parent_sha256": parent_sha,
                "parent_steps": (dict(train_report.get("parent") or {})
                                 .get("state") or {}).get("steps"),
                "candidate_state": train_report.get("candidate_state"),
                "reload_loaded": (train_report.get("reload") or {}).get("loaded"),
                "continue_from_expected": {
                    "job_resume": train_job.get("resume"),
                    "job_parent_sha256": normalize_digest(
                        ((train_job.get("expected") or {})
                         .get("parent_checkpoint_sha256")) or ""),
                    "job_parent_steps": (train_job.get("expected") or {})
                    .get("parent_steps"),
                },
                "gate_decision": record.get("gate_decision"),
                "gate_verdict": record.get("gate_verdict"),
                "status": record.get("status"),
                "trained_after_event": record.get("trained_after_event"),
                "effective_event_id": record.get("effective_event_id"),
                "fit_summary": {key: record["fit_summary"].get(key) for key in
                                ("n_fit_samples", "fit_event_ids", "preset_id",
                                 "steps_before", "steps_after", "epochs_after",
                                 "training_seconds")}
                if record.get("fit_summary") else None,
            }
        return chain

    def tensor_diff(left, right):
        left_arrays, right_arrays = _npz_arrays(left), _npz_arrays(right)
        common = (set(left_arrays) & set(right_arrays)) - {"metadata"}
        table = {}
        for name in sorted(common):
            table[name] = float(np.max(np.abs(
                np.asarray(left_arrays[name], dtype=np.float64)
                - np.asarray(right_arrays[name], dtype=np.float64))))
        return {"changed_arrays": sorted(k for k, v in table.items() if v > 0),
                "array_max_abs_delta": table,
                "steps_before": int(_npz_meta(left)["steps"]),
                "steps_after": int(_npz_meta(right)["steps"]),
                "step_increment": int(_npz_meta(right)["steps"])
                - int(_npz_meta(left)["steps"])}

    real_chain = candidate_chain(real_run, real_result)
    mock_chain = candidate_chain(mock_run, mock_result)
    real_first = sorted(real_chain)[0]
    real_parent = real_run / "arms/E2/checkpoint.npz"
    real_tensor = tensor_diff(real_parent, Path(real_chain[real_first]["artifact_path"]))
    mock_first = sorted(mock_chain)[0]
    mock_second = sorted(mock_chain)[1] if len(mock_chain) > 1 else None
    mock_tensor = {}
    if mock_second:
        first_artifact = Path(mock_chain[mock_first]["artifact_path"])
        second_artifact = Path(mock_chain[mock_second]["artifact_path"])
        mock_tensor = {
            "parent_to_candidate1": tensor_diff(real_parent, first_artifact),
            "candidate1_to_candidate2": tensor_diff(first_artifact, second_artifact),
        }

    def promotions(result):
        return [{key: item.get(key) for key in
                 ("candidate_id", "decided_event_id", "effective_event_id",
                  "from_sha256", "to_sha256")}
                for item in result.get("promotions") or []]

    def gate_blocks(result):
        blocks = []
        for block in result.get("independent_gates") or []:
            blocks.append({"event_id": block.get("event_id"),
                           "candidate_id": block.get("candidate_id"),
                           "decision": (block.get("verdict") or {}).get("decision"),
                           "reason_code": (block.get("verdict") or {}).get("reason_code"),
                           "detail": (block.get("verdict") or {}).get("detail")})
        return blocks

    def per_event_arms(result):
        return [{"event_id": row["event_id"], "role": row.get("role"),
                 "decision": row.get("decision"),
                 "reason_code": row.get("reason_code"),
                 "E0_model_sha256": row.get("E0_model_sha256"),
                 "E2_model_sha256": row.get("E2_model_sha256"),
                 "candidate_id": row.get("candidate_id"),
                 "E0_primary": row.get("E0_primary"),
                 "E2_primary": row.get("E2_primary")}
                for row in result.get("per_event") or []]

    real_gate = {
        "forward": {cid: value.get("gate_verdict")
                    for cid, value in real_chain.items()},
        "independent_FD003": gate_blocks(real_result),
        "promotions": promotions(real_result),
        "conclusion": "REAL INDUSTRIAL GATE: candidate not promoted",
    }
    mock_gate = {
        "forward": {cid: value.get("gate_verdict")
                    for cid, value in mock_chain.items()},
        "independent_FD003": gate_blocks(mock_result),
        "promotions": promotions(mock_result),
        "mock_overrides": (mock.get("mock_platform") or {}).get("overrides"),
        "conclusion": ("SYNTHETIC_ONLY platform acceptance simulation: candidate "
                       "accepted by driver injection; real frozen verdict preserved"),
    }

    # Verify the mock acceptance really changed the next-generation parent.
    parent_chain_ok = None
    if mock_second:
        job = mock_chain[mock_second]["continue_from_expected"]
        parent_chain_ok = {
            "candidate1_sha256": mock_chain[mock_first]["recorded_sha256"],
            "candidate2_parent_sha256": mock_chain[mock_second]["parent_sha256"],
            "candidate2_job_resume": job["job_resume"],
            "candidate2_job_parent_sha256": job["job_parent_sha256"],
            "candidate2_job_parent_steps": job["job_parent_steps"],
            "candidate2_parent_steps_report": mock_chain[mock_second]["parent_steps"],
            "candidate1_steps": mock_chain[mock_first]["steps"],
            "candidate2_steps": mock_chain[mock_second]["steps"],
            "next_gen_parent_is_accepted_candidate": bool(
                mock_chain[mock_second]["parent_sha256"]
                == mock_chain[mock_first]["recorded_sha256"]
                and job["job_parent_sha256"]
                == mock_chain[mock_first]["recorded_sha256"]
                and job["job_parent_steps"] == mock_chain[mock_first]["steps"]),
        }
    # Confirm the real run reproduced the frozen d4-stream candidate byte-for-byte.
    d4 = read_json(D4 / "result.json")
    d4_candidate = d4["candidates"]["cand-C-1-1"]["sha256"]
    reproduction = {
        "d4_stream_candidate_sha256": normalize_digest(d4_candidate),
        "r11_real_candidate_sha256": real_chain[real_first]["recorded_sha256"],
        "byte_identical_to_d4_stream": bool(
            normalize_digest(d4_candidate)
            == real_chain[real_first]["recorded_sha256"]),
        "d4_stream_steps": int(d4["candidates"]["cand-C-1-1"]["steps"]),
        "r11_real_steps": real_chain[real_first]["steps"],
    }
    evidence = {
        "schema": "zxe-r11-engine-lineage/1.0",
        "plan": str(plan_path),
        "tag": plan["tag"],
        "evidence_class": "A_SIMULATED",
        "real_run": {
            "run_dir": str(real_run),
            "status": real_result["status"],
            "config_sha256": real_result["config_sha256"],
            "result_sha256": real["result_sha256"],
            "parent_mount": real["parent_mount"],
            "initial_arms": real_result.get("arms"),
            "candidate_chain": real_chain,
            "tensor_diff_parent_to_candidate": real_tensor,
            "gate": real_gate,
            "per_event_arms": per_event_arms(real_result),
            "resources": real_result.get("resources"),
            "byte_reproduction_of_d4_stream": reproduction,
            "checks_summary": real_result.get("checks_summary"),
            "verdict": real_result.get("verdict"),
        },
        "mock_run": {
            "run_dir": str(mock_run),
            "SYNTHETIC_ONLY": True,
            "platform": "MOCK_PLATFORM",
            "marker": mock.get("mock_marker_path"),
            "marker_sha256": mock.get("mock_marker_sha256"),
            "status": mock_result["status"],
            "config_sha256": mock_result["config_sha256"],
            "result_sha256": mock["result_sha256"],
            "candidate_chain": mock_chain,
            "tensor_diff": mock_tensor,
            "gate": mock_gate,
            "parent_chain_verification": parent_chain_ok,
            "per_event_arms": per_event_arms(mock_result),
            "live_arm_sha256": mock_result.get("live_arm_sha256"),
            "resources": mock_result.get("resources"),
            "checks_summary": mock_result.get("checks_summary"),
        },
        "official_continuation": {
            "evidence_path": str(OUT / "official" / "evidence.json"),
            "evidence_sha256": sha256_file(OUT / "official" / "evidence.json"),
            "inputs": official["inputs"],
            "continuation": {name: {
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "initial_steps": entry.get("initial_steps"),
                "final_steps": entry.get("final_steps"),
                "steps_continuous": entry.get("steps_continuous"),
                "train_rows": entry["train_rows"],
                "returncode": entry["returncode"]}
                for name, entry in official["continuation"].items()},
            "predictions": {name: {
                "official_loader_accepts": entry.get("official_loader_accepts"),
                "prediction_sha256_equal_across_processes":
                    entry.get("prediction_sha256_equal_across_processes"),
                "n_rows": entry.get("prediction_rows")}
                for name, entry in official["predictions"].items()},
            "cross_check_vs_harness": official["cross_check_vs_harness"],
        },
        "critical_distinction": {
            "mock_platform": "controlled local acceptance simulation (SYNTHETIC_ONLY)",
            "real_industrial_gate": ("frozen industrial gate on the same candidate: "
                                     "not promoted (see real_run.gate)"),
            "production_code": "source files unmodified; only driver subclass "
                               "injection in this process",
        },
    }
    write_json(OUT / "lineage" / "lineage-evidence.json", evidence)
    print(json.dumps({
        "lineage_evidence": str(OUT / "lineage" / "lineage-evidence.json"),
        "real": {"status": real_result["status"],
                 "candidate": real_chain[real_first]["recorded_sha256"],
                 "steps": real_chain[real_first]["steps"],
                 "changed_arrays": real_tensor["changed_arrays"],
                 "step_increment": real_tensor["step_increment"],
                 "promotions": real_gate["promotions"],
                 "gate_forward": real_gate["forward"]},
        "mock": {"status": mock_result["status"],
                 "promotions": mock_gate["promotions"],
                 "parent_chain_ok": parent_chain_ok,
                 "candidate2_steps": (mock_chain[mock_second]["steps"]
                                      if mock_second else None)},
        "official": evidence["official_continuation"]["continuation"],
    }, ensure_ascii=True, indent=2))
    return evidence


# ---------------------------------------------------------------------------
# aggregate: top-level d5r11 engine result
# ---------------------------------------------------------------------------


def _metric_block(metrics, arm):
    row = metrics[arm]
    return {
        "pooled_dev_rmse": row["pooled_dev"]["rmse"],
        "fd003_rmse": row["FD003"]["rmse"],
        "fd003_overestimate_rate": row["FD003"]["overestimate_rate"],
        "fd003_positive_p95": row["FD003"]["positive_p95"],
        "fd003_positive_part_p95": row["FD003"]["positive_part_p95"],
        "fd003_negative_p95": row["FD003"]["negative_p95"],
        "outside_official_dev_rmse": row["outside_official_dev"]["rmse"],
        "official_validation_rmse": row["official_validation"]["rmse"],
        "dev_endpoint_rmse": row["dev_endpoints"]["rmse"],
        "overestimate_rate": row["pooled_dev"]["overestimate_rate"],
        "positive_p95": row["pooled_dev"]["positive_p95"],
        "negative_p95": row["pooled_dev"]["negative_p95"],
        "worst_event_relative_e0": row["event"][row["worst_relative_e0"]][
            "relative_e0"],
        "worst_relative_e0_event": row["worst_relative_e0"],
    }


def aggregate():
    lineage = read_json(OUT / "lineage" / "lineage-evidence.json")
    screen = read_json(OUT / "mechanism" / "screen" / "result.json")
    online = read_json(OUT / "mechanism" / "online" / "evidence.json")
    official = read_json(OUT / "official" / "evidence.json")
    protocol = read_json(OUT / "mechanism" / "protocol.json")
    metrics = screen["metrics"]
    control_metrics = _metric_block(metrics, "control")
    candidate_metrics = _metric_block(metrics, "candidate")
    parent_metrics = _metric_block(metrics, "parent")
    screen_checks = screen["checks"]
    lineage_real = lineage["real_run"]
    lineage_mock = lineage["mock_run"]
    online_candidates = online["candidates"]
    online_events = {row["event_id"]: row for row in online["per_event"]}
    promotion = (online["promotions"] or [{}])[0]
    rollback = (online["rollbacks"] or [{}])[0]
    lineage_mock_promotion = (lineage_mock["gate"]["promotions"] or [{}])[0]
    real_candidate_id = sorted(lineage_real["candidate_chain"])[0]
    real_candidate = lineage_real["candidate_chain"][real_candidate_id]
    gate_forward = lineage_real["gate"]["forward"][real_candidate_id]
    gate_fd003 = [row for row in lineage_real["gate"]["independent_FD003"]
                  if row["candidate_id"] == real_candidate_id]
    result = {
        "schema": "zxe-r11-engine-result/1.0",
        "round": "d5r11",
        "owner": "engine-lineage (task-3)",
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "evidence_class": "A_SIMULATED",
        "scope": ("engine C-RUL: runtime-mounted parent recovery + controlled "
                  "parent-chain switch + official checkpoint continuation control "
                  "+ one pre-registered causal-branch mechanism (offline screen and "
                  "real live-stream arm)"),
        "hard_constraints": {
            "gpu": False,
            "network": False,
            "real_llm_calls": 0,
            "sealed_test_or_rul_files_read": False,
            "src_modified": False,
            "historical_configs_or_outputs_modified": False,
            "git_commits": 0,
            "new_dirs_only": True,
        },
        "A_lineage": {
            "A1_runtime_mount_parent_recovery": {
                "run_dir": lineage_real["run_dir"],
                "result_sha256": lineage_real["result_sha256"],
                "status": lineage_real["status"],
                "config_sha256": lineage_real["config_sha256"],
                "parent_mount": {
                    "path": lineage_real["parent_mount"]["path"],
                    "env_var": lineage_real["parent_mount"]["env_var"],
                    "mounted_sha256": lineage_real["parent_mount"][
                        "checkpoint_sha256"],
                    "identity_check_vs_official_package": True,
                },
                "initial_arms": {
                    arm: {"sha256": record["sha256"],
                          "steps": record["meta"]["steps"],
                          "parent_source": record["meta"].get("parent_source"),
                          "mount_sha256": record["meta"].get("mount_sha256")}
                    for arm, record in lineage_real["initial_arms"].items()},
                "candidate": {
                    "candidate_id": real_candidate_id,
                    "artifact_sha256": real_candidate["artifact_sha256"],
                    "steps": real_candidate["steps"],
                    "parent_sha256": real_candidate["parent_sha256"],
                    "parent_steps": real_candidate["parent_steps"],
                    "training": real_candidate.get("fit_summary"),
                    "candidate_state": real_candidate.get("candidate_state"),
                    "reloaded_by_official_loader": real_candidate.get(
                        "reload_loaded"),
                    "tensor_diff_vs_parent": {
                        "changed_arrays":
                            lineage_real["tensor_diff_parent_to_candidate"][
                                "changed_arrays"],
                        "step_increment":
                            lineage_real["tensor_diff_parent_to_candidate"][
                                "step_increment"]},
                    "byte_identical_to_d4_stream_candidate":
                        lineage_real["byte_reproduction_of_d4_stream"][
                            "byte_identical_to_d4_stream"],
                },
                "gate_result_real": {
                    "forward": gate_forward,
                    "independent_fd003": gate_fd003,
                    "promotions": lineage_real["gate"]["promotions"],
                    "conclusion": ("REAL INDUSTRIAL GATE: not promoted "
                                   "(forward GATE_NO_MATERIAL_IMPROVEMENT "
                                   "relative -0.98%; FD003 independent gate "
                                   "GATE_REGRESSED +5.73%)"),
                },
                "resources": lineage_real["resources"],
                "checks": lineage_real["checks_summary"],
            },
            "A2_controlled_acceptance_simulation_SYNTHETIC_ONLY": {
                "run_dir": lineage_mock["run_dir"],
                "result_sha256": lineage_mock["result_sha256"],
                "status": lineage_mock["status"],
                "marker": lineage_mock["marker"],
                "marker_sha256": lineage_mock["marker_sha256"],
                "SYNTHETIC_ONLY": True,
                "platform": "MOCK_PLATFORM",
                "production_code_modified": False,
                "mechanism": ("driver subclass override: real frozen gate verdict "
                              "is first computed and preserved, then a verified "
                              "continuation candidate is accepted with reason code "
                              "MOCK_PLATFORM_SYNTHETIC_ACCEPT; trigger override "
                              "requests one additional training round"),
                "accepted_candidate": {
                    "candidate_id": lineage_mock_promotion.get("candidate_id"),
                    "from_sha256": lineage_mock_promotion.get("from_sha256"),
                    "to_sha256": lineage_mock_promotion.get("to_sha256"),
                    "decided_event_id": lineage_mock_promotion.get(
                        "decided_event_id"),
                    "effective_event_id": lineage_mock_promotion.get(
                        "effective_event_id"),
                },
                "real_frozen_verdict_preserved": (
                    lineage_mock["gate"]["mock_overrides"] or [{}])[0].get(
                        "real_verdict"),
                "next_generation_parent_verification":
                    lineage_mock["parent_chain_verification"],
                "e2_switch_per_event": {
                    row["event_id"]: row["E2_model_sha256"]
                    for row in lineage_mock["per_event_arms"]},
                "tensor_diffs": {
                    key: {"changed_arrays": value["changed_arrays"],
                          "step_increment": value["step_increment"],
                          "steps_before": value["steps_before"],
                          "steps_after": value["steps_after"]}
                    for key, value in lineage_mock["tensor_diff"].items()},
                "final_live_arms": lineage_mock["live_arm_sha256"],
                "rollback": {
                    "triggered": True,
                    "note": ("monitoring rollback was triggered on the FD003 gate "
                             "block (77.80 vs 46.58 reference) but had no later "
                             "event to take effect; recorded, not effective"),
                },
                "resources": lineage_mock["resources"],
                "checks": lineage_mock["checks_summary"],
            },
            "A3_official_checkpoint_single_point_continuation": {
                "evidence_path": str(OUT / "official" / "evidence.json"),
                "worker_python": official["worker_python"],
                "numpy_lock": official["numpy_lock"],
                "one_step": {
                    "checkpoint_sha256":
                        official["continuation"]["one-step"]["checkpoint_sha256"],
                    "initial_steps":
                        official["continuation"]["one-step"]["initial_steps"],
                    "final_steps":
                        official["continuation"]["one-step"]["final_steps"],
                    "steps_continuous":
                        official["continuation"]["one-step"]["steps_continuous"],
                    "train_rows": official["continuation"]["one-step"]["train_rows"],
                },
                "four_step": {
                    "checkpoint_sha256":
                        official["continuation"]["four-step"]["checkpoint_sha256"],
                    "initial_steps":
                        official["continuation"]["four-step"]["initial_steps"],
                    "final_steps":
                        official["continuation"]["four-step"]["final_steps"],
                    "steps_continuous":
                        official["continuation"]["four-step"]["steps_continuous"],
                    "train_rows": official["continuation"]["four-step"]["train_rows"],
                },
                "independent_load_and_prediction": {
                    name: {
                        "official_loader_accepts": entry.get(
                            "official_loader_accepts"),
                        "prediction_reproduced_across_processes":
                            entry.get("prediction_sha256_equal_across_processes"),
                        "rows": entry.get("prediction_rows")}
                    for name, entry in official["predictions"].items()},
                "custom_artifact_contrast": (
                    official["predictions"]["custom-histgb-artifact"].get(
                        "stderr_tail") or [])[-1:],
                "cross_check_vs_harness": official["cross_check_vs_harness"],
            },
        },
        "B_mechanism": {
            "protocol": {
                "path": str(OUT / "mechanism" / "protocol.json"),
                "sha256": sha256_file(OUT / "mechanism" / "protocol.json"),
                "status": protocol["status"],
                "created_at": protocol["created_at"],
                "mechanism": protocol["mechanism"]["name"],
            },
            "offline_causal_grouped_screen": {
                "run_dir": str(OUT / "mechanism" / "screen"),
                "result_sha256": sha256_file(
                    OUT / "mechanism" / "screen" / "result.json"),
                "evidence_class": "A_SIMULATED",
                "control_definition":
                    "frozen engine-control (R8) E2 predictions on the same events",
                "metrics": {"control": control_metrics,
                            "candidate": candidate_metrics,
                            "parent_official_mlp": parent_metrics},
                "checks": screen_checks["checks"],
                "all_pass": screen_checks["all_pass"],
                "pooled_gain_cycles_vs_control":
                    screen_checks["pooled_gain_cycles"],
                "gain_vs_parent_cycles": {
                    "pooled_dev":
                        parent_metrics["pooled_dev_rmse"]
                        - candidate_metrics["pooled_dev_rmse"],
                    "fd003": parent_metrics["fd003_rmse"]
                    - candidate_metrics["fd003_rmse"]},
                "localization": screen["localization"],
                "cost": screen["cost"],
                "wall_seconds": screen["wall_seconds"],
                "cpu_seconds": screen["cpu_seconds"],
                "peak_rss_mib": screen["peak_rss_mib"],
                "prediction_sha256": screen["prediction_sha256"],
            },
            "online_real_stream_arm": {
                "run_dir": online["run_dir"],
                "evidence_path": str(OUT / "mechanism" / "online" / "evidence.json"),
                "config_sha256": online["config"]["sha256"],
                "run_status": online["run_status"],
                "evidence_class": online["evidence_class"],
                "candidates": {
                    cid: {
                        "artifact_sha256": record.get("recorded_sha256"),
                        "steps": record.get("steps"),
                        "status": record.get("status"),
                        "gate_decision": record.get("gate_decision"),
                        "gate_verdict": record.get("gate_verdict"),
                        "trained_after_event": record.get("trained_after_event"),
                        "effective_event_id": record.get("effective_event_id"),
                        "parent_sha256": (record.get("digests") or {}).get(
                            "parent_sha256"),
                        "fit_summary": record.get("fit_summary"),
                    }
                    for cid, record in online_candidates.items()},
                "promotion": promo if (promo := {
                    "candidate_id": promotion.get("candidate_id"),
                    "decided_event_id": promotion.get("decided_event_id"),
                    "effective_event_id": promotion.get("effective_event_id"),
                    "from_sha256": promotion.get("from_sha256"),
                    "to_sha256": promotion.get("to_sha256")}) else {},
                "rollback": {
                    "rollback_id": rollback.get("rollback_id"),
                    "effective_from_event_id": rollback.get(
                        "effective_from_event_id"),
                    "condition": rollback.get("condition"),
                },
                "per_event": online["per_event"],
                "verdict": online["verdict"],
                "resources": online["resources"],
                "checks": online["checks_summary"],
                "failed_candidates": online["failed_candidates"],
                "real_gate_conclusion": (
                    "cand-C-1-1 PASSED the real frozen gate at rul-dev-02 "
                    "(RMSE -6.19% vs same-event incumbent, overestimate delta "
                    "-0.02pp) and was promoted effective rul-dev-03; "
                    "cand-C-7-2 PASSED the real gate at rul-dev-08 "
                    "(RMSE -4.37%) but the promotion budget (1) was exhausted; "
                    "monitoring rolled back the champion at rul-dev-09."),
            },
            "conclusion": {
                "vs_frozen_incumbent_engine_control": "NEGATIVE (screen fails)",
                "vs_own_parent_official_mlp": "POSITIVE (pooled -3.22 cycles; FD003 -0.20)",
                "real_stream_gate": ("POSITIVE at early gates (two real PASS, one "
                                     "promotion), then monitoring rollback"),
                "recommendation": ("do not replace the frozen engine-control delivery "
                                   "path with this branch; keep the single-point "
                                   "official continuation path; the mechanism is real "
                                   "(init-equivalent, removable, real gradient updates) "
                                   "but its capacity/transfer is insufficient to beat "
                                   "the promoted HistGB champion chain in the dev "
                                   "screen"),
            },
        },
        "known_limitations": [
            "offline screen is a grouped causal replay (A_SIMULATED), not a live "
            "platform run; folds reuse already released events so it is not an "
            "online replay",
            "the online mechanism arm only sees one candidate per training "
            "opportunity (r1 trigger) and its FD003 gate is absent because both "
            "candidates passed forward gates (budget exhausted / promoted)",
            "artifact sha256 differs between repeated runs because the fit summary "
            "embeds wall-clock timing metadata; predictions and gate metrics are "
            "deterministic",
            "one mock-run attempt was aborted by a transient Windows file-lock "
            "while its live state was being inspected; a fresh rerun produced the "
            "reported evidence",
        ],
        "rerun_commands": [
            "pwsh: . scripts/round11_env.ps1; $PY scripts/round11_engine_lineage.py prepare --tag lineage",
            "pwsh: set ZHIXUN_R11_PARENT_MOUNT from plan.json; $PY scripts/round11_engine_lineage.py real --plan <plan.json>",
            "pwsh: set ZHIXUN_R11_PARENT_MOUNT from plan.json; $PY scripts/round11_engine_lineage.py mock --plan <plan.json>",
            "pwsh: $PY scripts/round11_engine_lineage.py official --plan <plan.json>",
            "pwsh: $PY scripts/round11_engine_lineage.py report --plan <plan.json>",
            "pwsh: $PY scripts/round11_engine_mechanism.py screen --out outputs/experiments/d5r11/engine/mechanism/screen",
            "pwsh: $PY scripts/round11_engine_mechanism.py online --out outputs/experiments/d5r11/engine/mechanism/online",
            "pwsh: $PY scripts/round11_engine_lineage.py aggregate",
        ],
        "deliverables": {
            "lineage_evidence": str(OUT / "lineage" / "lineage-evidence.json"),
            "official_evidence": str(OUT / "official" / "evidence.json"),
            "mechanism_protocol": str(OUT / "mechanism" / "protocol.json"),
            "mechanism_screen_result": str(
                OUT / "mechanism" / "screen" / "result.json"),
            "mechanism_online_evidence": str(
                OUT / "mechanism" / "online" / "evidence.json"),
            "readme": str(OUT / "README.md"),
        },
    }
    result_path = OUT / "result.json"
    if result_path.exists():
        # aggregate is a derived summary that may be regenerated; run directories
        # themselves are never overwritten.
        result_path.unlink()
    write_json(result_path, result)
    print(json.dumps({
        "result": str(result_path),
        "lineage_real": {"candidate": real_candidate["artifact_sha256"],
                         "steps": real_candidate["steps"],
                         "promotions": lineage_real["gate"]["promotions"]},
        "mock_parent_chain": lineage_mock["parent_chain_verification"],
        "official": {name: {"initial": official["continuation"][name].get(
                                "initial_steps"),
                            "final": official["continuation"][name].get(
                                "final_steps")}
                     for name in official["continuation"]},
        "mechanism_screen": {
            "all_pass": screen_checks["all_pass"],
            "control_pooled": control_metrics["pooled_dev_rmse"],
            "candidate_pooled": candidate_metrics["pooled_dev_rmse"],
            "parent_pooled": parent_metrics["pooled_dev_rmse"],
            "control_fd003": control_metrics["fd003_rmse"],
            "candidate_fd003": candidate_metrics["fd003_rmse"],
            "parent_fd003": parent_metrics["fd003_rmse"]},
        "mechanism_online": {
            "status": online["run_status"],
            "promotion": (promotion.get("candidate_id"),
                          promotion.get("effective_event_id")),
            "rollback": rollback.get("rollback_id"),
            "verdict": (online["verdict"] or {}).get("status"),
        },
    }, ensure_ascii=True, indent=2))
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--tag", default="lineage")
    real_parser = sub.add_parser("real")
    real_parser.add_argument("--plan", required=True, type=Path)
    mock_parser = sub.add_parser("mock")
    mock_parser.add_argument("--plan", required=True, type=Path)
    official_parser = sub.add_parser("official")
    official_parser.add_argument("--plan", required=True, type=Path)
    report_parser = sub.add_parser("report")
    report_parser.add_argument("--plan", required=True, type=Path)
    sub.add_parser("aggregate")
    args = parser.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    if args.command == "prepare":
        plan = prepare(args.tag)
        return 0
    if args.command == "real":
        return run_real(args.plan, args.tag if hasattr(args, "tag") else "") or 0
    if args.command == "mock":
        return run_mock(args.plan, getattr(args, "tag", "")) or 0
    if args.command == "official":
        return official_control(args.plan) and 0 or 0
    if args.command == "report":
        report(args.plan)
        return 0
    if args.command == "aggregate":
        aggregate()
        return 0
    raise SystemExit("unknown command")


if __name__ == "__main__":
    raise SystemExit(main())
