"""Workspace v2 bridge for the existing NumPy CPU continuation path.

Each round tries to leave a machine-checkable identity chain:

    host parent artifact -> local 1-epoch continuation (Adam preserved)
    -> submitted candidate -> host public scoring -> deterministic guards
    -> trainer action KEEP/PROMOTE/ROLLBACK -> finish + ACK
    -> expected_next_parent for the next round's parent verification

The local, verifiable part lives in ``lineage`` (pure functions); the host ACK
is only observed and recorded. A round never pretends that an ACK happened.
"""
from functools import lru_cache
import atexit
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext

from baselines import history as gas_history, r31_experiment, r31_hybrid, r31_rul, r31_sequence
from baselines.model import (Model, REGRESSION_CALIBRATION_FORMAT,
                             REGRESSION_CALIBRATION_KIND)
from baselines.data import flatten, read_dataset
from baselines.predict import predict as baseline_prediction
from baselines.train import (classification_detail, continuation_options, metrics,
                             source_batch_numbers, train_run)
from contest_harness.errors import HarnessError
import aux_models
import lineage
import r3_history_guard as history_guard
import r17_budget
from round_decision import (
    candidate_guard, metric_diagnostic, parse_action, public_gate, receipt_diagnostic, summary_metrics,
)
from training_strategy import public_evidence, recommend_training, strategy_thinking
import r25_strategy
import r27_aux
import on_demand

TASKS = ("classification", "regression")
TASK_BY_DATASET = {"A": "classification", "B": "regression", "C": "regression"}
LEARNING_RATES = {"A": 0.0003, "B": 0.0003, "C": 0.0002}
PRIMARY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
#: Gate reasons for which a previously promoted artifact may still be rolled
#: back.  R17 adds the layered-gate reasons so a rejected/insufficient candidate
#: does not accidentally disable the rollback safety path.
ROLLBACK_ELIGIBLE_REASONS = (
    None, "public_guard_rejected", "gas_key_class_risk",
    # R17 layered-gate renderings (``_layered_rejection_reason``): a candidate
    # rejected on measured performance or on evidence adequacy still leaves the
    # previously promoted artifact eligible for the rollback safety path.
    "gas_performance_risk", "gas_evidence_insufficient",
    "regression_performance_risk", "regression_evidence_insufficient",
)
PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
#: Legacy R11-R16 decision cap, kept only so earlier evidence stays re-readable.
#: R17 does NOT cap the request with it any more: the effective request comes
#: from ``r17_budget.decision_limit`` (host authorisation is the hard limit).
DECISION_TOKEN_LIMIT = 256
GAS_RECIPE_ENV = "CONTEST_GAS_RECIPE"
GAS_RECIPES = ("legacy", "r6_boundary_hard", "r6_boundary_hard_nocalib")
GAS_RECIPE_DATASET = "A"
#: R17 opt-in training-strength presets.  They are frozen in the per-profile
#: ``baselines/configs/*.json:step_presets`` block (numbers only, no mechanisms)
#: and selected by ``CONTEST_TRAINING_STEPS``; unset keeps the legacy
#: ``1 epoch / 3e-4 (A,B) or 2e-4 (C)`` behaviour byte for byte.
STEPS_ENV = "CONTEST_TRAINING_STEPS"
STEPS_OFF = "off"
HISTORY_ENV = "CONTEST_GAS_HISTORY"
HISTORY_MODES = ("off", "state")
HISTORY_DATASET = "A"
HISTORY_FILES = tuple(gas_history.relative_paths())
CANDIDATE_FILE_LIMIT = 64
CANDIDATE_BYTE_LIMIT = 64 * 1024 * 1024
CONFIG_DIR = Path(__file__).resolve().parent / "baselines" / "configs"
SELECTED_KEYS = ("selected_artifact_id", "selected_checkpoint_sha256", "selected_steps",
                 "selected_optimizer_sha256", "source")

# --- R18 P4 nested deployment ------------------------------------------------
#: B zero-risk deployable calibration (R18 forward R_temper995: mean event RMSE
#: 322.446 vs static 322.8259, 1 promotion, no validation/hidden label used).
B_TEMPER_ENV = "CONTEST_B_TEMPER"
B_TEMPER_DEFAULT = 0.995
B_TEMPER_PROVENANCE = {
    "source": "R18 bearing C2 tempered hedge (repro/bearing/candidates.json)",
    "rows": 7032,
    "fit_ids_sha256": "sha256:71b2663fffd3d7ef6dca8a7b3feb31c3feb96c57f385335d03041a5fa431054a",
    "causal_note": "declared frozen prior 0.995; no validation/test/hidden label used; "
                   "EIN-LOO -0.57%, 40Hz worst root +0.92%",
}
B_TEMPER_FORWARD_EVIDENCE = {
    "forward_mean_event_rmse": 322.4460185858468,
    "static_mean_event_rmse": 322.82590126546694,
    "delta_mean_event_rmse": -0.37988267962015243,
    "trainings": 2, "promotions": 1,
    "evidence": "R18 forward matrix (R_temper995 arm) in the r18-multimodel-autotrain archive",
}
AUX_DECLARATION_NAME = "aux_declaration.json"
_AUX_LOGGED = set()



def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def short_text(value, limit=200):
    if value is None:
        return None
    text = value if isinstance(value, str) else str(value)
    return text[:limit]


def decision_code(text):
    return parse_action(text)[0] or "INVALID"


def b_temper_value():
    """Return ``(scale_or_None, source)`` for the B checkpoint calibration."""
    raw = os.environ.get(B_TEMPER_ENV)
    if raw is None or not str(raw).strip():
        return float(B_TEMPER_DEFAULT), "default"
    text = str(raw).strip().lower()
    if text in ("off", "none", "0", "0.0", "disable", "disabled"):
        return None, "env:off"
    try:
        value = float(text)
    except ValueError:
        log_event("b_temper_invalid", _NO_RND, raw=str(raw)[:32])
        return None, "env:invalid"
    if not math.isfinite(value) or not 0.0 < value <= 2.0:
        log_event("b_temper_out_of_range", _NO_RND, raw=str(raw)[:32])
        return None, "env:out_of_range"
    return value, "env"


class _NoRound:
    dataset_key = None
    round_index = None


_NO_RND = _NoRound()


def _rewrite_training_json(directory, report):
    path = Path(directory) / "training.json"
    path.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8")


def attach_b_prediction_calibration(checkpoint, validation_path, report):
    """Attach (or refresh) the frozen B affine prediction calibration.

    The main checkpoint stays the parent continuation: no training step, no
    weight change, Adam/standardisation untouched. Only the checkpoint-native
    ``metadata.predict_calibration`` block is added (``baselines.Model.predict``
    applies it on every load) and the report's ``validation_after`` is
    recomputed from the calibrated model so local metrics and the host entry
    share one definition. Returns ``(report, evidence)``; never raises for the
    normal absence of a parent calibration.
    """
    checkpoint = Path(checkpoint)
    scale, source = b_temper_value()
    model = Model.load(checkpoint)
    if model.meta.get("task") != "regression":
        raise ValueError("B prediction calibration requires a regression checkpoint")
    current = model.meta.get("predict_calibration")
    if scale is None:
        if current is None:
            return report, {"applied": False, "reason": "disabled_by_env", "source": source}
        model.meta.pop("predict_calibration", None)
        model.validate()
        temporary = checkpoint.parent / "checkpoint.nocalib.npz"
        model.save(temporary)
        temporary.replace(checkpoint)
        data = read_dataset(validation_path, "regression", [], model.meta["paths"])
        uncalibrated = metrics(model, data)
        report = dict(report)
        if report.get("validation_after") != uncalibrated:
            report.setdefault("validation_after_calibrated", report.get("validation_after"))
        report["validation_after"] = uncalibrated
        report["checkpoint_sha256"] = "sha256:" + digest(checkpoint)
        evidence = {"applied": False, "reason": "disabled_by_env",
                    "removed_parent_calibration": True, "source": source,
                    "validation_after_uncalibrated": uncalibrated}
        report["post_training_calibration"] = evidence
        _rewrite_training_json(checkpoint.parent, report)
        return report, evidence
    calibration = {
        "format": REGRESSION_CALIBRATION_FORMAT,
        "kind": REGRESSION_CALIBRATION_KIND,
        "scale": float(scale),
        "offset": 0.0,
        "fit": dict(B_TEMPER_PROVENANCE),
        "causal_note": B_TEMPER_PROVENANCE["causal_note"],
    }
    already = current == calibration
    if not already:
        model.meta["predict_calibration"] = copy.deepcopy(calibration)
        model.validate()
        temporary = checkpoint.parent / "checkpoint.calibrated.npz"
        model.save(temporary)
        temporary.replace(checkpoint)
    data = read_dataset(validation_path, "regression", [], model.meta["paths"])
    calibrated = metrics(model, data)
    report = dict(report)
    if report.get("validation_after") != calibrated:
        report.setdefault("validation_after_uncalibrated", report.get("validation_after"))
    report["validation_after"] = calibrated
    report["checkpoint_sha256"] = "sha256:" + digest(checkpoint)
    evidence = {"applied": True, "already_present": already, "scale": float(scale),
                "offset": 0.0, "format": REGRESSION_CALIBRATION_FORMAT,
                "kind": REGRESSION_CALIBRATION_KIND,
                "validation_after_calibrated": calibrated,
                "provenance": dict(B_TEMPER_PROVENANCE), "source": source,
                "forward_evidence": dict(B_TEMPER_FORWARD_EVIDENCE)}
    report["post_training_calibration"] = evidence
    _rewrite_training_json(checkpoint.parent, report)
    return report, evidence


def aux_change_note(declaration):
    """Bounded change_summary suffix describing the nested-aux state."""
    if not isinstance(declaration, dict):
        return "嵌套 aux 状态未知"
    mode = declaration.get("mode")
    artifacts = declaration.get("artifacts")
    enabled = []
    if isinstance(artifacts, dict):
        enabled = sorted(key for key, value in artifacts.items()
                         if isinstance(value, dict) and value.get("enabled"))
    return ("嵌套 aux 模式 %s，启用数据集 %s；主模型仍为平台父检查点续训"
            % (mode, enabled if enabled else "无"))


def write_aux_declaration(state, dataset, report):
    """Persist the bounded aux declaration into the round state and return it."""
    declaration = aux_models.declaration(
        current_round_train_sha256=report.get("train_sha256"), dataset=dataset)
    try:
        write_json(Path(state) / AUX_DECLARATION_NAME, declaration)
    except OSError as exc:
        log_event("aux_declaration_write_failed", _NO_RND, error=str(exc)[:160])
    return declaration


def parent_checkpoint(rnd):
    paths = rnd.parent.descriptor["checkpoint_paths"]
    available = [name for name in paths if Path(name).name == "checkpoint.npz"]
    if len(available) != 1:
        raise ValueError("expected one declared checkpoint.npz")
    path = rnd.parent.path(available[0])
    if digest(path) != rnd.parent.checkpoint_sha256.removeprefix("sha256:"):
        raise ValueError("declared parent differs from this round's required digest")
    return path


def log_event(event, rnd, **fields):
    print(json.dumps({"event": event, "dataset": rnd.dataset_key, "round": rnd.round_index,
                      **fields}, ensure_ascii=True, allow_nan=False), file=sys.stderr, flush=True)


def observations_enabled():
    # The on-demand switch verifies the parent in every applicable round, so it
    # enables the same bounded drift observation explicitly instead of silently
    # degrading to "insufficient evidence".
    return (os.environ.get("CONTEST_OBSERVE_ROUNDS") == "1"
            or on_demand.switch()["on_demand"])


@contextmanager
def observe_stage(rnd, name):
    if not observations_enabled():
        yield
        return
    started, cpu = time.monotonic(), time.process_time()
    succeeded = False
    try:
        yield
        succeeded = True
    finally:
        log_event("round_stage_duration", rnd, stage=name, succeeded=succeeded,
                  wall_seconds=round(time.monotonic() - started, 6),
                  process_cpu_seconds=round(time.process_time() - cpu, 6))


def observed_call(rnd, name, fn, *args, **kwargs):
    with observe_stage(rnd, name):
        return fn(*args, **kwargs)


def worker_resources():
    """Read container quotas when visible, without substituting host capacity."""
    root = Path("/sys/fs/cgroup")

    def read(relative):
        try:
            return (root / relative).read_text(encoding="ascii").strip()
        except (OSError, UnicodeError):
            return None

    def numeric(value):
        return int(value) if value and value.isascii() and value.isdigit() else None

    cpu = (read("cpu.max") or "").split()
    if len(cpu) == 2:
        quota, period = map(numeric, cpu)
        memory = numeric(read("memory.max"))
        peak = numeric(read("memory.peak"))
        source = "cgroup_v2"
    else:
        quota = numeric(read("cpu/cpu.cfs_quota_us"))
        period = numeric(read("cpu/cpu.cfs_period_us"))
        memory = numeric(read("memory/memory.limit_in_bytes"))
        peak = numeric(read("memory/memory.max_usage_in_bytes"))
        # cgroup v1 represents unlimited memory with a very large sentinel.
        if memory is not None and memory >= 1 << 60:
            memory = None
        source = "cgroup_v1" if any(value is not None for value in (quota, memory, peak)) else None
    return {"source": source, "cpu_quota_cores": quota / period if quota is not None and period else None,
            "memory_limit_bytes": memory, "memory_peak_bytes": peak}


def observe_drift(rnd, parent_path, parent_model, prior_records, inheritance, *, read_validation=None):
    """Record public drift independently of training and promotion choices."""
    if not observations_enabled():
        return {}
    previous = None
    if (prior_records and prior_records[-1]["round"] == rnd.round_index - 1
            and inheritance.get("status") == lineage.MATCH):
        previous = prior_records[-1].get("observed_drift_snapshot")
    with observe_stage(rnd, "drift_observation"):
        try:
            validation = read_validation() if read_validation is not None else None
            evidence, signals, snapshot, _ = public_evidence(
                rnd, parent_path, previous, parent_model=parent_model, validation=validation)
        except (ArithmeticError, ValueError, OSError, KeyError, TypeError) as exc:
            observation = {"status": "UNAVAILABLE", "error_type": type(exc).__name__}
            result = {}
        else:
            result = {"observed_drift_snapshot": snapshot}
            # The analysis menu always offers an insufficient-evidence fallback.
            # Report it as an observation only when no comparison is possible.
            signals = [signal for signal in signals if signal != "INSUFFICIENT_EVIDENCE"]
            observation = {"status": "OBSERVED", "signals": signals or ["INSUFFICIENT_EVIDENCE"],
                           "validation_rows": snapshot["validation_rows"],
                           "previous_round": (evidence.get("comparison") or {}).get("previous_round"),
                           "feature_shift": (evidence.get("features") or {}).get("signal"),
                           "label_shift": (evidence.get("labels") or {}).get("signal"),
                           "relative_performance_deterioration":
                               (evidence.get("performance") or {}).get("relative_deterioration")}
        log_event("drift_observation", rnd, **observation)
        return {**result, "observed_drift": observation}


def verify_parent_aux(rnd, checkpoint, path):
    declared_checkpoint = next(name for name in rnd.parent.descriptor["checkpoint_paths"]
                               if Path(name).name == checkpoint.name)
    declared = Path(declared_checkpoint).parent / path.name
    verified = rnd.parent.path(declared.as_posix())
    if verified.resolve() != path.resolve() or path.parent != checkpoint.parent:
        raise ValueError("verified parent auxiliary file differs from its checkpoint sibling")
    if observations_enabled():
        log_event("parent_aux_verified", rnd, file=declared.as_posix())


def parent_file_fingerprint(rnd):
    """Identity of every declared parent file, from the host receipt when present.

    The receipt is the authoritative list (it also covers the auxiliary files a
    candidate declared).  A host view without a receipt still identifies the
    parent by its declared checkpoint digest, which is the one file the round is
    allowed to load.
    """
    receipt = getattr(rnd.parent, "receipt", None)
    files = receipt.get("files") if isinstance(receipt, dict) else None
    if isinstance(files, list):
        result = {item["path"]: item["sha256"] for item in files
                  if isinstance(item, dict) and isinstance(item.get("path"), str)
                  and isinstance(item.get("sha256"), str)}
        if result:
            return result
    return {"checkpoint.npz": rnd.parent.checkpoint_sha256}


def training_reason(decision):
    if decision.get("origin") == "local_training_failure":
        return f"训练中止，训练决定 {decision['action']}，{decision['reason']}"
    return f"漂移归类 {decision['drift_type']}，训练决定 {decision['action']}，{decision['reason']}"


def gas_recipe_switch():
    """Read the opt-in gas training recipe switch once, strictly.

    ``legacy`` keeps the round-1 accepted behaviour byte for byte; the two R6
    variants are only applied to dataset A rounds and are frozen in
    ``baselines/configs/A.json:training_recipes``.
    """
    raw = os.environ.get(GAS_RECIPE_ENV)
    value = "legacy" if raw is None else raw
    if value not in GAS_RECIPES:
        raise ValueError("unknown gas training recipe")
    return {"gas_recipe": value,
            "gas_recipe_source": "default" if raw is None else "env"}


def training_recipe_for(dataset, policy):
    """Resolve the effective recipe for this round without changing B/C."""
    selected = policy["gas_recipe"]
    if selected == "legacy":
        return {"selected": "legacy", "applied": False, "recipe_id": None,
                "reason": "legacy_default"}
    if dataset != GAS_RECIPE_DATASET:
        return {"selected": selected, "applied": False, "recipe_id": None,
                "reason": "recipe_registered_for_dataset_A_only"}
    return {"selected": selected, "applied": True, "recipe_id": selected, "reason": None}


def steps_switch():
    """Read the R17 training-strength preset switch once, strictly."""
    raw = os.environ.get(STEPS_ENV)
    value = STEPS_OFF if raw is None else raw
    return {"training_steps": value,
            "training_steps_source": "default" if raw is None else "env"}


def step_preset_for(dataset, policy):
    """Resolve one frozen ``step_presets`` entry from the profile config.

    A step preset is a *numbers-only* continuation strength (``epochs`` /
    ``learning_rate``); it deliberately carries no sampling, weighting or
    calibration mechanism, so it can never silently change the algorithm.
    """
    selected = policy["training_steps"]
    if selected == STEPS_OFF:
        return {"selected": STEPS_OFF, "applied": False, "fit": None,
                "reason": "legacy_default"}
    presets = profile_config(dataset).get("step_presets") or {}
    preset = presets.get(selected)
    if not isinstance(preset, dict):
        # One frozen env value is applied to every dataset; a profile that has not
        # registered the preset keeps the legacy continuation instead of failing
        # the whole round.  The reason is recorded so the choice is auditable.
        return {"selected": selected, "applied": False, "fit": None,
                "reason": "preset_not_registered_for_dataset"}
    epochs = preset.get("epochs")
    learning_rate = preset.get("learning_rate")
    if type(epochs) is not int or not 1 <= epochs <= 50:
        raise ValueError("step preset epochs must be an integer in 1..50")
    if type(learning_rate) not in (int, float) or not 0 < float(learning_rate) <= 1:
        raise ValueError("step preset learning rate is invalid")
    return {"selected": selected, "applied": True, "epochs": epochs,
            "learning_rate": float(learning_rate), "reason": None,
            "preset_sha256": "sha256:" + hashlib.sha256(
                json.dumps(preset, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()}


def history_switch():
    """Read the opt-in cross-round history replay switch once, strictly.

    ``off`` (default) keeps the accepted round-1/round-2 behaviour byte for byte:
    no state file is read, no extra candidate file is carried and the training
    call is exactly the legacy one.  ``state`` replays the previous rounds'
    platform-delivered ``/data/train`` rows through the frozen pool contract.
    """
    raw = os.environ.get(HISTORY_ENV)
    value = "off" if raw is None else raw
    if value not in HISTORY_MODES:
        raise ValueError("unknown gas history mode")
    return {"gas_history": value,
            "gas_history_source": "default" if raw is None else "env"}


def history_policy_for(dataset, policy):
    """Resolve the effective history mode for this round without changing B/C."""
    selected = policy["gas_history"]
    if selected == "off":
        return {"selected": "off", "applied": False, "reason": "history_default_off"}
    if dataset != HISTORY_DATASET:
        return {"selected": selected, "applied": False,
                "reason": "history_registered_for_dataset_A_only"}
    return {"selected": selected, "applied": True, "reason": None}


def profile_config(dataset):
    """Load one frozen baseline profile config (read only, deterministic)."""
    path = CONFIG_DIR / ("%s.json" % dataset)
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("baseline profile config is unavailable: %s" % dataset)
    return config


def _parent_declared_paths(rnd):
    descriptor = getattr(rnd.parent, "descriptor", None)
    if not isinstance(descriptor, dict):
        return []
    declared = []
    for key in ("checkpoint_paths", "code_paths"):
        value = descriptor.get(key) or []
        if isinstance(value, (list, tuple)):
            declared.extend(str(item) for item in value)
    return declared


def recover_history_pool(rnd, state_directory, config, root):
    """Recover the previous pool from state, else from the declared parent artifact.

    The state mount is the official cross-round persistence channel; the parent
    artifact fallback is only taken when the previous candidate declared the two
    pool files in ``code_paths`` and the SDK ``ParentView`` digest check passes.
    Nothing is invented: any failure ends in an empty pool with an explicit
    ``fallback_reason`` (``history_source`` is never faked as ``state``).
    """
    attempts = []
    try:
        pool, manifest = gas_history.load_pool(state_directory)
        pool.source = "state"
        return pool, {"source": "state", "manifest": manifest,
                      "fallback_reason": None,
                      "attempts": attempts + [{"source": "state", "status": "loaded"}],
                      "state_status": "loaded", "parent_status": None}
    except (ValueError, OSError) as exc:
        attempts.append({"source": "state", "status": "unavailable",
                         "reason": short_text(exc, 160)})
    declared = _parent_declared_paths(rnd)
    if not all(name in declared for name in HISTORY_FILES):
        attempts.append({"source": "parent_artifact", "status": "unavailable",
                         "reason": "parent_history_not_declared"})
        return gas_history.empty_pool(source="empty", config=config), {
            "source": "empty", "manifest": None,
            "fallback_reason": "parent_history_not_declared",
            "attempts": attempts, "state_status": "unavailable",
            "parent_status": "not_declared"}
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="history-parent-", dir=str(root)))
    try:
        for name in HISTORY_FILES:
            origin = rnd.parent.path(name)
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(origin, target)
        pool, manifest = gas_history.load_pool(staging)
        pool.source = "parent_fallback"
        attempts.append({"source": "parent_artifact", "status": "loaded"})
        return pool, {"source": "parent_fallback", "manifest": manifest,
                      "fallback_reason": None, "attempts": attempts,
                      "state_status": "unavailable", "parent_status": "loaded"}
    except (HarnessError, ValueError, OSError) as exc:
        code = getattr(exc, "code", None)
        reason = ("parent_history_" + str(code).lower()) if code else "parent_history_invalid"
        attempts.append({"source": "parent_artifact", "status": "unavailable",
                         "reason": short_text("%s: %s" % (reason, exc), 160)})
        return gas_history.empty_pool(source="empty", config=config), {
            "source": "empty", "manifest": None, "fallback_reason": reason,
            "attempts": attempts, "state_status": "unavailable",
            "parent_status": "invalid"}


def host_limits(rnd):
    """Bounded numeric view of the host-announced ``resource_limits`` (if any).

    The real host byte-cap field names are still unverified, so this records what
    the host sent instead of inventing a contract; the SDK's own 64 MiB / 64 file
    limits are always enforced.
    """
    raw = getattr(rnd, "limits", None)
    if not isinstance(raw, dict):
        return {}
    result = {}
    for key in sorted(raw, key=str)[:16]:
        value = raw[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            continue
        result[str(key)] = value
    return result


def candidate_byte_cap(rnd):
    """Effective candidate byte cap: our SDK limit, tightened by a recognised host cap."""
    limits = host_limits(rnd)
    if os.environ.get("CONTEST_TRIAL2") == "1":
        ceilings = [(limits[k], k) for k in ("artifact_bytes", "candidate_upload_bytes_per_round")
                    if type(limits.get(k)) is int]
        return min([(CANDIDATE_BYTE_LIMIT, "team_artifact_cap"), *ceilings])
    for key in ("max_candidate_bytes", "candidate_bytes", "candidate_bytes_limit",
                "candidate_limit_bytes"):
        value = limits.get(key)
        if type(value) is int and value > 0:
            return min(CANDIDATE_BYTE_LIMIT, value), key
    return CANDIDATE_BYTE_LIMIT, None


def candidate_inventory(directory, *, byte_limit=CANDIDATE_BYTE_LIMIT):
    """File count/bytes of a candidate directory under the SDK limits."""
    directory = Path(directory)
    names, total = [], 0
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("candidate contains a symlink")
        if not path.is_file():
            continue
        names.append(path.relative_to(directory).as_posix())
        total += path.stat().st_size
        if len(names) > CANDIDATE_FILE_LIMIT:
            raise ValueError("candidate exceeds the 64-file SDK limit")
        if total >= byte_limit:
            raise ValueError("candidate exceeds the candidate byte limit")
    if not names:
        raise ValueError("candidate directory is empty")
    return {"file_count": len(names), "bytes": int(total), "paths": names,
            "byte_limit": int(byte_limit)}


def _pool_summary(pool, manifest, config, recovery, record):
    """Small, bounded pool summary used by candidate/finish records (<4KB)."""
    return {
        "format": gas_history.FORMAT,
        "mode": "state",
        "row_order": manifest.get("row_order") if manifest else gas_history.ROW_ORDER,
        "source": recovery["source"],
        "fallback_reason": recovery.get("fallback_reason"),
        "n_samples": int(manifest["row_count"]) if manifest else 0,
        "class_counts": dict(manifest["class_counts"]) if manifest else {},
        "source_rounds": dict(manifest["source_rounds"]) if manifest else {},
        "pool_fingerprint": manifest.get("pool_fingerprint") if manifest else None,
        "manifest_sha256": (gas_history.manifest_digest(manifest) if manifest else None),
        "npz_sha256": manifest.get("npz_sha256") if manifest else None,
        "state_bytes": int(manifest["npz_bytes"]) if manifest else 0,
        "caps": dict(manifest["caps"]) if manifest else {
            "max_samples": config["max_samples"],
            "per_class_cap": config["per_class_cap"],
            "max_state_bytes": config["max_state_bytes"]},
        "caps_note": config.get("caps_note"),
        "config_sha256": gas_history.config_sha256(config),
        "eligibility_rule": config["eligibility"],
        "merge": {
            "n_before": int(record.get("n_before", 0)),
            "n_current": int(record.get("n_current", 0)),
            "n_current_added": int(record.get("n_current_added", 0)),
            "n_history_eligible": int(record.get("n_history_eligible", 0)),
            "n_after": int(record.get("n_after", 0)),
            "n_pruned": int(record.get("n_pruned", 0)),
            "dedupe": dict(record.get("dedupe") or {}),
            "pruned": dict(record.get("pruned") or {}),
            "row_order": record.get("row_order", gas_history.ROW_ORDER),
        },
        "recovery": {"state_status": recovery.get("state_status"),
                     "parent_status": recovery.get("parent_status")},
    }


def round_policy():
    """Read the policy switches once, strictly, and echo their effective values."""
    raw_policy = os.environ.get("CONTEST_TRAINING_POLICY")
    policy_value = "legacy" if raw_policy is None else raw_policy
    if policy_value not in ("legacy", "qwen"):
        raise ValueError("unknown training policy")
    thinking, thinking_raw, thinking_source = strategy_thinking()
    recipe = gas_recipe_switch()
    history = history_switch()
    steps = steps_switch()
    return {"training_policy": policy_value,
            "training_policy_source": "default" if raw_policy is None else "env",
            "strategy_thinking_requested": thinking,
            "strategy_thinking_env_raw": thinking_raw,
            "strategy_thinking_source": thinking_source,
            "decision_thinking_requested": False,
            "decision_token_limit": DECISION_TOKEN_LIMIT,
            "token_budget_policy": r17_budget.POLICY_VERSION,
            **r25_strategy.mode(),
            **on_demand.switch(),
            **recipe, **history, **steps}


def _layered_rejection_reason(dataset, layered):
    """Map one layered-gate decision onto a stable, auditable rejection reason.

    ``INSUFFICIENT_EVIDENCE`` is deliberately *not* reported as a performance
    failure: the gate could not measure the candidate reliably, so the round
    keeps the parent and the reason says exactly that.
    """
    decision = str((layered or {}).get("decision") or "")
    prefix = "gas" if dataset == "A" else "regression"
    if decision == "INSUFFICIENT_EVIDENCE":
        return prefix + "_evidence_insufficient"
    if decision == "LEGALITY_FAIL":
        return "gate_legality_failed"
    return prefix + "_performance_risk"


def identity_block(model, artifact_id, checkpoint_sha256):
    """Machine-checkable identity of one loaded checkpoint (no tensors copied)."""
    return {"artifact_id": artifact_id,
            "checkpoint_sha256": lineage.bare_sha256(checkpoint_sha256),
            "steps": model.meta["steps"],
            "optimizer_sha256": lineage.optimizer_sha256(model),
            "identity": lineage.model_identity(model)}


def compact_lineage(block):
    """Bounded lineage view for finish configurations (< 64 KiB contract)."""
    return {"format": block["format"],
            "parent": lineage.compact_identity(block.get("parent")),
            "candidate": lineage.compact_identity(block["candidate"]) if block.get("candidate") else None,
            "selected": {key: (block.get("selected") or {}).get(key) for key in SELECTED_KEYS},
            "expected_next_parent": dict(block.get("expected_next_parent") or {}),
            "inheritance": lineage.inheritance_summary(block.get("inheritance")),
            "continuation": block.get("continuation")}


def ack_summary(ack):
    """Small, sanitized view of a host ACK: status and key names, not payloads."""
    if not isinstance(ack, dict):
        return {"type": type(ack).__name__}
    result = {"accepted": ack.get("accepted"), "ack_keys": sorted(str(key) for key in ack)}
    other = {}
    for key in sorted(ack, key=str):
        if key in ("type", "accepted"):
            continue
        value = ack[key]
        if isinstance(value, str):
            other[str(key)] = value[:200]
        elif value is None or isinstance(value, (bool, int, float)):
            other[str(key)] = value
        else:
            other[str(key)] = type(value).__name__
    if other:
        result["other_fields"] = other
    return result


def official_history(rnd, records):
    """Order eligible completed records from this SDK session by their declared round."""
    by_round, by_id, conflicts, excluded = {}, {}, set(), []
    for row in records:
        identifier = row["id"]
        config = row.get("configuration")
        config = config if isinstance(config, dict) else {}
        blocks = [row, config.get("experiment_round"), config.get(history_guard.COMMIT_KEY)]
        blocks = [block for block in blocks if isinstance(block, dict)]
        numbers = [block[key] for block in blocks for key in ("round", "round_index") if key in block]
        tasks = [block[key] for block in blocks for key in ("dataset", "dataset_key") if key in block]
        if (not numbers or any(type(n) is not int or n != numbers[0] for n in numbers)
                or not 1 <= numbers[0] < rnd.round_index or any(task != rnd.dataset_key for task in tasks)
                or row.get("accepted", True) is not True or row.get("completed", True) is not True
                or str(row.get("status", "")).lower() in ("pending", "running", "failed", "rejected", "incomplete")):
            excluded.append(identifier)
            continue
        number = numbers[0]
        if identifier in by_id or number in by_round:
            conflicts.update((number, by_id.get(identifier, number)))
            excluded.append(identifier)
        by_id[identifier] = number
        by_round[number] = identifier
    legal = {number: identifier for number, identifier in sorted(by_round.items()) if number not in conflicts}
    return legal, {"excluded_ids": excluded, "conflicting_rounds": sorted(conflicts),
                   "missing_rounds": sorted(set(range(1, rnd.round_index)) - legal.keys())}


def experiment_hypothesis(rnd, action, strategy=None, recipe=None, options=None):
    goal = {"A": "提高 Macro F1，同时检查 Accuracy 和类别召回",
            "B": "降低 RMSE，同时检查 MAE、寿命区间和高估风险",
            "C": "降低 RMSE，同时检查 MAE、NASA 分数和寿命区间风险"}[rnd.dataset_key]
    if action == "WAIT":
        return (f"等待依据 {training_reason(strategy)}。假设继续保留父模型更稳健；"
                f"有新的授权验证证据时配对比较父模型和候选，检验能否{goal}。")
    evidence = training_reason(strategy) if strategy else "按固定续训配方检验当前获准 FIT 的更新机会"
    scope = getattr(rnd, "r20_projection", None)
    if scope:
        evidence += (f"，本轮放行 {scope['new_fit_rows']} 条，"
                     f"累计可用 FIT {scope['cumulative_fit_rows']} 条")
    return (f"{evidence}。从父 checkpoint 与 Adam 状态执行 {recipe}，"
            f"配置 {json.dumps(options, ensure_ascii=False, sort_keys=True)}。"
            f"在同轮授权验证上配对比较，预期{goal}。")


def finish_round(rnd, *, selected, hypothesis, change_summary, reason, configuration, seed,
                 history_ids, model_call_ids, expected_next_parent, training_action, extra=None):
    """Call ``finish`` and keep ACK success and ACK failure as separate facts.

    ``HarnessError`` is re-raised unchanged: a missing ACK means the round did
    not legally complete, and it must never be reported as acknowledged.
    """
    payload = {"selected_artifact_id": selected["selected_artifact_id"],
               "expected_next_parent": expected_next_parent,
               "model_call_ids": list(model_call_ids),
               "training_action": training_action, "hypothesis": hypothesis,
               "change_summary": change_summary, "history_ids": list(history_ids)}
    configuration = {**configuration, "experiment_round": {"round": rnd.round_index,
                                                              "dataset": rnd.dataset_key}}
    if isinstance(extra, dict):
        payload.update(extra)
    log_event("round_complete_prepared", rnd, **payload)
    try:
        ack = observed_call(rnd, "finish_ack", rnd.finish,
                            selected_artifact_id=selected["selected_artifact_id"],
                         hypothesis=hypothesis, change_summary=change_summary, reason=reason,
                         configuration=configuration, seed=seed, history_ids=history_ids,
                         model_call_ids=model_call_ids)
    except HarnessError as exc:
        log_event("decision_ack_failed", rnd, error=exc.code, detail=short_text(exc.detail),
                  **payload)
        raise
    echoed = ack.get("record") if isinstance(ack, dict) else None
    echoed = echoed if isinstance(echoed, dict) else ack if isinstance(ack, dict) else {}
    declaration_echo = {
        key: ("MATCH" if echoed[key] == payload[key] else "MISMATCH") if key in echoed else "NOT_ECHOED"
        for key in ("hypothesis", "change_summary", "history_ids")
    }
    if observations_enabled():
        log_event("round_worker_resources_at_finish", rnd, **worker_resources())
    log_event("decision_acknowledged", rnd, ack=ack_summary(ack), declaration_echo=declaration_echo, **payload)
    return ack


def _degraded_history(rnd, evidence, reason=None):
    reason = reason or evidence.get("reason")
    log_event("history_guard", rnd, evidence={**evidence, "status": "DEGRADED",
              "fit_allowed": False, "promote_allowed": False, "reason": reason})
    raise HarnessError("HISTORY_DEGRADED", reason)


def _check_guarded_state(rnd, state, evidence):
    files = [path for path in state.rglob("*") if path.is_file()]
    size = sum(path.stat().st_size for path in files)
    announced = host_limits(rnd).get("max_state_bytes")
    cap = min(CANDIDATE_BYTE_LIMIT, announced) if type(announced) is int else CANDIDATE_BYTE_LIMIT
    if os.environ.get("CONTEST_TRIAL2") == "1":
        limits = host_limits(rnd)
        cap = min(cap, *(limits.get(k, cap) for k in ("state_bytes", "state_upload_bytes_per_round")))
    if len(files) > CANDIDATE_FILE_LIMIT or size > cap:
        _degraded_history(rnd, {**evidence, "state_bytes": size, "state_cap": cap},
                          "history_state_upload_over_capacity")


def finish_wait(rnd, state, strategy, snapshot, seed, history_ids, *, policy, parent_block, inheritance,
                plan=None, history_evidence=None, attempt=None, timing=None, observed_drift=None,
                planning=None):
    parent_id = rnd.parent.artifact_id
    reason = training_reason(strategy)
    config = {"epochs": 0, "training_decision": strategy,
              "parent_checkpoint_sha256": parent_block["checkpoint_sha256"]}
    selected = lineage.selected_lineage(
        selected_id=parent_id, parent_id=parent_id, parent_identity=parent_block,
        candidate_id=None, candidate_identity=None, rollback={},
    )
    expected_next = lineage.expected_next_parent_block(selected)
    lineage_block = {"format": lineage.FORMAT, "parent": parent_block, "candidate": None,
                     "selected": selected, "expected_next_parent": expected_next,
                     "inheritance": inheritance,
                     "continuation": {"passed": None, "reason": "no_training_wait"}}
    projection = {"validation_sha256": snapshot.get("projection_sha256"),
                  "validation_rows": snapshot.get("validation_rows"),
                  "train_sha256": None, "trained": False}
    hypothesis = experiment_hypothesis(rnd, "WAIT", strategy)
    changed = (f"执行 WAIT，更新步数 0，未拟合新数据，未生成候选。"
               f"保留父产物 {parent_id}。等待依据 {reason}。公开验证行数 {projection['validation_rows']}。")
    if attempt is not None:
        hypothesis = attempt["hypothesis"]
        changed = (f"尝试执行 {attempt['recipe']}，续训中止，候选未提交。"
                   f"保留父产物 {parent_id}。中止原因 {reason}。")
    resources = {"model_output_tokens": (strategy.get("receipt") or {}).get("output_tokens")}
    if timing is not None:
        resources.update(wall_seconds=time.monotonic() - timing[0],
                         process_cpu_seconds=time.process_time() - timing[1])
    decision = {
        **config, "round": rnd.round_index, "local_public_parent": snapshot["parent_metrics"],
        "experiment": {"hypothesis": hypothesis, "change_summary": changed,
                       "training_action": "TRAIN_ABORTED" if attempt is not None else "WAIT",
                       "selection_action": "KEEP", "training_attempt": attempt,
                       "resources": resources},
        "used_history_ids": list(history_ids),
        "drift_snapshot": snapshot, "candidate_artifact_id": None, "parent_artifact_id": parent_id,
        "selected_artifact_id": parent_id, "deterministic_guard_passed": False, "reason": reason,
        "recommendation": "WAIT", "wait_no_candidate": True, "projection": projection,
        "policy": policy, "lineage": lineage_block, **(observed_drift or {}),
    }
    if state is not None:
        record = state / f"{rnd.dataset_key}-r{rnd.round_index:02d}"
        record.mkdir()
        if planning is not None:
            decision["r31_experiment"] = planning["summary"]
            shutil.copyfile(planning["path"].with_name("r31-evidence.json"), record / "r31-evidence.json")
            shutil.copyfile(planning["path"], record / "r31-planning.json")
        write_json(record / "decision.json", decision)
    finish_config = {**config, "policy": policy, "lineage": compact_lineage(lineage_block)}
    if observed_drift:
        finish_config["observed_drift"] = observed_drift["observed_drift"]
    if plan is not None:
        finish_config[history_guard.COMMIT_KEY] = history_guard.commitment(
            plan, rnd, selected_parent=expected_next,
            previous_parent=lineage.compact_identity(parent_block), candidate_id=None,
            outcome={"action": "WAIT", "guard_passed": False, "public_parent": snapshot["parent_metrics"]},
            snapshot=snapshot)
        _check_guarded_state(rnd, state, history_evidence)
    if state is not None:
        observed_call(rnd, "state_upload", rnd.save_state, state)
    else:
        log_event("trial2_parent_retained_without_state_upload", rnd, decision=decision)
    finish_round(rnd, selected=selected,
                 hypothesis=hypothesis, change_summary=changed, reason=reason,
                 configuration=finish_config, seed=seed, history_ids=history_ids,
                 model_call_ids=(planning["call_ids"] if planning is not None
                                 else [str(strategy["receipt"]["model_call_id"])]),
                 expected_next_parent=expected_next, training_action="WAIT",
                 extra={"parent_artifact_id": parent_id, "candidate_artifact_id": None})


def trial2_wait(rnd, reason, history_ids, policy, parent_block, *, strategy=None, snapshot=None,
                seed=42, state=None, plan=None, history_evidence=None, inheritance=None, attempt=None, timing=None,
                observed_drift=None):
    if strategy is None:
        # A valid receipt remains mandatory. SDK 1.0.4 owns ambiguous RPC
        # outcomes. Such sessions must stop without replaying the request.
        receipt = observed_call(rnd, "model_wait", rnd.model, [{"role": "user", "content": "训练前沿尚不可核验。保留父模型，请回复 WAIT。"}],
                            max_tokens=min(32, rnd.max_output_tokens), temperature=0, enable_thinking=False)
        usage = receipt.response.get("usage") or {}
        strategy = {"receipt": {"model_call_id": receipt.call_id,
                                "output_tokens": usage.get("completion_tokens")}}
    decision = {**strategy, "action": "WAIT", "reason": reason, "drift_type": "INSUFFICIENT_EVIDENCE",
                "origin": "deterministic_safety_fallback"}
    if attempt is not None:
        decision.update(drift_type=strategy.get("drift_type"), origin="local_training_failure")
    finish_wait(rnd, state, decision, snapshot or {"parent_metrics": {}}, seed, history_ids,
                policy=policy, parent_block=parent_block, inheritance=inheritance or {},
                plan=plan, history_evidence=history_evidence, attempt=attempt, timing=timing,
                observed_drift=observed_drift)


def check_rollback(rnd, prior_records, root, before, *, deployed_parent=None):
    """Consider only the actual predecessor of the current promoted parent."""
    parent_id = rnd.parent.artifact_id
    parent_sha = rnd.parent.checkpoint_sha256.removeprefix("sha256:")
    promotion = next((entry for entry in reversed(prior_records)
                      if entry.get("selected_artifact_id") == entry.get("candidate_artifact_id") == parent_id
                      and lineage.bare_sha256(entry.get("checkpoint_sha256")) == parent_sha), {})
    previous_id = promotion.get("parent_artifact_id")
    previous_sha = lineage.bare_sha256(promotion.get("parent_checkpoint_sha256"))
    if not previous_id or previous_id == parent_id or not previous_sha:
        return {"eligible": False, "reason": "no_verified_predecessor"}
    matches = [item for item in rnd.artifacts if item.get("artifact_id") == previous_id]
    if len(matches) != 1 or matches[0].get("artifact", {}).get("checkpoint_paths") != ["checkpoint.npz"]:
        return {"eligible": False, "reason": "predecessor_not_offered_by_host"}
    try:
        restored = rnd.restore_artifact(previous_id, root / "rollback")
    except HarnessError as exc:
        if exc.code in {"ARTIFACT_INVALID", "ARTIFACT_RECEIPT_MISMATCH", "ARTIFACT_DIGEST_MISMATCH",
                        "ARTIFACT_LIMIT", "ARTIFACT_READ_MISMATCH"}:
            return {"eligible": False, "reason": "predecessor_verification_failed"}
        raise
    checkpoint = restored / "checkpoint.npz"
    if digest(checkpoint) != previous_sha:
        return {"eligible": False, "reason": "predecessor_digest_mismatch"}
    model = r27_aux.load_checkpoint_predictor(checkpoint)
    predecessor = {"artifact_id": previous_id, "checkpoint_sha256": previous_sha,
                   "steps": model.meta["steps"],
                   "optimizer_sha256": lineage.optimizer_sha256(model),
                   "identity": lineage.model_identity(model)}
    previous_aux = ((promotion.get("predictors") or {}).get("incumbent") or {}).get("aux")
    if previous_aux and r27_aux.aux_inventory(restored) != previous_aux["files"]:
        return {"eligible": False, "reason": "predecessor_auxiliary_digest_mismatch"}
    if previous_aux and not isinstance(model, r27_aux.AuxBlendedModel):
        return {"eligible": False, "reason": "predecessor_auxiliary_load_failed"}
    verification = lineage.verify_predecessor(
        model, promotion, artifact_id=previous_id, checkpoint_sha256=previous_sha,
    )
    rollback = {**predecessor, "predecessor_verification": verification,
                "local_public_metrics": None, "eligible": False, "reason": None}
    if verification["status"] in lineage.MISMATCH_STATUSES:
        return {**rollback, "reason": "predecessor_identity_mismatch"}
    if model.meta["task"] != TASK_BY_DATASET[rnd.dataset_key] or model.meta.get("profile") != rnd.dataset_key:
        return {**rollback, "reason": "predecessor_task_mismatch"}
    validation = read_dataset(rnd.data.validation_path, model.meta["task"],
                              model.meta["classes"], model.meta["paths"])
    predictor = r31_experiment.score_components(model, validation, checkpoint)
    scores = predictor["deployed"]
    if (predictor["aux"] or {}).get("prediction_fallback"):
        return {**rollback, "reason": "predecessor_auxiliary_prediction_degraded", "predictor": predictor}
    passed = public_gate(rnd.dataset_key, before, scores)
    if deployed_parent is not None:
        _, passed, _ = r31_rul.assess(rnd, deployed_parent, model, validation, before, scores)
    return {**rollback, "eligible": passed, "local_public_metrics": scores,
            "predictor": predictor,
            "reason": None if passed else "rollback_guard_rejected"}


def train(rnd):
    r25_mode = r25_strategy.mode()["r25_mode"]
    # The R25 policy is a self-contained release switch: selecting it also
    # enables the guarded (trial-2) release semantics, because the frozen R25
    # recipes/gates are only defined there.  R24 arms still require the explicit
    # CONTEST_TRIAL2=1 flag, so their frozen behaviour is unchanged.
    trial2 = os.environ.get("CONTEST_TRIAL2") == "1" or r25_mode != "off"
    started = time.monotonic()
    cpu_started = time.process_time()
    timing = started, cpu_started
    if trial2:
        import trial2_policy
    dataset = rnd.dataset_key
    c_risk_config = trial2_policy.load_rule() if trial2 and dataset == "C" else None
    c_regression_rule = (trial2_policy.regression_rule_for("C", c_risk_config)
                         if c_risk_config is not None else {})
    c_mae_tradeoff = c_regression_rule.get("mae_tradeoff")
    task = TASK_BY_DATASET[dataset]
    declared = rnd.task.get("task", rnd.task.get("task_type", task))
    if declared != task:
        raise ValueError("dataset and task contract disagree")
    policy = round_policy()
    injected_arm = os.environ.get(f"CONTEST_R19_ARM_{dataset}")
    r25 = r25_strategy.resolve_arm(dataset, injected_arm)
    arm = r25["arm"]
    policy["r25_resolution"] = r25
    if arm is not None:
        if not trial2:
            raise ValueError("R19 recipe selection requires the guarded release")
        if arm != "static":
            continuation_options(dataset, arm)
        policy["r19_arm"] = arm
    log_event("round_policy", rnd, **policy)
    history_resolution = history_policy_for(dataset, policy)
    parent = parent_checkpoint(rnd)
    parent_model = r27_aux.load_checkpoint_predictor(
        parent, verify_file=lambda path: verify_parent_aux(rnd, parent, path))
    parent_sha = rnd.parent.checkpoint_sha256.removeprefix("sha256:")
    parent_block = identity_block(parent_model, rnd.parent.artifact_id, parent_sha)
    history = rnd.history()
    history_by_round, history_status = official_history(rnd, history)
    history_ids = list(history_by_round.values())
    log_event("official_history_resolved", rnd, references=history_by_round, **history_status)
    root = Path(tempfile.mkdtemp(prefix=f"sdk-{dataset}-r{rnd.round_index}-",
                                 dir=os.environ.get("CONTEST_WORK", "/workspace")))
    plan, history_evidence, history_training = None, None, None
    if history_resolution["applied"]:
        history_config = gas_history.pool_config(profile_config(dataset))
        try:
            incoming_state = rnd.state_workspace(root / "incoming-state")
        except (HarnessError, OSError) as exc:
            log_event("history_state_mount_unavailable", rnd, error=getattr(exc, "code", type(exc).__name__))
            incoming_state = root / "unavailable-state"
        plan, history_evidence = history_guard.prepare(
            rnd, state=incoming_state, root=root, parent=lineage.compact_identity(parent_block),
            parent_model=parent_model, records=history, config=history_config,
            mode=os.environ.get(history_guard.PROJECTION_ENV),
            campaign_override=(trial2_policy.campaign_for(rnd, history, lineage.compact_identity(parent_block))
                               if trial2 else None))
        if plan is None:
            if trial2:
                log_event("history_guard", rnd, evidence=history_evidence)
                trial2_wait(rnd, history_evidence["reason"], history_ids, policy, parent_block,
                            seed=parent_model.meta["seed"], timing=timing)
                return
            _degraded_history(rnd, history_evidence)
        state = root / "state"
        merged = plan["pool"]
        manifest = gas_history.save_pool(state, merged, merged.record)
        (state / history_guard.REGISTRY).write_bytes(plan["registry"])
        try:
            _check_guarded_state(rnd, state, history_evidence)
        except HarnessError as exc:
            if not trial2 or exc.code != "HISTORY_DEGRADED":
                raise
            trial2_wait(rnd, exc.detail, history_ids, policy, parent_block, seed=parent_model.meta["seed"], timing=timing)
            return
        statuses = {item["source"]: item["status"] for item in history_evidence["attempts"]}
        recovery = {"source": history_evidence["source"],
                    "state_status": statuses.get("state"), "parent_status": statuses.get("parent_fallback")}
        history_training = {
            "record": merged.record, "summary": {
                **_pool_summary(merged, manifest, history_config, recovery, merged.record),
                "status": "COMPLETE", "projection_mode": plan["mode"],
                "registry_sha256": plan["registry_sha256"], "public_train": history_evidence["projection"]}}
        log_event("history_guard", rnd, evidence=history_evidence)
        prior_records = history_guard.committed_decisions(plan["commits"])
        verified_records = {entry["round"]: entry for entry in prior_records}
        for entry in lineage.prior_decisions(incoming_state, dataset, rnd.round_index):
            verified = verified_records.get(entry["round"])
            if (verified is not None
                    and (entry.get("lineage") or {}).get("expected_next_parent") ==
                    verified["lineage"]["expected_next_parent"]):
                name = f"{dataset}-r{entry['round']:02d}"
                shutil.copytree(incoming_state / name, state / name)
                verified_records[entry["round"]] = entry
        prior_records = list(verified_records.values())
    else:
        state = rnd.state_workspace(root / "state")
        prior_records = lineage.prior_decisions(state, dataset, rnd.round_index)
    inheritance = lineage.verify_inheritance(
        prior_records, parent_artifact_id=rnd.parent.artifact_id, parent_sha=parent_sha,
        parent_steps=parent_block["steps"], parent_optimizer_sha256=parent_block["optimizer_sha256"],
    )
    log_event("round_lineage_inheritance", rnd, **lineage.inheritance_summary(inheritance))
    inheritance_blocked = inheritance["status"] in lineage.MISMATCH_STATUSES
    if observations_enabled():
        log_event("round_worker_resources", rnd, **worker_resources())
    reuse_projection = (dataset in ("B", "C") and r25["r25_applied"]
                        and policy["r25_mode"] == "fixed" and policy["training_policy"] == "legacy")
    r31_rul_enabled = dataset in ("B", "C") and os.environ.get("CONTEST_R31_RUL") == "1"
    r31_enabled = (dataset == "A" or r31_rul_enabled) and trial2 and os.environ.get("CONTEST_R31_PLANNER") == "1"
    on_demand_plan = on_demand.plan(dataset, policy, r25, arm, plan)
    if on_demand_plan["on_demand"]:
        policy["on_demand_policy"] = on_demand_plan["on_demand_policy"]
        log_event("on_demand_plan", rnd, **on_demand_plan)

    @lru_cache(maxsize=1)
    def read_round_validation():
        return read_dataset(rnd.data.validation_path, task,
                            parent_model.meta["classes"], parent_model.meta["paths"])

    observed_drift = observe_drift(rnd, parent, parent_model, prior_records, inheritance,
                                  read_validation=(
                                      read_round_validation
                                      if r31_enabled or reuse_projection or on_demand_plan["applicable"] else None))
    used_past = [{
        "round": entry["round"],
        "training_action": (entry.get("training_decision") or {}).get("action", "TRAIN"),
        "public_parent": summary_metrics(entry.get("local_public_parent")),
        "public_candidate": summary_metrics(entry.get("local_public_candidate")),
        "guard_passed": entry["deterministic_guard_passed"],
        "promoted": bool(entry["candidate_artifact_id"]
                         and entry["selected_artifact_id"] == entry["candidate_artifact_id"]),
        # R25: the rule may only choose among frozen recipes, so the recipe that
        # produced each completed round must travel with that round's outcome.
        "recipe": ((entry.get("training_recipe") or {}).get("recipe_id")
                   or (entry.get("r19_continuation") or {}).get("arm")
                   or ((entry.get("configuration") or {}).get("r19_continuation") or {}).get("arm")),
        "reason": short_text(entry.get("reason") or entry.get("candidate_guard_reason") or ""),
        **({"experiment": entry["experiment"]} if "experiment" in entry
           and entry["round"] >= rnd.round_index - 3 else {}),
        # R17: close the adaptive output-budget loop.  The analysis receipt of the
        # previous round is the only token feedback the strategy call can see.
        "analysis_output_tokens": (((entry.get("training_decision") or {}).get("receipt")) or {}).get("output_tokens"),
        "analysis_max_tokens": (((entry.get("training_decision") or {}).get("receipt")) or {}).get("max_output_tokens_requested"),
        "analysis_finish_reason": (((entry.get("training_decision") or {}).get("receipt")) or {}).get("finish_reason"),
    } for entry in prior_records]
    strategy = None
    snapshot = None
    if arm == "static":
        trial2_wait(rnd, "frozen_development_static_policy", history_ids, policy, parent_block,
                    seed=parent_model.meta["seed"], state=state, inheritance=inheritance, timing=timing)
        return
    if arm == "opportunity":
        previous_attempt = next((entry for entry in reversed(prior_records)
                                 if entry.get("candidate_artifact_id") and entry.get("projection")), None)
        if previous_attempt:
            projection_before = previous_attempt["projection"]
            if (projection_before.get("train_sha256") == "sha256:" + digest(rnd.data.train_path)
                    and projection_before.get("validation_sha256") == "sha256:" + digest(rnd.data.validation_path)):
                trial2_wait(rnd, "unchanged_training_and_validation_projection", history_ids, policy,
                            parent_block, seed=parent_model.meta["seed"], state=state,
                            inheritance=inheritance, timing=timing)
                return
    r31_run, r31_pick = None, None
    if r31_enabled:
        validation = read_round_validation()
        fit = read_dataset(rnd.data.train_path, task, parent_model.meta["classes"], parent_model.meta["paths"])
        limit = getattr(rnd, "wall_seconds", None)
        deadline = started + limit if type(limit) in (float, int) and limit > 0 else None
        byte_cap, _ = candidate_byte_cap(rnd)
        cap = r31_experiment.capability(
            rnd, fit, validation, parent_model, parent, inherited=not inheritance_blocked,
            history_pool=plan is not None, slots=min(2, getattr(rnd, "r31_candidate_slots", 2)),
            candidate_byte_limit=byte_cap,
            remaining_seconds=None if deadline is None else deadline - time.monotonic())
        incumbent = r31_experiment.score_components(parent_model, validation, parent)
        state_path = root / "r31-planning.json"
        details = ({"rul": r31_rul.diagnostics(dataset, parent_model, fit, validation)} if r31_rul_enabled else
                   {"per_class": classification_detail(parent_model, validation)["classes"]})
        evidence = {
            "capability": cap, "incumbent": {**incumbent, **details},
            "round_goal": {"host_prompt_version": getattr(rnd, "prompt_version", None),
                           "goal": (cap["planning"]["target"] if r31_rul_enabled else
                                    "Improve fixed-six Macro-F1 against the deployed predictor while preserving all gates.")},
            "drift": observed_drift.get("observed_drift") or {"status": "UNAVAILABLE"},
            "history": {"legacy": [{key: row[key] for key in
                                     ("round", "recipe", "public_parent", "public_candidate", "reason")}
                                    for row in used_past[-3:]],
                        "planning_feedback": r31_experiment.feedback(prior_records)},
        }
        # Official Round.model injects rnd.prompt itself. The local real-gateway
        # adapter mirrors that behavior in its system message.
        mode = os.environ.get("CONTEST_R31_MODE", "parallel")
        retrieval = os.environ.get("CONTEST_R31_RETRIEVAL", "none")
        methods = (("hybrid_route", "rules_budget", *r31_hybrid.RUL_MODES) if r31_rul_enabled else r31_hybrid.MODES)
        if mode not in ("parallel", *r31_sequence.MODES, *methods) or retrieval not in r31_sequence.RETRIEVALS:
            raise ValueError("invalid R31 planning or retrieval mode")
        if mode in methods:
            scheduler = r31_hybrid.run_rul if r31_rul_enabled else r31_hybrid.run
            summary, r31_pick = scheduler(
                rnd, parent, parent_model, cap, evidence, root, (fit, validation),
                lambda: trial2_policy.training_window(rnd, started), prior_records,
                deadline=deadline, mode=mode)
            chosen_plan, call_ids = summary["plan"], summary["call_ids"]
        elif mode != "parallel":
            summary, r31_pick = r31_sequence.run(
                rnd, parent, parent_model, cap, evidence, root, (fit, validation),
                lambda: trial2_policy.training_window(rnd, started), prior_records,
                deadline=deadline, mode=mode, retrieval=retrieval,
                grounded=os.environ.get("CONTEST_R31_GROUNDED_REVIEW") == "1")
            chosen_plan, call_ids = summary["plan"], summary["call_ids"]
        else:
            r31_experiment.json_file(root / "r31-evidence.json", evidence)
            r31_run = r31_experiment.planner_request(rnd, cap, evidence, state_path, deadline=deadline)
            chosen_plan = r31_run["plan"]
            call_ids = [attempt["call_id"] for attempt in r31_run["attempts"]]
            summary = {"capability": cap, "plan_sha256": r31_run.get("plan_sha256"), "plan": chosen_plan,
                       "validation_errors": [attempt["validation_error"] for attempt in r31_run["attempts"]],
                       "call_ids": call_ids, "candidates": [], "fallback": None}
            if chosen_plan and chosen_plan["action"] == "TRAIN":
                outcomes, r31_pick = r31_experiment.run_candidates(
                    rnd, parent, parent_model, cap, chosen_plan, (fit, validation), root,
                    lambda: trial2_policy.training_window(rnd, started))
                summary["candidates"] = outcomes
        if r31_pick is None:
            summary["fallback"] = ("invalid_plan" if chosen_plan is None else
                                   "planned_wait" if chosen_plan["action"] == "WAIT" else "all_candidates_failed")
            wait = {"action": "WAIT", "reason": summary["fallback"], "drift_type": "INSUFFICIENT_EVIDENCE",
                    "origin": "r31_planner", "receipt": {"model_call_id": call_ids[-1]}}
            snapshot = {"parent_metrics": incumbent["deployed"], "validation_rows": len(validation["ids"]),
                        "projection_sha256": validation["sha256"]}
            finish_wait(rnd, state, wait, snapshot, parent_model.meta["seed"], history_ids,
                        policy=policy, parent_block=parent_block, inheritance=inheritance, plan=plan,
                        history_evidence=history_evidence, timing=timing, observed_drift=observed_drift,
                        planning={"summary": summary, "path": state_path, "call_ids": call_ids})
            return
        r31_run = {"summary": summary, "path": state_path, "call_ids": call_ids}
        # Planned candidates use the unchanged standard gas gate. No legacy
        # experimental arm can change the plan or enable a trade-off exception.
        arm = None
        policy["r19_arm"] = None
    if not r31_enabled and policy["training_policy"] == "qwen":
        if plan is not None:
            previous = history_guard.prior_snapshot(incoming_state, plan["commits"].get(rnd.round_index - 1))
        else:
            previous = prior_records[-1].get("drift_snapshot") if prior_records else None
        strategy, snapshot, seed = recommend_training(
            rnd, parent, previous, LEARNING_RATES[dataset], recent_outcomes=used_past,
            parent_model=parent_model, validation=read_round_validation(),
            **({"fit_summary": {"class_counts": history_training["summary"]["class_counts"],
                               "new_rows": history_training["record"]["n_current_added"],
                               "pool_fingerprint": history_evidence["pool_fingerprint"]}}
               if trial2 and plan is not None else {}),
        )
        if strategy["action"] == "WAIT":
            finish_wait(rnd, state, strategy, snapshot, seed, history_ids,
                        policy=policy, parent_block=parent_block, inheritance=inheritance,
                        plan=plan, history_evidence=history_evidence, timing=timing)
            return
    if not r31_enabled and policy.get("r25_mode") == "rule" and arm not in ("static", None):
        # The rule replaces only the WAIT/TRAIN boundary.  Its five-field answer
        # is validated by the unchanged production validator, and the selected
        # recipe must come from the frozen menu; the gates below are untouched.
        previous = prior_records[-1].get("drift_snapshot") if prior_records else None
        projection_hint = getattr(rnd, "r20_projection", None)
        coverage = None
        if isinstance(projection_hint, dict):
            coverage = {"new_rows": projection_hint.get("new_fit_rows"),
                        "cumulative_rows": projection_hint.get("cumulative_fit_rows"),
                        "validation_rows": projection_hint.get("validation_rows")}
        elif history_training is not None:
            coverage = {"new_rows": history_training["record"].get("n_current_added"),
                        "cumulative_rows": history_training["record"].get("n_after")}
        strategy, snapshot, seed = r25_strategy.rule_recommendation(
            rnd, parent, previous, LEARNING_RATES[dataset], recent_outcomes=used_past,
            parent_model=parent_model, validation=read_round_validation(), fit_summary=coverage,
            allowed_recipes=r25_strategy.RULE_RECIPE_MENUS[dataset])
        log_event("r25_rule_decision", rnd, action=strategy["action"],
                  drift_type=strategy["drift_type"], reason_code=strategy["rule"]["code"],
                  recipe=strategy["r25_recipe"], evidence_ids=strategy["evidence_ids"])
        if strategy["action"] == "WAIT":
            finish_wait(rnd, state, strategy, snapshot, seed, history_ids,
                        policy=policy, parent_block=parent_block, inheritance=inheritance,
                        plan=plan, history_evidence=history_evidence, timing=timing)
            return
        chosen_arm = strategy.get("r25_recipe")
        if chosen_arm and chosen_arm != arm:
            continuation_options(dataset, chosen_arm)
            arm = chosen_arm
            policy["r19_arm"] = arm
            log_event("r25_recipe_selected", rnd, arm=arm,
                      reason=strategy["r25_recipe_reason"].get("reason"))
    if not r31_enabled and on_demand_plan["applicable"]:
        # R30 on-demand continuation: score the current parent on this round's
        # own projection first, then skip only a continuation this submission
        # already measured and that is still valid.  The switch, the arm and the
        # gates are unchanged: a WAIT round still needs its own model receipt.
        round_snapshot = observed_drift.get("observed_drift_snapshot") or {}
        aux_plan = (r27_aux.round_plan(dataset, prior_records)
                    if r27_aux.dataset_mode(dataset)["r27_mode"] != "off" else
                    {"enabled": False, "family": None, "reason": "mode_off"})
        parent_scores, parent_classes = on_demand.parent_evidence(
            dataset, parent_model, read_round_validation(),
            **({"rule": c_risk_config} if dataset == "C" else {}))
        with open(rnd.data.train_path, "rb") as handle:
            fit_fingerprint = "sha256:" + hashlib.file_digest(handle, "sha256").hexdigest()
        assessment = on_demand.assess(
            dataset=dataset, observation=observed_drift.get("observed_drift") or {},
            prior_records=prior_records, inheritance=inheritance,
            fit_sha256=fit_fingerprint,
            validation_sha256=round_snapshot.get("projection_sha256"),
            parent_sha256=parent_sha,
            parent_files=parent_file_fingerprint(rnd),
            parent_metrics=parent_scores, parent_classes=parent_classes,
            recipe=on_demand.recipe_for(dataset, arm, policy, aux_plan))
        observed_drift["on_demand"] = assessment
        log_event("on_demand_assessment", rnd, **assessment)
        if assessment["action"] == "WAIT":
            receipt = observed_call(
                rnd, "model_wait", rnd.model,
                [{"role": "user", "content": on_demand.wait_prompt(dataset, assessment)}],
                max_tokens=min(32, rnd.max_output_tokens), temperature=0, enable_thinking=False)
            usage = receipt.response.get("usage") or {}
            strategy = {"action": "WAIT", "drift_type": "NO_CLEAR_SHIFT",
                        "reason": on_demand.WAIT_TEXT[dataset],
                        "origin": "deterministic_on_demand", "on_demand": assessment,
                        "receipt": {"model_call_id": receipt.call_id,
                                    "output_tokens": usage.get("completion_tokens")}}
            finish_wait(rnd, state, strategy, round_snapshot, parent_model.meta["seed"], history_ids,
                        policy=policy, parent_block=parent_block, inheritance=inheritance,
                        timing=timing, observed_drift=observed_drift)
            return
    recipe = ({"applied": False, "selected": None, "recipe_id": None}
              if r31_enabled else training_recipe_for(dataset, policy))
    if recipe["applied"] and arm is not None and "recipe_id" not in continuation_options(dataset, arm):
        raise ValueError("R19 arm conflicts with CONTEST_GAS_RECIPE")
    attempt = None
    prepared_fit = None
    if r31_enabled:
        picked, output, report, r31_built = r31_pick
        hypothesis = r31_run["summary"]["plan"]["hypothesis"]
        steps = {"applied": False}
        if r31_rul_enabled:
            recipe_name = f"R31-{dataset}-{picked['spec']['sampling']}"
        else:
            recipe_name = report["training_recipe"]["identity"]["recipe_id"]
            recipe = {"applied": True, "selected": recipe_name, "recipe_id": recipe_name}
    else:
        try:
            window = trial2_policy.training_window(rnd, started) if trial2 else nullcontext()
            with window, observe_stage(rnd, "main_training"):
                prepared = {}
                if reuse_projection:
                    prepared_fit = read_dataset(rnd.data.train_path, task,
                                                parent_model.meta["classes"], parent_model.meta["paths"])
                    prepared["prepared"] = (prepared_fit, read_round_validation())
                if r25["r25_applied"] and arm == "r25_a_hist_limited":
                    if plan is None:
                        classes, paths = parent_model.meta["classes"], parent_model.meta["paths"]
                        fit = read_dataset(rnd.data.train_path, task, classes, paths)
                        try:
                            source_batch_numbers(fit.get("groups"), len(fit["y"]))
                            batch_issue = None
                        except ValueError as exc:
                            batch_issue = str(exc)
                        validation = read_dataset(rnd.data.validation_path, task, classes, paths)
                        prepared["prepared"] = (fit, validation)
                    else:
                        batch_issue = "history replay FIT has no aligned source batch metadata"
                    if batch_issue is not None:
                        policy["gas_recipe_fallback"] = {"requested_arm": arm,
                                                         "effective_arm": "r25_a_quota_mild",
                                                         "reason": batch_issue}
                        arm = policy["r19_arm"] = "r25_a_quota_mild"
                        log_event("gas_recipe_fallback", rnd, **policy["gas_recipe_fallback"])
                if arm is not None:
                    selected_options = continuation_options(dataset, arm)
                    if "recipe_id" in selected_options:
                        recipe.update({"applied": True, "selected": selected_options["recipe_id"],
                                       "recipe_id": selected_options["recipe_id"]})
                log_event("round_recipe", rnd, **recipe)
                steps = step_preset_for(dataset, policy)
                log_event("round_steps", rnd, **steps)
                output = root / "training"
                history_training_kwargs = {"canonical_history": plan} if plan is not None else {}
                if arm is not None:
                    fit_options = {**selected_options, "final_validation_only": True}
                elif recipe["applied"]:
                    fit_options = {"recipe_id": recipe["recipe_id"]}
                elif steps["applied"]:
                    fit_options = {"epochs": steps["epochs"], "learning_rate": steps["learning_rate"]}
                else:
                    fit_options = {"epochs": 1, "learning_rate": LEARNING_RATES[dataset]}
                recipe_name = recipe.get("recipe_id") or arm or "checkpoint_continuation"
                hypothesis = experiment_hypothesis(rnd, "TRAIN", strategy, recipe_name, fit_options)
                attempt = {"hypothesis": hypothesis, "fit_options": fit_options, "recipe": recipe_name}
                write_json(root / "training_intent.json", {**attempt, "strategy": strategy})
                log_event("training_intent", rnd, hypothesis=hypothesis, recipe=recipe_name, fit_options=fit_options)
                report = train_run(dataset, rnd.data.train_path, rnd.data.validation_path, output,
                                   resume=parent, stage_id=f"sdk-{dataset}-r{rnd.round_index}",
                                   **fit_options, **history_training_kwargs, **prepared)
        except (TimeoutError, ValueError, OSError, FloatingPointError) as exc:
            if not trial2:
                raise
            log_event("trial2_local_training_abandoned", rnd, error=type(exc).__name__, detail=short_text(exc))
            trial2_wait(rnd, short_text(exc), history_ids, policy, parent_block, strategy=strategy,
                        snapshot=snapshot, seed=parent_model.meta["seed"], state=state, plan=plan,
                        history_evidence=history_evidence, inheritance=inheritance, attempt=attempt, timing=timing,
                        observed_drift=observed_drift)
            return
    b_calibration = None
    if dataset == "B" and arm is None:
        report, b_calibration = attach_b_prediction_calibration(
            output / "checkpoint.npz", rnd.data.validation_path, report)
        log_event("b_prediction_calibration", rnd, **b_calibration)
    if history_training is not None:
        history_report = report.get("history_fit")
        if not isinstance(history_report, dict):
            raise ValueError("history training evidence missing from the report")
        record = history_training["record"]
        if history_report.get("n_merged") != record["n_after"]:
            raise ValueError("history FIT count is inconsistent with the merge record")
        history_training["report"] = history_report
    checkpoint = output / "checkpoint.npz"
    candidate_sha = digest(checkpoint)
    continued, continuation_reason = lineage.continuation_check(report, parent_sha, candidate_sha)
    if not continued:
        raise ValueError(f"continuation lineage is incomplete: {continuation_reason}")
    candidate_model = Model.load(checkpoint)
    r27_record = None
    r27_plan = None
    r27_family_model = None
    r27_declaration = None
    r27_selection = None
    r27_files = []
    r27_mode = r27_aux.dataset_mode(dataset)
    if r31_enabled and r31_built is not None:
        r27_record = {**picked["auxiliary_trial"], "family": picked["spec"]["family"],
                      "plan": {"enabled": True, "reason": "r31_experiment"}}
        if r31_built["attached"]:
            candidate_model = r27_aux.load_checkpoint_predictor(checkpoint)
            r27_family_model = r31_built["family_model"]
            r27_declaration = r31_built["declaration"]
            report["validation_after"] = picked["component"]["deployed"]
            if task == "classification":
                report["validation_detail_after"] = classification_detail(candidate_model, read_round_validation())
    elif not r31_enabled and r27_mode["r27_mode"] != "off":
        try:
            r27_plan = r27_aux.round_plan(dataset, prior_records)
            if r27_plan.get("enabled"):
                if reuse_projection:
                    fit_data, validation_data = prepared_fit, read_round_validation()
                else:
                    fit_data = read_dataset(rnd.data.train_path, task,
                                            candidate_model.meta["classes"], candidate_model.meta["paths"])
                    validation_data = read_dataset(rnd.data.validation_path, task,
                                                   candidate_model.meta["classes"], candidate_model.meta["paths"])
                built = observed_call(rnd, "auxiliary_fit_and_selection", r27_aux.build_candidate,
                                      dataset, task, fit_data, validation_data,
                                                candidate_model,
                                                family_name=r27_plan["family"],
                                                seed=candidate_model.meta["seed"],
                                                round_index=rnd.round_index, plan=r27_plan,
                                                parent_model=parent_model,
                                                **({"regression_rule": c_regression_rule} if c_mae_tradeoff else {}))
                r27_selection = {key: built["selection"].get(key) for key in
                                 ("selected_weight", "main", "family", "primary")}
                r27_record = {"plan": r27_plan, "attached": bool(built["attached"]),
                              "weight": built["weight"], "family": r27_plan["family"],
                              "reason": built["reason"], "selection": r27_selection}
                if built["attached"]:
                    candidate_model = built["model"]
                    r27_family_model = built["family_model"]
                    r27_declaration = built["declaration"]
                    report["validation_after"] = metrics(candidate_model, validation_data)
                    if task == "classification":
                        report["validation_detail_after"] = classification_detail(candidate_model, validation_data)
        except (ValueError, KeyError, TypeError, MemoryError, FloatingPointError,
                OSError, ArithmeticError) as exc:
            r27_record = {"plan": r27_plan, "attached": False,
                          "reason": "aux_build_failed:%s" % type(exc).__name__,
                          "detail": short_text(exc)}
    log_event("r27_nested_family", rnd,
              enabled=bool(r27_record and r27_record.get("plan", {}).get("enabled")),
              attached=bool(r27_record and r27_record.get("attached")),
              family=(r27_record or {}).get("family"), weight=(r27_record or {}).get("weight"),
              reason=(r27_record or {}).get("reason") or (r27_plan or {}).get("reason"))
    candidate_identity = lineage.model_identity(candidate_model)
    candidate_optimizer = lineage.optimizer_sha256(candidate_model)
    recipe_evidence = None
    recipe_summary = None
    if recipe["applied"]:
        recipe_evidence = report.get("training_recipe")
        if not isinstance(recipe_evidence, dict) or not isinstance(recipe_evidence.get("identity"), dict):
            raise ValueError("recipe training evidence missing from report")
        if recipe_evidence["identity"].get("recipe_id") != recipe["recipe_id"]:
            raise ValueError("recipe identity mismatch in training report")
        expected_calibration = recipe_evidence.get("calibration")
        actual_calibration = candidate_model.meta.get("predict_calibration")
        if (expected_calibration is None) != (actual_calibration is None):
            raise ValueError("candidate calibration presence differs from the frozen recipe")
        if expected_calibration is not None:
            if [float(v) for v in actual_calibration["boost"]] != [float(v) for v in expected_calibration["boost"]]:
                raise ValueError("candidate calibration differs from the training report")
            boost_sha = "sha256:" + hashlib.sha256(json.dumps(
                [float(v) for v in expected_calibration["boost"]],
                separators=(",", ":")).encode("utf-8")).hexdigest()
            if recipe_evidence.get("calibration_boost_sha256") != boost_sha:
                raise ValueError("recipe calibration identity is inconsistent")
        fit_block = recipe_evidence.get("fit") or {}
        recipe_summary = {
            "selected": recipe["selected"],
            "recipe_id": recipe["recipe_id"],
            "identity": recipe_evidence["identity"],
            "calibration_present": expected_calibration is not None,
            "calibration_boost_sha256": recipe_evidence.get("calibration_boost_sha256"),
            "fit_ids_sha256": fit_block.get("fit_ids_sha256"),
            "n_samples": fit_block.get("n_samples"),
            "class_counts": fit_block.get("class_counts"),
            "resample": fit_block.get("resample"),
            "class_weights": fit_block.get("class_weights"),
            "validation_detail_before": report.get("validation_detail_before"),
            "validation_detail_after": report.get("validation_detail_after"),
        }
    incumbent_predictor = (incumbent if r31_enabled else
                           r31_experiment.score_components(parent_model, read_round_validation(), parent))
    before = incumbent_predictor["deployed"]
    projection = {"train_sha256": report["train_sha256"],
                  "validation_sha256": report["validation_sha256"],
                  "validation_rows": report["validation_rows"],
                  "profile_sha256": report["profile_sha256"],
                  "stage_id": report["stage_id"]}
    config = {"epochs": report["final_epochs"] - report["initial_epochs"],
              "learning_rate": report["learning_rate"],
              "batch_size": report["batch_size"], "primary_metric": PRIMARY[dataset],
              "parent_checkpoint_sha256": parent_sha, "checkpoint_sha256": candidate_sha,
              "initial_steps": report["initial_steps"], "final_steps": report["final_steps"],
              "training_steps": report["final_steps"] - report["initial_steps"]}
    if recipe_summary is not None:
        config["recipe"] = recipe_summary
    if b_calibration is not None:
        config["b_calibration"] = b_calibration
    if arm is not None:
        config["r19_continuation"] = {"arm": arm, "options": selected_options,
                                       "sampling": report.get("sampling"),
                                       "calibration": report.get("calibration")}
    if steps["applied"]:
        hypothesis = ("按 R17 冻结步长预设继续训练，在当前获准公开验证集改善主指标并保持风险项。")
        changed = ("从本轮平台父 checkpoint.npz 及 Adam 状态继续训练；只改变冻结预设登记的 "
                   "epochs/learning_rate，MLP结构/缩放/类别顺序/优化器状态不变。")
    sampling = report.get("sampling") or (recipe_summary or {}).get("resample")
    sampling_mode = sampling.get("mode", sampling.get("kind", "configured")) if isinstance(sampling, dict) else "unchanged"
    calibration = candidate_model.meta.get("predict_calibration")
    calibration_name = calibration.get("format", "present") if isinstance(calibration, dict) else "absent"
    if getattr(rnd, "r20_projection", None) is not None:
        projection["r20"] = rnd.r20_projection
    changed = (
        f"从父 checkpoint 续训，使用 {report['train_rows']} 条训练投影记录（{report['train_sha256']}），"
        f"公开验证 {report['validation_rows']} 条。配方 {recipe_name}，实际 {config['epochs']} epoch，"
        f"{config['training_steps']} 个更新步，学习率 {config['learning_rate']}，采样 {sampling_mode}，"
        f"候选校准 {calibration_name}。"
        + ("使用类权重加权交叉熵与标签平滑。" if recipe_summary is not None else
           "使用标准化目标上的回归损失。" if task == "regression" else "使用分类交叉熵。")
        + "保留模型结构与标准化，已生成待评估候选。"
    )
    candidate = root / "candidate"
    candidate.mkdir()
    checkpoint.replace(candidate / "checkpoint.npz")
    history_candidate = None
    code_paths = []
    if r27_declaration is not None:
        r27_files = r27_aux.save_aux(candidate, {"family_model": r27_family_model,
                                                 "declaration": r27_declaration})
        r27_declaration["files"] = r27_aux.aux_inventory(candidate)
        config["r27_aux"] = r27_declaration
        r27_record["files"] = r27_declaration["files"]
    host_limit_block = host_limits(rnd)
    byte_cap, byte_cap_source = candidate_byte_cap(rnd)
    if r27_declaration is not None:
        code_paths = [*code_paths, *r27_files]
    if r31_enabled:
        config["r31"] = {"plan_sha256": r31_run["summary"]["plan_sha256"], "slot": picked["slot"],
                         "candidate": picked["spec"], "executed": picked["configuration"]}
    if history_training is not None:
        # The merged pool travels inside the candidate artifact and is declared in
        # code_paths, so the next round can recover it through the parent mount if
        # the state mount is unavailable. The SDK's own 64 MiB / 64 file limits
        # are re-checked here and recorded with the candidate bytes.
        code_paths = gas_history.copy_state(state, candidate)
        shutil.copyfile(state / history_guard.REGISTRY, candidate / history_guard.REGISTRY)
        code_paths = [*code_paths, history_guard.REGISTRY]
        for name in HISTORY_FILES:
            if digest(candidate / name) != digest(state / name):
                raise ValueError("candidate history file differs from the state file")
        history_candidate = candidate_inventory(candidate, byte_limit=byte_cap)
        config["history"] = {**history_training["summary"],
                             "candidate": history_candidate,
                             "candidate_byte_cap_source": byte_cap_source,
                             "pool_files": list(code_paths),
                             "host_limits": host_limit_block}
    serialized_candidate = r27_aux.load_checkpoint_predictor(candidate / "checkpoint.npz")
    candidate_predictor = r31_experiment.score_components(
        serialized_candidate, read_round_validation(), candidate / "checkpoint.npz")
    after = candidate_predictor["deployed"]
    candidate_model = serialized_candidate
    artifact_matches_composition = (
        r27_declaration is None or
        (candidate_predictor["aux"] is not None and not candidate_predictor["aux"]["prediction_fallback"]))
    log_event("candidate_request_prepared", rnd, hypothesis=hypothesis, change_summary=changed,
              checkpoint_sha256=candidate_sha)
    try:
        submission = observed_call(
            rnd, "candidate_upload_and_host_scoring", rnd.submit_candidate, candidate, hypothesis=hypothesis, change_summary=changed, configuration=config,
            seed=report["seed"], checkpoint_paths=["checkpoint.npz"],
            code_paths=list(code_paths), predict_argv=PREDICT_ARGV,
        )
    except HarnessError as exc:
        log_event("candidate_request_failed", rnd, error=exc.code, hypothesis=hypothesis, change_summary=changed)
        raise
    candidate_id = submission["artifact_id"]
    log_event("candidate_received", rnd, artifact_id=candidate_id, response=ack_summary(submission))
    parent_id = rnd.parent.artifact_id
    if any(item.get("artifact_id") == candidate_id for item in rnd.artifacts) or candidate_id == parent_id:
        raise HarnessError("CANDIDATE_ID_REUSED")
    candidate_block = {"artifact_id": candidate_id, "checkpoint_sha256": candidate_sha,
                       "steps": candidate_model.meta["steps"],
                       "optimizer_sha256": candidate_optimizer,
                       "identity": candidate_identity}
    if r31_enabled:
        picked["artifact_id"] = candidate_id
    summary = submission.get("summary")
    raw_metrics = summary.get("metrics") if isinstance(summary, dict) else None
    host_metrics = summary_metrics(raw_metrics)
    metric_diagnostics = metric_diagnostic(dataset, raw_metrics, host_metrics,
                                           local_metrics=after, projection=projection)
    passed, candidate_guard_reason = candidate_guard(
        dataset, before, after, host_metrics,
        **({"mae_tradeoff": c_mae_tradeoff} if c_mae_tradeoff else {}))
    if not artifact_matches_composition:
        passed, candidate_guard_reason = False, "candidate_auxiliary_prediction_degraded"
    # R17 layered gate (versioned in trial2-gas-risk.json:gate_version).  Layer 1
    # is legality, Layer 2 is evaluation adequacy (INSUFFICIENT_EVIDENCE is not a
    # performance failure and never promotes by itself), Layer 3 is the paired
    # performance/risk layer.  ``passed``/``checks`` of the frozen v1 rule stay
    # visible through ``v1_compat`` for the historical records.
    layered_risk = None
    device_guard = None
    if trial2:
        if dataset == "A":
            fit_ids = (plan["pool"].ids_list() if arm in trial2_policy.GAS_F1_ARMS and plan else None)
            layered_risk = trial2_policy.gas_risk(rnd, parent_model, candidate_model, fit_ids=fit_ids)
            if arm is not None:
                tradeoff = trial2_policy.gas_promotion_gate(layered_risk, arm)
                layered_risk["r19_recall_tradeoff"] = tradeoff
                if tradeoff["passed"] and tradeoff["route"] == "f1_tradeoff":
                    layered_risk["standard_decision"] = layered_risk["decision"]
                    layered_risk.update(passed=True, decision="PROMOTE_ELIGIBLE",
                                        decision_reason="supported_macro_f1_tradeoff", decision_failed=[])
                elif not tradeoff["passed"] and layered_risk["passed"]:
                    layered_risk.update(passed=False, decision="PERFORMANCE_REJECT")
        else:
            layered_risk = observed_call(
                rnd, "local_regression_gate", trial2_policy.regression_risk, rnd, parent_model, candidate_model,
                **({"rule": c_risk_config} if c_risk_config is not None else {}),
                **({"prepared": read_round_validation()} if reuse_projection else {}))
            if dataset == "B" and arm == "teammate_rmse":
                tradeoff = trial2_policy.bearing_promotion_gate(layered_risk)
                layered_risk["bearing_rmse_tradeoff"] = tradeoff
                if tradeoff["passed"] and not layered_risk["passed"]:
                    layered_risk["standard_decision"] = layered_risk["decision"]
                    layered_risk.update(passed=True, decision="PROMOTE_ELIGIBLE",
                                        decision_reason="supported_pooled_rmse_gain")
                elif tradeoff["emergency_group_veto"]:
                    layered_risk.update(passed=False, decision="PERFORMANCE_REJECT",
                                        decision_reason="bearing_group_rmse_emergency_veto")
            if dataset == "B" and (r31_rul_enabled or policy.get("r25_mode") in ("fixed", "rule")):
                # R25 additive veto: a pooled gain may not hide a large per-device
                # regression (R24 Bearing1_4 +47.02%).  Frozen 10% relative
                # threshold, current public validation rows only.
                device_guard = trial2_policy.bearing_device_guard(
                    rnd, parent_model, candidate_model,
                    **({"prepared": read_round_validation()} if reuse_projection else {}))
                layered_risk["device_guard"] = device_guard
                if device_guard["status"] == "INSUFFICIENT_EVIDENCE":
                    layered_risk["unmeasurable_checks"].append({
                        "scope": "device_guard", "reason": device_guard["reason"],
                    })
                # A missing device group leaves the overall gate in charge.
                # Measured regressions and invalid row alignment can veto.
                if layered_risk["passed"] and device_guard["passed"] is False:
                    measured = device_guard["status"] == "PERFORMANCE_REJECT"
                    layered_risk.update(
                        passed=False, decision="PERFORMANCE_REJECT" if measured else "INSUFFICIENT_EVIDENCE",
                        decision_reason="per_device_degradation" if measured else device_guard["reason"])
                    if passed and measured:
                        passed = False
                        candidate_guard_reason = "per_device_degradation"
        if passed and not layered_risk["passed"]:
            passed = False
            candidate_guard_reason = _layered_rejection_reason(dataset, layered_risk)
    if inheritance_blocked:
        # A contradicting parent identity disables every action that would change
        # the host model; training still happens against the host parent and is
        # recorded, but this round cannot promote or roll back.
        passed = False
        gate_reason = "inheritance_identity_mismatch"
        rollback = {"eligible": False, "reason": "inheritance_identity_mismatch"}
    else:
        gate_reason = candidate_guard_reason
        if gate_reason in ROLLBACK_ELIGIBLE_REASONS:
            rollback = check_rollback(rnd, prior_records, root, before,
                                      **({"deployed_parent": parent_model} if r31_rul_enabled else {}))
        else:
            rollback = {"eligible": False, "reason": "validation_projection_unverified"}
    evidence = {"dataset": dataset, "round": rnd.round_index,
                "primary_metric": PRIMARY[dataset], "history_records_read": len(history),
                "recent_round_outcomes": used_past,
                "local_public_parent": before, "local_public_candidate": after,
                "predictors": {"incumbent": incumbent_predictor, "candidate": candidate_predictor},
                "host_public_candidate": host_metrics, "deterministic_guard_passed": passed,
                "candidate_guard_reason": gate_reason,
                "candidate_guard_reason_raw": candidate_guard_reason,
                "inheritance_status": inheritance["status"],
                "inheritance_reason": inheritance["reason"],
                "inheritance_blocked": inheritance_blocked,
                "training_recipe": recipe,
                "training_steps": steps,
                "projection": projection, "rollback": rollback}
    if r27_record is not None:
        evidence["r27"] = r27_record
    if layered_risk is not None:
        evidence["gas_key_class_risk" if dataset == "A" else "regression_layer_risk"] = layered_risk
    if device_guard is not None:
        evidence["device_guard"] = device_guard
    if policy.get("r25_mode", "off") != "off":
        evidence["r25"] = {
            "mode": policy.get("r25_mode"), "default_arm": r25_strategy.DEFAULT_ARMS[dataset],
            "effective_arm": arm, "arm_source": r25.get("source"),
            "rule": (strategy or {}).get("rule") if isinstance(strategy, dict) else None,
            "recipe_decision": ((strategy or {}).get("r25_recipe_reason")
                                if isinstance(strategy, dict) else None),
            "risk_config": "r25-risk.json:device_guard" if device_guard is not None else None,
        }
    if history_training is not None:
        # Full merge record and pool evidence live in decision.json (<8KB); the
        # bounded summary in ``config["history"]`` is what travels to finish and
        # to the host candidate declaration.
        evidence["history"] = {
            **history_training["summary"],
            "merge_record": history_training["record"],
            "recovery_attempts": history_evidence["attempts"],
            "training_fit": {
                "n_current": history_training["report"]["n_current"],
                "n_history": history_training["report"]["n_history"],
                "n_merged": history_training["report"]["n_merged"],
                "merged_ids_sha256": history_training["report"]["merged_ids_sha256"],
                "class_counts": history_training["report"]["class_counts"],
                "pool_source": history_training["report"]["pool_source"],
            },
            "candidate": history_candidate,
            "policy": history_resolution,
        }
    else:
        evidence["history"] = {"mode": policy["gas_history"], "enabled": False,
                               "applied": False,
                               "reason": history_resolution["reason"]}
    identity = {"parent_artifact_id": parent_id, "candidate_artifact_id": candidate_id}
    options_text = ['{"action":"KEEP"}']
    if passed:
        options_text.append('{"action":"PROMOTE"}')
    if rollback["eligible"]:
        options_text.append('{"action":"ROLLBACK"}')
    # R17: the host authorisation is the hard limit; our previous 256-token soft
    # cap is replaced by the adaptive decision budget (never lower than the
    # useful minimum unless the host itself authorises less).
    decision_history = [{
        "requested": entry.get("max_output_tokens_requested"),
        "output_tokens": entry.get("output_tokens"),
        "finish_reason": entry.get("finish_reason"),
    } for entry in prior_records[-3:]]
    budget = r17_budget.decision_limit(
        rnd, model_name=getattr(rnd, "model_name", None), options_count=len(options_text),
        previous=decision_history)
    token_limit = budget["requested"]
    model_settings = {"thinking_requested": False, "platform_output_limit": rnd.max_output_tokens,
                      "token_budget": budget}
    options = {"max_tokens": token_limit, "temperature": 0, "enable_thinking": False}
    # What we asked the SDK for, kept separately from what the gateway returned.
    request = {**options, "response_format": None}
    recommendation = "PROMOTE" if passed else "KEEP"
    if r31_enabled and not passed and rollback["eligible"]:
        recommendation = "ROLLBACK"
    selection_intro = "请选择有证据支持的动作。只回复以下一个 JSON 对象，无需解释。\n"
    selection_evidence = evidence
    if trial2 and arm is not None:
        selection_intro = (
            "规则已完成训练与风险判定。复核规则建议，只有公开证据显示遗漏风险时才偏离。"
            "请确认最终动作。只回复一个 JSON 对象，无需解释。\n"
        )
        # Keep the model request short. The full scored evidence remains in the journal.
        selection_evidence = {key: evidence[key] for key in (
            "dataset", "round", "primary_metric", "recent_round_outcomes",
            "local_public_parent", "host_public_candidate", "deterministic_guard_passed",
            "candidate_guard_reason", "rollback")}
        selection_evidence["rule_recommendation"] = recommendation
        if layered_risk is not None:
            selection_evidence["risk_review"] = {
                "decision": layered_risk["decision"],
                "failed_checks": (layered_risk.get("layer3_performance") or {}).get("failed", []),
                "tradeoff": (layered_risk.get("bearing_rmse_tradeoff") or layered_risk.get("r19_recall_tradeoff")
                             or (layered_risk.get("layer3_performance") or {}).get("mae_tradeoff")),
            }
            if device_guard is not None:
                selection_evidence["risk_review"]["device_status"] = device_guard.get("status")
    if r31_enabled:
        diagnostic = {**metric_diagnostics, "parsed_action": recommendation,
                      "parse_error": None, "selection_origin": "deterministic_r31_gate"}
        selection_call_ids = r31_run["call_ids"]
        request = None
    else:
        try:
            receipt = observed_call(
                rnd, "model_selection", rnd.model, [{"role": "user", "content": (
                    selection_intro + " 或 ".join(options_text) + "\n"
                    + json.dumps(selection_evidence, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                )}], **options)
        except HarnessError as exc:
            # Without a valid call ID the SDK cannot legally complete the round.
            log_event("decision_model_rpc_failed", rnd, **identity, error=exc.code,
                      **model_settings, **metric_diagnostics, sdk_requested=request,
                      max_output_tokens_requested=token_limit,
                      fallback_reason="model_receipt_unavailable")
            raise
        diagnostic = {**model_settings, **receipt_diagnostic(receipt, token_limit, request=request),
                      **metric_diagnostics}
        selection_call_ids = [receipt.call_id]
        limit = getattr(rnd, "wall_seconds", None)
        enough_time = type(limit) not in (int, float) or limit <= 0 or limit - (time.monotonic() - started) >= 10
        if trial2 and arm is not None and passed and diagnostic["parsed_action"] is None and enough_time:
            first_reply = {key: diagnostic[key] for key in ("model_call_id", "parse_error", "finish_reason")}
            # Only a returned receipt can lead here. RPC errors propagate without a replay.
            retry_evidence = {key: evidence[key] for key in (
                "dataset", "round", "primary_metric", "local_public_parent",
                "host_public_candidate", "deterministic_guard_passed")}
            retry_evidence["rule_recommendation"] = recommendation
            retry = observed_call(rnd, "model_selection_retry", rnd.model, [{"role": "user", "content": (
                '上次回复不完整或无法解析。候选已通过守卫。只回复 {"action":"PROMOTE"}'
                ' 或 {"action":"KEEP"}，无需解释。\n'
                + json.dumps(retry_evidence, ensure_ascii=False, separators=(",", ":"))
            )}], **options)
            selection_call_ids.append(retry.call_id)
            decision = receipt_diagnostic(retry, token_limit, request=request)
            if decision["parsed_action"] not in (None, "PROMOTE", "KEEP"):
                decision.update(parsed_action=None, parse_error="retry_action_not_offered")
            diagnostic = {**model_settings, **decision, **metric_diagnostics,
                          "first_selection_reply": first_reply}
    action = diagnostic["parsed_action"]
    selected_id, fallback = parent_id, None
    if r31_enabled:
        selected_id = {"KEEP": parent_id, "PROMOTE": candidate_id,
                       "ROLLBACK": rollback.get("artifact_id")}[action]
        reason = f"R31 deterministic decision: {action}"
    elif action == "PROMOTE" and passed:
        selected_id = candidate_id
        reason = "候选通过平台公开验证配对守卫，训练师建议采用候选。"
    elif action == "ROLLBACK" and rollback["eligible"]:
        selected_id = rollback["artifact_id"]
        reason = "前任产物已核对摘要并通过当前公开验证配对守卫，训练师建议回滚。"
    elif action == "KEEP":
        reason = "训练师建议保留平台父模型。"
    else:
        fallback = {"PROMOTE": gate_reason, "ROLLBACK": rollback["reason"]}.get(action, "invalid_model_reply")
        reason = "守卫拒绝训练师提议，保留平台父模型。" if action else "训练师回复无有效动作，保留平台父模型。"
        reason += f" [{diagnostic['parse_error'] or fallback}]"
    if strategy is not None:
        reason = training_reason(strategy) + "。" + reason
    selected = lineage.selected_lineage(
        selected_id=selected_id, parent_id=parent_id, parent_identity=parent_block,
        candidate_id=candidate_id, candidate_identity=candidate_block, rollback=rollback,
    )
    expected_next = lineage.expected_next_parent_block(selected)
    lineage_block = {"format": lineage.FORMAT, "parent": parent_block, "candidate": candidate_block,
                     "selected": selected, "expected_next_parent": expected_next,
                     "inheritance": inheritance,
                     "continuation": {"passed": continued, "reason": continuation_reason,
                                      "initial_steps": report["initial_steps"],
                                      "final_steps": report["final_steps"]}}
    record = state / f"{dataset}-r{rnd.round_index:02d}"
    record.mkdir()
    (output / "training.json").replace(record / "training.json")
    (output / "history.jsonl").replace(record / "history.jsonl")
    selection = {**identity, **diagnostic, "selected_artifact_id": selected_id,
                 "fallback_reason": fallback, "rule_recommended_action": recommendation,
                 "model_rule_disagreement": action is not None and action != recommendation}
    strategy_record = {}
    if strategy is not None:
        if selected_id == candidate_id:
            snapshot.update(selected_checkpoint_sha256=candidate_sha, selected_metrics=after)
        elif selected_id == rollback.get("artifact_id"):
            snapshot.update(selected_checkpoint_sha256=rollback["checkpoint_sha256"],
                            selected_metrics=rollback["local_public_metrics"])
        strategy_record = {"training_decision": strategy, "drift_snapshot": snapshot}
    observed_snapshot = observed_drift.get("observed_drift_snapshot")
    if observed_snapshot is not None:
        if selected_id == candidate_id:
            observed_snapshot.update(selected_checkpoint_sha256=candidate_sha, selected_metrics=after)
        elif selected_id == rollback.get("artifact_id"):
            observed_snapshot.update(selected_checkpoint_sha256=rollback["checkpoint_sha256"],
                                     selected_metrics=rollback["local_public_metrics"])
    decision_policy = {**policy, "decision_request": request}
    if r27_record is not None:
        config["r27_decision"] = {key: r27_record.get(key) for key in
                                  ("plan", "attached", "weight", "family", "reason")}
    decision_record = {**evidence, **config, **selection, **strategy_record, **observed_drift,
                       "recommendation": action or "INVALID", "used_history_ids": history_ids,
                       "reason": reason, "policy": decision_policy, "lineage": lineage_block}
    if "history" in evidence:
        # The candidate/finish configuration carries only the bounded summary;
        # decision.json keeps the full merge/training/pool evidence block.
        decision_record["history"] = evidence["history"]
    if r31_enabled:
        r31_run["summary"]["host_scored_slot"] = picked["slot"]
        decision_record["r31_experiment"] = r31_run["summary"]
        shutil.copyfile(r31_run["path"], record / "r31-planning.json")
        shutil.copyfile(r31_run["path"].with_name("r31-evidence.json"), record / "r31-evidence.json")
    if recipe_evidence is not None:
        # Full frozen-recipe evidence stays in the per-round record; the bounded
        # summary above is what travels in the finish configuration.
        decision_record["recipe_evidence"] = recipe_evidence
    log_event("decision_prepared", rnd, **selection)
    finish_config = {**config, "policy": decision_policy,
                     "lineage": compact_lineage(lineage_block),
                     "decision_diagnostic": {
                         **diagnostic, "candidate_guard_reason": gate_reason,
                         "candidate_guard_reason_raw": candidate_guard_reason,
                         "fallback_reason": fallback}}
    if observed_drift:
        finish_config["observed_drift"] = observed_drift["observed_drift"]
    call_ids = selection_call_ids
    if strategy is not None:
        finish_config["training_decision"] = strategy
        call_ids.insert(0, strategy["receipt"]["model_call_id"])
    if layered_risk is not None:
        finish_config["gas_key_class_risk" if dataset == "A" else "regression_layer_risk"] = layered_risk
    if plan is not None:
        finish_config[history_guard.COMMIT_KEY] = history_guard.commitment(
            plan, rnd, selected_parent=expected_next,
            previous_parent=lineage.compact_identity(parent_block), candidate_id=candidate_id,
            outcome={"action": "TRAIN", "guard_passed": passed,
                     "public_parent": before, "public_candidate": after}, snapshot=snapshot)
        _check_guarded_state(rnd, state, history_evidence)
    aux_declaration = write_aux_declaration(state, dataset, report)
    finish_config["aux"] = aux_declaration
    changed_before_selection = changed
    changed = changed + "；" + aux_change_note(aux_declaration)
    if b_calibration is not None and b_calibration.get("applied"):
        changed = changed + "；B checkpoint 原生校准 scale=0.995（无额外训练步，父链主模型不变）"
    selection_action = ("PROMOTE" if selected_id == candidate_id else
                        "KEEP" if selected_id == parent_id else "ROLLBACK")
    changed += f" 最终动作 {selection_action}，拟选产物 {selected_id}。{reason}"
    if gate_reason:
        changed += f" 候选门控 {gate_reason}。"
    decision_record["experiment"] = {
        "hypothesis": hypothesis, "candidate_change_summary": changed_before_selection,
        "change_summary": changed, "training_action": "TRAIN", "selection_action": selection_action,
        "resources": {"wall_seconds": time.monotonic() - started,
                      "process_cpu_seconds": time.process_time() - cpu_started,
                      "selection_output_tokens": diagnostic.get("output_tokens"),
                      "analysis_output_tokens": (((strategy or {}).get("receipt") or {}).get("output_tokens"))},
    }
    write_json(record / "decision.json", decision_record)
    if plan is not None:
        _check_guarded_state(rnd, state, history_evidence)
    observed_call(rnd, "state_upload", rnd.save_state, state)
    finish_round(rnd, selected=selected, hypothesis=hypothesis, change_summary=changed,
                 reason=reason, configuration=finish_config, seed=report["seed"],
                 history_ids=history_ids, model_call_ids=call_ids,
                 expected_next_parent=expected_next, training_action=action or "INVALID",
                 extra=identity)


@lru_cache(maxsize=1)
def load_prediction_model(path):
    return r27_aux.load_checkpoint_predictor(path)


def _log_aux_once(meta):
    """Log the first occurrence of each aux fallback reason to stderr only."""
    reason = str(meta.get("reason"))
    if reason in _AUX_LOGGED:
        return
    _AUX_LOGGED.add(reason)
    try:
        print(json.dumps({"event": "predict_aux_fallback", "reason": reason,
                          "detail": meta.get("detail"), "dataset": meta.get("dataset"),
                          "mode": meta.get("mode")}, ensure_ascii=True, allow_nan=False),
              file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


_PREDICT_OBSERVATION = {}


def prediction_summary():
    if _PREDICT_OBSERVATION:
        row = dict(_PREDICT_OBSERVATION)
        row["worker_wall_seconds"] = round(time.monotonic() - row.pop("first_sample_at"), 6)
        row["processing_wall_seconds"] = round(row["processing_wall_seconds"], 6)
        print(json.dumps({"event": "prediction_worker_summary", **row, "resources": worker_resources()}),
              file=sys.stderr, flush=True)


def predict(sample, model_dir):
    if not observations_enabled():
        return predict_sample(sample, model_dir)
    started = time.monotonic()
    if not _PREDICT_OBSERVATION:
        _PREDICT_OBSERVATION.update(dataset=sample.dataset_key, artifact_id=getattr(sample, "artifact_id", None),
                                    rows=0, first_sample_at=started, processing_wall_seconds=0.)
        atexit.register(prediction_summary)
    output = predict_sample(sample, model_dir)
    _PREDICT_OBSERVATION["rows"] += 1
    _PREDICT_OBSERVATION["processing_wall_seconds"] += time.monotonic() - started
    return output


def predict_sample(sample, model_dir):
    mount = Path(model_dir).resolve()
    raw = os.environ.get("CONTEST_ARTIFACT_PATH")
    if not raw:
        raise ValueError("CONTEST_ARTIFACT_PATH is required")
    path = Path(raw)
    if not path.is_absolute():
        path = mount / path
    path = path.resolve()
    if not path.is_relative_to(mount) or not path.is_file():
        raise ValueError("prediction checkpoint must be in the selected model mount")
    model = load_prediction_model(path)
    if model.meta["task"] != sample.task or (
            sample.dataset_key is not None and sample.dataset_key != model.meta.get("profile")):
        raise ValueError("prediction task or dataset differs from checkpoint")
    outputs = baseline_prediction(model, sample.inputs)["outputs"]
    dataset = model.meta.get("profile") or sample.dataset_key
    # Artifact-backed B/C auxiliaries have already contributed to the prediction.
    # The independent legacy slot has no work when its mode is off.
    if aux_models.aux_mode()[0] != "off":
        try:
            paths, values = flatten(sample.inputs)
            outputs, aux_meta = aux_models.fuse(
                dataset=dataset, task=sample.task, feature_paths=paths,
                raw_values=values, model_classes=model.meta.get("classes") or [],
                mlp_outputs=outputs)
            if not aux_meta.get("applied") and aux_meta.get("reason") not in (None, "dataset_not_enabled"):
                _log_aux_once(aux_meta)
        except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
            # The aux slot must never break the formal prediction contract.
            _log_aux_once({"reason": "aux_slot_exception", "detail": str(exc)[:200],
                           "dataset": dataset})
    if sample.task == "classification":
        scores = [row["score"] for row in outputs]
        top = max(range(len(scores)), key=scores.__getitem__)
        if scores.count(scores[top]) > 1:
            outputs[top]["score"] = math.nextafter(scores[top], 1.0)
    return outputs
