"""Deterministic lineage evidence for the official workspace-v2 round chain.

Every helper here is a pure function over already-available facts:

* local checkpoint bytes (sha256) computed by the caller or ``sha256_bytes``,
* a loaded ``baselines.model.Model`` (weights, Adam moments, scaler, cumulative
  steps),
* decision records that this submission wrote in an earlier round.

No network, no model calls and no writes happen here. Host declarations are
never turned into evidence: an artifact id is recorded for traceability but it
is the file digest / optimizer digest / step count that decides whether the
parent of this round is the artifact the previous round says it selected.

Status vocabulary (shared by ``verify_inheritance`` and ``verify_predecessor``):

* MATCH / MISMATCH_SHA / MISMATCH_STEPS / MISMATCH_OPTIMIZER -- a comparison
  was possible and the recorded identity agrees (MATCH) or contradicts
  (MISMATCH_*) the observed local state.
* UNVERIFIED_NO_PRIOR_RECORD -- no earlier decision record exists at all, so
  nothing can be claimed.
* UNVERIFIED_RECORD_INCOMPLETE -- a record exists but the identity fields
  needed for the comparison are absent (legacy format, aborted round, ...).

Only ``status == "MATCH"`` plus ``optimizer_verified``/``steps_verified`` booleans
short of a full claim are machine-checkable; an unknown identity must never be
reported as MATCH.

``optimizer_sha256`` covers the Adam first/second moments, current parameters,
the normalization statistics and the cumulative step counter, encoded in a
deterministic byte order. It therefore proves that a checkpoint continues the
optimizer state instead of only copying weights.
"""
from pathlib import Path
import hashlib
import json
import re

import numpy as np

FORMAT = "zhixun.platform-sdk.lineage/1"

MATCH = "MATCH"
MISMATCH_SHA = "MISMATCH_SHA"
MISMATCH_STEPS = "MISMATCH_STEPS"
MISMATCH_OPTIMIZER = "MISMATCH_OPTIMIZER"
UNVERIFIED_NO_PRIOR_RECORD = "UNVERIFIED_NO_PRIOR_RECORD"
UNVERIFIED_RECORD_INCOMPLETE = "UNVERIFIED_RECORD_INCOMPLETE"

MISMATCH_STATUSES = frozenset((MISMATCH_SHA, MISMATCH_STEPS, MISMATCH_OPTIMIZER))
UNVERIFIED_STATUSES = frozenset((UNVERIFIED_NO_PRIOR_RECORD, UNVERIFIED_RECORD_INCOMPLETE))
KNOWN_STATUSES = frozenset((MATCH, *MISMATCH_STATUSES, *UNVERIFIED_STATUSES))

IDENTITY_KEYS = ("artifact_id", "checkpoint_sha256", "steps", "optimizer_sha256")
_HEX = set("0123456789abcdef")


def sha256_bytes(raw):
    """Bare lowercase hex sha256 of bytes; never carries the ``sha256:`` prefix."""
    if not isinstance(raw, (bytes, bytearray, memoryview)):
        raise TypeError("sha256_bytes expects bytes")
    return hashlib.sha256(bytes(raw)).hexdigest()


def bare_sha256(value):
    """Normalize a declared digest to bare hex, or ``None`` when malformed."""
    if not isinstance(value, str):
        return None
    text = value[7:] if value.startswith("sha256:") else value
    text = text.lower()
    if len(text) != 64 or not set(text) <= _HEX:
        return None
    return text


def model_identity(model):
    """Structural identity of a loaded Model; excludes weights/optimizer state."""
    meta = model.meta
    paths = meta.get("paths")
    return {
        "task": meta.get("task"),
        "profile": meta.get("profile"),
        "steps": meta.get("steps"),
        "epochs": meta.get("epochs"),
        "hidden": meta.get("hidden"),
        "seed": meta.get("seed"),
        "parameter_count": meta.get("parameter_count"),
        "classes": list(meta.get("classes") or []),
        "feature_schema_sha256": sha256_bytes(
            json.dumps(paths, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        ),
    }


def _update_array(digest, group, name, value):
    array = np.ascontiguousarray(np.asarray(value, dtype="<f8"))
    digest.update(group.encode("ascii"))
    digest.update(b"\x00")
    digest.update(name.encode("ascii"))
    digest.update(b"\x00")
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(repr(array.shape).encode("ascii"))
    digest.update(array.tobytes())


def optimizer_sha256(model):
    """Deterministic digest of Adam state + parameters + scaler + total steps."""
    steps = model.meta.get("steps")
    if type(steps) is not int or steps < 0:
        raise ValueError("model has no valid cumulative step counter")
    digest = hashlib.sha256()
    digest.update(b"zhixun.platform-sdk.optimizer/1\x00")
    digest.update(int(steps).to_bytes(8, "big", signed=False))
    for group in ("params", "first", "second"):
        mapping = getattr(model, group)
        for name in sorted(mapping):
            _update_array(digest, group, name, mapping[name])
    for name in ("mean", "scale"):
        _update_array(digest, "scaling", name, getattr(model, name))
    return digest.hexdigest()


def continuation_check(report, parent_sha, candidate_sha):
    """Validate that ``report`` describes a real one-round continuation.

    Returns ``(passed, reason)`` where ``reason`` is None on success and one of
    ``parent_digest_mismatch`` / ``candidate_digest_mismatch`` /
    ``steps_not_increasing`` / ``candidate_equals_parent`` otherwise. The order
    matches the historical four explicit checks in ``contest_submission``.
    """
    parent_expected = bare_sha256(parent_sha)
    candidate_expected = bare_sha256(candidate_sha)
    if not isinstance(report, dict):
        return False, "parent_digest_mismatch"
    report_parent = bare_sha256(report.get("parent_checkpoint_sha256"))
    report_candidate = bare_sha256(report.get("checkpoint_sha256"))
    if parent_expected is None or report_parent != parent_expected:
        return False, "parent_digest_mismatch"
    if candidate_expected is None or report_candidate != candidate_expected:
        return False, "candidate_digest_mismatch"
    initial = report.get("initial_steps")
    final = report.get("final_steps")
    if type(initial) is not int or type(final) is not int or final <= initial:
        return False, "steps_not_increasing"
    if candidate_expected == parent_expected:
        return False, "candidate_equals_parent"
    return True, None


def prior_decisions(state_dir, dataset, round_index):
    """Read this submission's own decision records for rounds before ``round_index``."""
    if not isinstance(dataset, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,16}", dataset):
        raise ValueError("invalid dataset key")
    if type(round_index) is not int or round_index < 1:
        raise ValueError("invalid round index")
    root = Path(state_dir)
    pattern = re.compile(re.escape(dataset) + r"-r(\d{2,})$")
    records = []
    for path in root.glob(f"{dataset}-r*/decision.json"):
        matched = pattern.fullmatch(path.parent.name)
        if matched is None or not path.is_file() or path.is_symlink():
            continue
        number = int(matched[1])
        if number >= round_index:
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"decision record {path} is not an object")
        if "round" not in record:
            record = {**record, "round": number}
        records.append(record)
    records.sort(key=lambda record: record["round"])
    return records


def _normalize_identity(block):
    """Extract the machine-checkable identity fields or ``None`` when incomplete."""
    if not isinstance(block, dict):
        return None
    artifact_id = block.get("artifact_id")
    digest = bare_sha256(block.get("checkpoint_sha256"))
    steps = block.get("steps")
    if not isinstance(artifact_id, str) or not artifact_id or digest is None or type(steps) is not int:
        return None
    return {"artifact_id": artifact_id, "checkpoint_sha256": digest, "steps": steps,
            "optimizer_sha256": bare_sha256(block.get("optimizer_sha256"))}


def expected_next_parent(record):
    """Return the next-round parent identity recorded in one decision record.

    New records store it under ``lineage.expected_next_parent``. Legacy records
    (written before this module existed) are mapped from
    ``selected_artifact_id`` / ``checkpoint_sha256`` / ``final_steps`` /
    ``parent_artifact_id`` / ``parent_checkpoint_sha256`` / ``initial_steps``
    without inventing an optimizer digest. Anything not fully derivable returns
    ``{}`` so the caller can report ``UNVERIFIED_RECORD_INCOMPLETE``.
    """
    if not isinstance(record, dict):
        return {}
    block = record.get("lineage")
    if isinstance(block, dict):
        normalized = _normalize_identity(block.get("expected_next_parent"))
        if normalized is not None:
            return normalized
    selected = record.get("selected_artifact_id")
    candidate = record.get("candidate_artifact_id")
    if not isinstance(selected, str) or not selected:
        return {}
    if candidate is not None and selected == candidate:
        digest = bare_sha256(record.get("checkpoint_sha256"))
        steps = record.get("final_steps")
    else:
        digest = bare_sha256(record.get("parent_checkpoint_sha256"))
        steps = record.get("initial_steps")
    if digest is None or type(steps) is not int:
        return {}
    return {"artifact_id": selected, "checkpoint_sha256": digest, "steps": steps,
            "optimizer_sha256": None}


def _comparison(expected, observed):
    """Compare recorded identity to observed local identity -> (status, reason)."""
    if expected["checkpoint_sha256"] != observed["checkpoint_sha256"]:
        return MISMATCH_SHA, "checkpoint_sha256_differs_from_recorded_identity"
    if expected["steps"] != observed["steps"]:
        return MISMATCH_STEPS, "steps_differ_from_recorded_identity"
    if expected["optimizer_sha256"] is not None:
        if expected["optimizer_sha256"] != observed["optimizer_sha256"]:
            return MISMATCH_OPTIMIZER, "optimizer_sha256_differs_from_recorded_identity"
        return MATCH, None
    # Legacy record: no optimizer digest was stored, so it cannot be claimed.
    return MATCH, "optimizer_digest_not_recorded"


def verify_inheritance(prior_records, *, parent_artifact_id, parent_sha, parent_steps,
                       parent_optimizer_sha256):
    """Check that this round's actual parent is the previous round's selection.

    The truth source is the local file digest / loaded steps / optimizer digest.
    ``artifact_id`` is recorded only; a renamed host artifact does not by itself
    veto inheritance, but a contradicting identity does.
    """
    observed = {"artifact_id": parent_artifact_id,
                "checkpoint_sha256": bare_sha256(parent_sha),
                "steps": parent_steps,
                "optimizer_sha256": bare_sha256(parent_optimizer_sha256)}
    result = {"format": FORMAT, "expected": {}, "observed": observed,
              "prior_round": None, "artifact_id_matches": None,
              "optimizer_verified": False}
    records = [record for record in (prior_records or []) if isinstance(record, dict)]
    if not records:
        return {**result, "status": UNVERIFIED_NO_PRIOR_RECORD,
                "reason": "no_prior_decision_record"}
    record = records[-1]
    expected = expected_next_parent(record)
    result.update(prior_round=record.get("round"), expected=expected)
    if not expected:
        return {**result, "status": UNVERIFIED_RECORD_INCOMPLETE,
                "reason": "prior_expected_next_parent_incomplete"}
    result["artifact_id_matches"] = expected["artifact_id"] == parent_artifact_id
    if observed["checkpoint_sha256"] is None or parent_steps is None:
        return {**result, "status": UNVERIFIED_RECORD_INCOMPLETE,
                "reason": "observed_parent_identity_incomplete"}
    status, reason = _comparison(expected, observed)
    return {**result, "status": status, "reason": reason,
            "optimizer_verified": status == MATCH and expected["optimizer_sha256"] is not None}


def expected_predecessor(promotion_record):
    """Original-parent identity recorded when the current parent was promoted."""
    if not isinstance(promotion_record, dict) or not promotion_record:
        return {}
    block = promotion_record.get("lineage")
    if isinstance(block, dict):
        normalized = _normalize_identity(block.get("parent"))
        if normalized is not None:
            return normalized
    # Legacy records only carry the promoted round's parent declaration.
    artifact_id = promotion_record.get("parent_artifact_id")
    digest = bare_sha256(promotion_record.get("parent_checkpoint_sha256"))
    steps = promotion_record.get("initial_steps")
    if not isinstance(artifact_id, str) or not artifact_id or digest is None or type(steps) is not int:
        return {}
    return {"artifact_id": artifact_id, "checkpoint_sha256": digest, "steps": steps,
            "optimizer_sha256": None}


def verify_predecessor(restored_model, promotion_record, *, artifact_id=None,
                       checkpoint_sha256=None):
    """Check a restored rollback predecessor against the recorded original parent.

    ``restored_model`` is the Model loaded from the restored checkpoint. The
    checkpoint file digest must be supplied by the caller (it already verified
    the host artifact digest before loading), otherwise that part stays
    unverified instead of being assumed.
    """
    observed = {"artifact_id": artifact_id,
                "checkpoint_sha256": bare_sha256(checkpoint_sha256),
                "steps": restored_model.meta.get("steps"),
                "optimizer_sha256": optimizer_sha256(restored_model)}
    result = {"format": FORMAT, "expected": {}, "observed": observed,
              "prior_round": (promotion_record or {}).get("round")
              if isinstance(promotion_record, dict) else None,
              "artifact_id_matches": None, "optimizer_verified": False}
    expected = expected_predecessor(promotion_record)
    if not expected:
        status = (UNVERIFIED_NO_PRIOR_RECORD if not promotion_record
                  else UNVERIFIED_RECORD_INCOMPLETE)
        return {**result, "status": status,
                "reason": ("no_promotion_record" if not promotion_record
                           else "promotion_record_identity_incomplete")}
    result["expected"] = expected
    result["artifact_id_matches"] = (None if artifact_id is None
                                     else expected["artifact_id"] == artifact_id)
    if observed["checkpoint_sha256"] is None:
        return {**result, "status": UNVERIFIED_RECORD_INCOMPLETE,
                "reason": "observed_checkpoint_sha256_missing"}
    if type(observed["steps"]) is not int:
        return {**result, "status": UNVERIFIED_RECORD_INCOMPLETE,
                "reason": "observed_steps_missing"}
    status, reason = _comparison(expected, observed)
    return {**result, "status": status, "reason": reason,
            "optimizer_verified": status == MATCH and expected["optimizer_sha256"] is not None}


def _selection_identity(block):
    if not isinstance(block, dict):
        return {}
    return {"artifact_id": block.get("artifact_id"),
            "checkpoint_sha256": bare_sha256(block.get("checkpoint_sha256")),
            "steps": block.get("steps") if type(block.get("steps")) is int else None,
            "optimizer_sha256": bare_sha256(block.get("optimizer_sha256"))}


def selected_lineage(*, selected_id, parent_id, parent_identity, candidate_id,
                     candidate_identity, rollback):
    """Resolve which artifact this round actually selects and with which identity."""
    rollback_block = _selection_identity(rollback)
    parent_block = _selection_identity(parent_identity)
    candidate_block = _selection_identity(candidate_identity)
    if rollback_block.get("artifact_id") and selected_id == rollback_block["artifact_id"]:
        source, block = "rollback", rollback_block
    elif candidate_id is not None and selected_id == candidate_id:
        source, block = "candidate", candidate_block
    elif selected_id == parent_id:
        source, block = "parent", parent_block
    else:
        raise ValueError("selected artifact is neither parent, candidate nor rollback target")
    return {"selected_artifact_id": selected_id,
            "selected_checkpoint_sha256": block.get("checkpoint_sha256"),
            "selected_steps": block.get("steps"),
            "selected_optimizer_sha256": block.get("optimizer_sha256"),
            "source": source}


def expected_next_parent_block(selected):
    """Next-round parent identity block written to decision.json and finish config."""
    if not isinstance(selected, dict):
        raise ValueError("selected lineage record required")
    return {"artifact_id": selected.get("selected_artifact_id"),
            "checkpoint_sha256": selected.get("selected_checkpoint_sha256"),
            "steps": selected.get("selected_steps"),
            "optimizer_sha256": selected.get("selected_optimizer_sha256")}


def compact_identity(block):
    """Drop auxiliary keys so a finish configuration keeps its size bounded."""
    if not isinstance(block, dict):
        return None
    return {key: block.get(key) for key in IDENTITY_KEYS}


def inheritance_summary(result):
    """Small, size-bounded view of a verification result for stderr/config."""
    if not isinstance(result, dict):
        return {}
    return {"status": result.get("status"), "reason": result.get("reason"),
            "prior_round": result.get("prior_round"),
            "artifact_id_matches": result.get("artifact_id_matches"),
            "expected": compact_identity(result.get("expected")),
            "observed": compact_identity(result.get("observed"))}
