"""Cross-round history replay pool for the formal dataset-A classification path.

The official platform hands every round its own ``/data/train.jsonl`` public
projection and a read-only state mount that the submission may rewrite through
``rnd.save_state``.  The round-2 contract audit confirmed that (a) a round may
legally FIT its own train projection, (b) earlier *platform-delivered* train
rows approved for this campaign may be replayed, but only when their source
round is not in the future, and (c) validation/test rows must never be pooled.

This module is the pure, deterministic representation behind that replay:

* :class:`HistoryPool` -- ``x float64 (n, features)``, ``y int64 (n,)``,
  ``ids`` (string array), ``row_sha256`` (content digest per row) and
  ``source_round`` (the round that first delivered the row).
* :func:`pool_config` -- validates the frozen ``history_replay`` block of a
  profile config (dataset A only).
* :func:`merge_pool` -- dedupe / eligibility / capacity merge of the previous
  pool with this round's train rows; returns ``(new_pool, record)``.
* :func:`save_pool` / :func:`load_pool` -- atomic, byte-verified persistence to
  ``<directory>/gas_history/{pool.npz,manifest.json}``.
* :func:`pool_evidence` -- bounded summary for ``decision.json`` and the round
  ``finish`` configuration.

Determinism rules (no timestamps anywhere):

* pool order is canonical: the previous pool keeps its order first and only the
  new surviving rows of the current round are appended in current file order
  (round ``N`` = ``[init_fit..., event1..., ..., eventN...]``); the frozen
  boundary-hard resample reads FIT-pool order, so this is replay semantics.
* ``row_sha256`` = sha256 of the canonical JSON ``[int(label), [float.hex(v)...
  ]]``; ``float.hex`` is exact, locale-independent and stable across loads.
* capacity order = ``sha256(salt + "|" + sample_id)`` ascending, tie-broken by
  ``(source_round, id)``; per-class cap first, then the global sample cap, then
  the serialized byte cap.  The caps are *our own safety limits*, not research
  semantics: ``per_class_cap=3000`` / ``max_samples=8000`` /
  ``max_state_bytes=16 MiB`` do not prune the frozen R6 replay pool (5593 rows,
  largest class 1492, npz ~5 MB).  Real host ``rnd.limits`` byte-cap field names
  are still UNKNOWN; the SDK's own 64 MiB / 64 file limits are always enforced.
* ``pool.npz`` is written by this module (fixed ZIP entry timestamps) instead of
  ``np.savez_compressed`` so the npz digest is reproducible; ``np.load`` reads it
  normally.
* ``pool_fingerprint`` = sha256 over ``[id, row_sha256, source_round]`` of every
  row in pool order; the manifest pins it together with ``npz_sha256``.

Eligibility (never relaxed):

* current-round ``/data/train`` rows are FIT from this round (``source_round ==
  round_index``);
* historical rows replay only when ``1 <= source_round <= round_index``;
* validation/test rows are never passed in -- the caller hands only train rows
  and the frozen config records ``scope = public_train_only``.

Nothing here reads validation/test labels, wall-clock time, the research tree or
any local experiment file.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

FORMAT = "contest.gas-history.v1"
HISTORY_DIR = "gas_history"
POOL_NAME = "pool.npz"
MANIFEST_NAME = "manifest.json"
ARRAY_KEYS = ("x", "y", "ids", "row_sha256", "source_round")
DEFAULT_SALT = "zxe-sdk-history-20261118"
DEFAULT_MAX_SAMPLES = 8000
# Safety cap only (not research semantics): the frozen R6 replay pool reaches
# 5593 rows / 1492 rows in the largest class, so 400 would silently prune it.
DEFAULT_PER_CLASS_CAP = 3000
DEFAULT_MAX_STATE_BYTES = 16 * 1024 * 1024
ROW_ORDER = "history_pool_order_then_new_current_rows_in_file_order"
ELIGIBILITY_RULE = (
    "current_round_train_fit;history_replay_only_if_source_round<=round_index;"
    "validation_and_test_rows_never_enter_the_pool")
CAPACITY_ORDER = (
    "sha256(salt + '|' + sample_id) ascending (tie: source_round, id); "
    "per_class_cap, then max_samples, then max_state_bytes")
CAPS_NOTE = (
    "caps are this SDK's own safety limits, not research semantics: "
    "per_class_cap=3000/max_samples=8000/max_state_bytes=16MiB do not prune the "
    "frozen R6 replay pool (5593 rows, largest class 1492, npz about 5MB); the "
    "real host rnd.limits byte-cap field names are still UNKNOWN")
CAUSAL_NOTE = (
    "the pool only contains platform-delivered /data/train rows from approved "
    "earlier rounds of this campaign; no validation/test labels, no future "
    "labels and no local research files are read")
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)


# ---------------------------------------------------------------------------
# canonical helpers (no timestamps, no host paths)
# ---------------------------------------------------------------------------

def canonical_json(value):
    """Sort-keyed compact JSON used for every digest in this module."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))


def _sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prefixed(digest):
    return "sha256:" + digest


def _bare(value):
    text = str(value or "")
    return text[7:] if text.startswith("sha256:") else text


def _bounded(value, limit):
    text = value if isinstance(value, str) else str(value)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def _require_finite_int(value, message, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(message)
    return value


def row_digest(label, values):
    """Content digest of one row: exact label + exact float64 feature values."""
    encoded = [int(label), [float(value).hex() for value in values]]
    return _sha256_text(canonical_json(encoded))


def _class_counts(labels):
    """Class counts keyed by the 1-based SDK class number (gas convention)."""
    counts = {}
    for label in np.asarray(labels, dtype=np.int64).tolist():
        key = str(int(label) + 1)
        counts[key] = counts.get(key, 0) + 1
    return {key: counts[key] for key in sorted(counts, key=int)}


def _source_rounds(rounds):
    counts = {}
    for value in np.asarray(rounds, dtype=np.int64).tolist():
        key = str(int(value))
        counts[key] = counts.get(key, 0) + 1
    return {key: counts[key] for key in sorted(counts, key=int)}


def _pool_fingerprint(pool):
    rows = [[str(identifier), str(digest), int(source_round)]
            for identifier, digest, source_round in
            zip(pool.ids.tolist(), pool.row_sha256.tolist(),
                pool.source_round.tolist())]
    return _prefixed(_sha256_text(canonical_json(rows)))


def _feature_count(pool):
    return int(pool.x.shape[1])


# ---------------------------------------------------------------------------
# pool object
# ---------------------------------------------------------------------------

class HistoryPool:
    """Immutable-by-convention history pool.

    ``source`` / ``config`` / ``record`` carry provenance for reporting; they are
    not part of the byte identity (only the five arrays are serialized).
    """

    __slots__ = ("x", "y", "ids", "row_sha256", "source_round",
                 "source", "config", "record")

    def __init__(self, x, y, ids, row_sha256, source_round, *, source="unknown",
                 config=None, record=None):
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.int64)
        self.ids = np.asarray(list(ids), dtype=np.str_)
        self.row_sha256 = np.asarray(list(row_sha256), dtype=np.str_)
        self.source_round = np.asarray(source_round, dtype=np.int64)
        if self.ids.ndim != 1:
            self.ids = self.ids.reshape(-1)
        if self.row_sha256.ndim != 1:
            self.row_sha256 = self.row_sha256.reshape(-1)
        if self.source_round.ndim != 1:
            self.source_round = self.source_round.reshape(-1)
        self.source = source if isinstance(source, str) and source else "unknown"
        self.config = config
        self.record = record

    def __len__(self):
        return int(self.y.shape[0])

    def copy(self):
        return HistoryPool(self.x.copy(), self.y.copy(), self.ids.copy(),
                           self.row_sha256.copy(), self.source_round.copy(),
                           source=self.source,
                           config=(dict(self.config) if isinstance(self.config, dict) else None),
                           record=(json.loads(canonical_json(self.record))
                                   if isinstance(self.record, dict) else None))

    def ids_list(self):
        return [str(value) for value in self.ids.tolist()]


def empty_pool(feature_count=None, *, source="empty", config=None):
    """Empty pool; ``feature_count`` is adopted from the first merge when None."""
    width = 0 if feature_count is None else int(feature_count)
    return HistoryPool(np.zeros((0, width), dtype=np.float64),
                       np.zeros((0,), dtype=np.int64),
                       [], [], np.zeros((0,), dtype=np.int64),
                       source=source, config=config)


def validate_pool(pool, *, feature_count=None):
    """Structural validation shared by merge/save/load (raises ``ValueError``)."""
    if not isinstance(pool, HistoryPool):
        raise ValueError("history pool must be a HistoryPool")
    x, y = pool.x, pool.y
    ids, digests, rounds = pool.ids, pool.row_sha256, pool.source_round
    if x.ndim != 2 or x.dtype != np.dtype("float64"):
        raise ValueError("history pool features must be a float64 matrix")
    if feature_count is not None and x.shape[1] != int(feature_count):
        raise ValueError("history pool feature count mismatch")
    if not np.all(np.isfinite(x)):
        raise ValueError("history pool features must be finite")
    if y.ndim != 1 or y.dtype != np.dtype("int64"):
        raise ValueError("history pool labels must be int64")
    count = int(y.shape[0])
    if x.shape[0] != count or ids.ndim != 1 or ids.shape[0] != count \
            or digests.ndim != 1 or digests.shape[0] != count \
            or rounds.ndim != 1 or rounds.shape[0] != count:
        raise ValueError("history pool array lengths disagree")
    if count < 0:
        raise ValueError("history pool row count is negative")
    identifier_list = pool.ids_list()
    if any(not identifier for identifier in identifier_list):
        raise ValueError("history pool sample IDs must be nonempty")
    if len(set(identifier_list)) != len(identifier_list):
        raise ValueError("history pool sample IDs must be unique")
    for label in y.tolist():
        if int(label) < 0:
            raise ValueError("history pool labels must be nonnegative")
    for digest in digests.tolist():
        text = str(digest)
        if len(text) != 64 or any(char not in "0123456789abcdef" for char in text):
            raise ValueError("history pool row digest must be bare sha256 hex")
    for value in rounds.tolist():
        if int(value) < 1:
            raise ValueError("history pool source_round must be >= 1")
    return pool


# ---------------------------------------------------------------------------
# frozen config
# ---------------------------------------------------------------------------

_RECORD_KEYS = ("format", "max_samples", "per_class_cap", "max_state_bytes",
                "salt", "scope", "eligibility", "dedupe", "causal_note",
                "capacity_order", "caps_note")


def pool_config(profile_config):
    """Validate the frozen ``history_replay`` block of a profile config.

    A missing/malformed block raises ``ValueError`` instead of silently using
    defaults: the frozen caps/salt are part of the replay contract.
    """
    if not isinstance(profile_config, dict):
        raise ValueError("profile config must be an object")
    block = profile_config.get("history_replay")
    if not isinstance(block, dict):
        raise ValueError("profile has no history_replay block")
    if block.get("format") != FORMAT:
        raise ValueError("unsupported history replay format")
    max_samples = _require_finite_int(block.get("max_samples"),
                                      "history max_samples must be a positive integer")
    if max_samples > 1_000_000:
        raise ValueError("history max_samples is too large")
    per_class_cap = _require_finite_int(block.get("per_class_cap"),
                                        "history per_class_cap must be a positive integer")
    if per_class_cap > max_samples:
        raise ValueError("history per_class_cap must not exceed max_samples")
    max_state_bytes = _require_finite_int(
        block.get("max_state_bytes"),
        "history max_state_bytes must be a positive integer")
    if not 1 <= max_state_bytes <= 128 * 1024 * 1024:
        raise ValueError("history max_state_bytes is outside 1..128 MiB")
    salt = block.get("salt")
    if not isinstance(salt, str) or not salt or len(salt) > 128:
        raise ValueError("history salt must be a nonempty bounded string")
    if block.get("scope") != "public_train_only":
        raise ValueError("history replay scope must be public_train_only")
    for key, fallback in (("eligibility", ELIGIBILITY_RULE),
                          ("dedupe", (
                              "by sample id first then row content sha256; same id "
                              "same content -> skip; same id different content -> "
                              "conservative skip + conflict keeping the history row; "
                              "different id same content -> skip + duplicate_content; "
                              "only surviving current rows are appended")),
                          ("causal_note", CAUSAL_NOTE),
                          ("capacity_order", CAPACITY_ORDER),
                          ("caps_note", CAPS_NOTE)):
        value = block.get(key, fallback)
        if not isinstance(value, str) or not value.strip() or len(value) > 2048:
            raise ValueError("history %s must be a bounded nonempty string" % key)
    config = {
        "format": FORMAT,
        "max_samples": max_samples,
        "per_class_cap": per_class_cap,
        "max_state_bytes": max_state_bytes,
        "salt": salt,
        "scope": "public_train_only",
        "eligibility": block.get("eligibility", ELIGIBILITY_RULE),
        "dedupe": block.get("dedupe", (
            "by sample id first then row content sha256; same id same content -> skip; "
            "same id different content -> conservative skip + conflict keeping the "
            "history row; different id same content -> skip + duplicate_content; "
            "only surviving current rows are appended")),
        "causal_note": block.get("causal_note", CAUSAL_NOTE),
        "capacity_order": block.get("capacity_order", CAPACITY_ORDER),
        "caps_note": block.get("caps_note", CAPS_NOTE),
    }
    return config


def _coerce_config(config):
    """Accept a validated pool config or a raw profile config."""
    if not isinstance(config, dict):
        raise ValueError("history config must be an object")
    if "history_replay" in config:
        return pool_config(config)
    if config.get("format") != FORMAT:
        raise ValueError("unsupported history replay format")
    missing = [key for key in _RECORD_KEYS if key not in config]
    if missing:
        raise ValueError("history config is missing fields: %s" % ",".join(missing))
    return pool_config({"history_replay": dict(config)})


def config_sha256(config):
    return _prefixed(_sha256_text(canonical_json(_coerce_config(config))))


# ---------------------------------------------------------------------------
# capacity order / serialization
# ---------------------------------------------------------------------------

def _id_key(salt, identifier, source_round):
    """Deterministic capacity priority: salted id hash, then round, then id."""
    return (_sha256_text(salt + "|" + str(identifier)), int(source_round), str(identifier))


def encode_pool(pool):
    """Deterministic ``pool.npz`` bytes (fixed ZIP timestamps, np.load readable)."""
    arrays = {"x": pool.x, "y": pool.y, "ids": pool.ids,
              "row_sha256": pool.row_sha256, "source_round": pool.source_round}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED,
                         allowZip64=True) as archive:
        for name in ARRAY_KEYS:
            payload = io.BytesIO()
            np.lib.format.write_array(payload, np.ascontiguousarray(arrays[name]),
                                      allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_DATE)
            info.external_attr = 0o600 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, payload.getvalue())
    return buffer.getvalue()


def _decode_pool(raw):
    if not isinstance(raw, (bytes, bytearray)) or not raw:
        raise ValueError("history pool.npz is empty")
    with np.load(io.BytesIO(bytes(raw)), allow_pickle=False) as arrays:
        if set(arrays.files) != set(ARRAY_KEYS):
            raise ValueError("history pool.npz has unexpected arrays")
        data = {name: arrays[name] for name in ARRAY_KEYS}
    pool = HistoryPool(data["x"], data["y"], data["ids"],
                       data["row_sha256"], data["source_round"])
    validate_pool(pool, feature_count=_feature_count(pool))
    return pool


def _plain_record(record):
    if record is None:
        return {"dedupe": {"added": 0, "duplicate_id": 0,
                           "duplicate_content": 0, "conflict": 0},
                "pruned": {"per_class": 0, "total": 0, "bytes": 0}}
    return record


def pool_manifest(pool, record=None, config=None):
    """Deterministic manifest for one serialized pool (no timestamps)."""
    validate_pool(pool)
    cfg = _coerce_config(config if config is not None else pool.config)
    record = _plain_record(record if record is not None else pool.record)
    raw = encode_pool(pool)
    return {
        "format": FORMAT,
        "row_order": ROW_ORDER,
        "npz_sha256": _prefixed(hashlib.sha256(raw).hexdigest()),
        "npz_bytes": int(len(raw)),
        "row_count": int(len(pool)),
        "feature_count": _feature_count(pool),
        "class_counts": _class_counts(pool.y),
        "source_rounds": _source_rounds(pool.source_round),
        "caps": {"max_samples": cfg["max_samples"],
                 "per_class_cap": cfg["per_class_cap"],
                 "max_state_bytes": cfg["max_state_bytes"]},
        "caps_note": cfg["caps_note"],
        "salt": cfg["salt"],
        "config_sha256": _prefixed(_sha256_text(canonical_json(cfg))),
        "config": cfg,
        "eligibility": cfg["eligibility"],
        "dedupe": dict(record.get("dedupe") or {}),
        "pruned": dict(record.get("pruned") or {}),
        "pool_fingerprint": _pool_fingerprint(pool),
    }


def render_manifest(manifest):
    return canonical_json(manifest) + "\n"


def manifest_digest(manifest):
    return _prefixed(_sha256_text(canonical_json(manifest)))


def pool_bytes(pool):
    return encode_pool(pool)


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------

def _current_rows(current_x, current_y, current_ids):
    x = np.asarray(current_x, dtype=np.float64)
    y = np.asarray(current_y, dtype=np.int64)
    identifiers = [str(value) for value in current_ids]
    if x.ndim != 2 or y.ndim != 1 or len(identifiers) != len(y) or x.shape[0] != len(y):
        raise ValueError("current train rows are inconsistent")
    if not np.all(np.isfinite(x)):
        raise ValueError("current train features must be finite")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("current train sample IDs must be unique")
    if any(not identifier for identifier in identifiers):
        raise ValueError("current train sample IDs must be nonempty")
    if len(y) == 0:
        raise ValueError("current train projection is empty")
    return x, y, identifiers


def _materialize(entries, feature_count):
    ordered = sorted(entries, key=lambda item: item["index"])
    if not ordered:
        return empty_pool(feature_count)
    return HistoryPool(
        np.asarray([item["x"] for item in ordered], dtype=np.float64),
        np.asarray([item["y"] for item in ordered], dtype=np.int64),
        [item["id"] for item in ordered],
        [item["digest"] for item in ordered],
        np.asarray([item["source_round"] for item in ordered], dtype=np.int64),
    )


def _capacity_entries(entries, cfg, feature_count):
    """Apply per-class, global-sample and state-byte caps, all deterministically.

    ``pruned`` counts are disjoint stages: ``per_class`` rows removed by the
    per-class cap, ``total`` extra rows removed by ``max_samples``, and
    ``bytes`` extra rows removed by the ``max_state_bytes`` cap.  The final
    serialization keeps the deterministic insertion order of the survivors.
    """
    per_class_removed = 0
    by_class = {}
    for entry in entries:
        by_class.setdefault(int(entry["y"]), []).append(entry)
    kept = set()
    for label in sorted(by_class):
        rows = sorted(by_class[label], key=lambda item: item["key"])
        for entry in rows[:cfg["per_class_cap"]]:
            kept.add(entry["index"])
        per_class_removed += max(0, len(rows) - cfg["per_class_cap"])
    ordered = sorted((entry for entry in entries if entry["index"] in kept),
                     key=lambda item: item["key"])
    global_pruned = max(0, len(ordered) - cfg["max_samples"])
    selected = ordered[:cfg["max_samples"]]
    if not selected and ordered:
        selected = ordered[:1]

    byte_pruned = 0
    while selected:
        candidate = _materialize(selected, feature_count)
        raw = encode_pool(candidate)
        if len(raw) <= cfg["max_state_bytes"]:
            break
        if len(selected) == 1:
            raise ValueError("history pool cannot fit max_state_bytes")
        # Deterministic geometric trim from the tail of the priority order.
        ratio = cfg["max_state_bytes"] / max(len(raw), 1)
        target = max(1, min(len(selected) - 1, int(len(selected) * ratio * 0.995)))
        drop = len(selected) - target
        byte_pruned += drop
        selected = selected[:target]
    final = _materialize(selected, feature_count)
    if len(encode_pool(final)) > cfg["max_state_bytes"]:
        raise ValueError("history pool cannot fit max_state_bytes")
    pruned = {
        "per_class": int(per_class_removed),
        "total": int(global_pruned),
        "bytes": int(byte_pruned),
    }
    return final, pruned


def merge_pool(pool, current_x, current_y, current_ids, *, round_index, config):
    """Merge this round's train rows into the history pool.

    Canonical pool order (frozen research-frontier semantics): the previous pool
    keeps its existing order first (oldest FIT rows first) and only this round's
    *new* rows are appended, in the current file order.  Round ``N`` is therefore
    stored/fitted as ``[init_fit..., event1..., ..., eventN...]``; the frozen
    boundary-hard resample depends on FIT-pool order (RNG/indices), so this order
    is part of the replay contract, not a presentation detail.

    Dedupe priority is unchanged and is applied while *admitting* current rows
    against the existing pool: same id + same content -> skipped (``duplicate_id``);
    same id + different content -> conservative conflict, the existing history row
    is kept and the conflicting current variant is not appended (``conflict``);
    different id + same content -> skipped (``duplicate_content``); only surviving
    new rows are appended and counted in ``dedupe.added``.

    Returns ``(new_pool, record)``.  ``new_pool.source`` keeps the provenance of
    ``pool`` (for example ``state`` / ``parent_fallback`` / ``empty``) so the
    training report can say where the replay rows came from.
    """
    cfg = _coerce_config(config)
    if not isinstance(pool, HistoryPool):
        raise ValueError("history pool must be a HistoryPool")
    validate_pool(pool)
    _require_finite_int(round_index, "round_index must be a positive integer")
    x, y, identifiers = _current_rows(current_x, current_y, current_ids)
    if len(pool):
        validate_pool(pool, feature_count=x.shape[1])
    elif _feature_count(pool) not in (0, x.shape[1]):
        raise ValueError("history pool feature count does not match this round")

    entries = []
    seen_ids = {}
    seen_digests = {}
    dedupe = {"added": 0, "duplicate_id": 0, "duplicate_content": 0, "conflict": 0}
    current_added = 0

    def add(identifier, label, digest, source_round, features):
        index = len(entries)
        entries.append({"index": index, "id": identifier, "y": int(label),
                        "digest": digest, "source_round": int(source_round),
                        "x": np.asarray(features, dtype=np.float64),
                        "key": _id_key(cfg["salt"], identifier, source_round)})

    history_considered = int(len(pool))
    history_eligible = 0
    dropped_future = 0
    dropped_invalid = 0
    # 1) Seed the canonical order with the existing pool rows (oldest first).
    for position in range(len(pool)):
        identifier = str(pool.ids[position])
        digest = str(pool.row_sha256[position])
        source_round = int(pool.source_round[position])
        if source_round < 1:
            dropped_invalid += 1
            continue
        if source_round > round_index:
            dropped_future += 1
            continue
        history_eligible += 1
        if identifier in seen_ids:
            if seen_ids[identifier] == digest:
                dedupe["duplicate_id"] += 1
            else:
                dedupe["conflict"] += 1
            continue
        if digest in seen_digests:
            dedupe["duplicate_content"] += 1
            continue
        add(identifier, int(pool.y[position]), digest, source_round, pool.x[position])
        seen_ids[identifier] = digest
        seen_digests[digest] = identifier

    # 2) Append only the surviving new rows of this round, in current file order.
    for position, identifier in enumerate(identifiers):
        digest = row_digest(int(y[position]), x[position])
        if identifier in seen_ids:
            if seen_ids[identifier] == digest:
                dedupe["duplicate_id"] += 1
            else:
                # Conservative: keep the existing history row for this sample ID.
                dedupe["conflict"] += 1
            continue
        if digest in seen_digests:
            dedupe["duplicate_content"] += 1
            continue
        add(identifier, int(y[position]), digest, round_index, x[position])
        seen_ids[identifier] = digest
        seen_digests[digest] = identifier
        dedupe["added"] += 1
        current_added += 1

    merged, pruned = _capacity_entries(entries, cfg, x.shape[1])
    merged.source = pool.source if isinstance(pool.source, str) else "unknown"
    merged.config = dict(cfg)
    raw = encode_pool(merged)
    total_pruned = int(sum(pruned.values()))
    record = {
        "format": FORMAT,
        "round_index": int(round_index),
        "row_order": ROW_ORDER,
        "n_before": int(len(pool)),
        "n_history_before": int(len(pool)),
        "n_history_eligible": int(history_eligible),
        "n_current": int(len(identifiers)),
        "n_current_added": int(current_added),
        "n_after": int(len(merged)),
        "n_pruned": int(total_pruned),
        "class_counts": _class_counts(merged.y),
        "source_rounds": _source_rounds(merged.source_round),
        "eligibility_rule": cfg["eligibility"],
        "eligibility": {
            "rule": cfg["eligibility"],
            "history_rows_considered": history_considered,
            "history_rows_eligible": int(history_eligible),
            "dropped_source_round_gt_round_index": int(dropped_future),
            "dropped_invalid_source_round": int(dropped_invalid),
        },
        "dedupe": dict(dedupe),
        "pruned": dict(pruned),
        "pruned_detail": {"per_class_cap": int(pruned["per_class"]),
                          "max_samples": int(pruned["total"]),
                          "max_state_bytes": int(pruned["bytes"])},
        "capacity": {
            "max_samples": cfg["max_samples"],
            "per_class_cap": cfg["per_class_cap"],
            "max_state_bytes": cfg["max_state_bytes"],
            "state_bytes": int(len(raw)),
            "npz_sha256": _prefixed(hashlib.sha256(raw).hexdigest()),
            "caps_note": cfg["caps_note"],
        },
        "pool_fingerprint": _pool_fingerprint(merged),
        "pool_fingerprint_sha256": _pool_fingerprint(merged),
        "config_sha256": _prefixed(_sha256_text(canonical_json(cfg))),
        "salt": cfg["salt"],
        "causal_note": cfg["causal_note"],
    }
    merged.record = record
    return merged, record


# ---------------------------------------------------------------------------
# persistence
# ---------------------------------------------------------------------------

def relative_paths():
    """Candidate/parent file paths (POSIX) that carry the pool."""
    return [HISTORY_DIR + "/" + POOL_NAME, HISTORY_DIR + "/" + MANIFEST_NAME]


def save_pool(directory, pool, record=None):
    """Atomically write ``<directory>/gas_history/`` (directory swap + replace).

    The final file contents are deterministic; only temporary directory names
    differ, and they never appear in the manifest.
    """
    validate_pool(pool)
    cfg = _coerce_config(pool.config)
    record = record if isinstance(record, dict) else pool.record
    if not isinstance(record, dict):
        raise ValueError("history save requires a merge record")
    raw = encode_pool(pool)
    if len(raw) > cfg["max_state_bytes"]:
        raise ValueError("history pool exceeds max_state_bytes")
    manifest = pool_manifest(pool, record, cfg)
    if _bare(manifest["npz_sha256"]) != hashlib.sha256(raw).hexdigest():
        raise ValueError("history manifest digest mismatch")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".gas_history-", dir=str(directory)))
    try:
        (staging / POOL_NAME).write_bytes(raw)
        (staging / MANIFEST_NAME).write_text(render_manifest(manifest),
                                             encoding="utf-8")
        target = directory / HISTORY_DIR
        backup = None
        if target.exists() or target.is_symlink():
            if target.is_symlink() or not target.is_dir():
                raise ValueError("history state path is not a directory")
            backup = Path(tempfile.mkdtemp(prefix=".gas_history-old-", dir=str(directory)))
            backup.rmdir()
            os.replace(str(target), str(backup))
        try:
            os.replace(str(staging), str(target))
        except BaseException:
            if backup is not None and not target.exists():
                os.replace(str(backup), str(target))
                backup = None
            raise
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)
        staging = None
    finally:
        if staging is not None:
            shutil.rmtree(staging, ignore_errors=True)
    return manifest


def load_pool(directory):
    """Read and byte-verify ``<directory>/gas_history/``; ``ValueError`` if bad."""
    root = Path(directory) / HISTORY_DIR
    manifest_path = root / MANIFEST_NAME
    pool_path = root / POOL_NAME
    if root.is_symlink() or not root.is_dir():
        raise ValueError("history state directory is missing")
    for path in (manifest_path, pool_path):
        if path.is_symlink() or not path.is_file():
            raise ValueError("history pool state file is missing")
    if manifest_path.stat().st_size > 64 * 1024 or pool_path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("history pool state file is too large")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ValueError("history manifest is not valid JSON: %s" % _bounded(exc, 160))
    if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
        raise ValueError("history manifest format is invalid")
    for key in ("npz_sha256", "npz_bytes", "row_count", "class_counts",
                "source_rounds", "caps", "salt", "config_sha256", "config",
                "eligibility", "pool_fingerprint"):
        if key not in manifest:
            raise ValueError("history manifest is missing %s" % key)
    raw = pool_path.read_bytes()
    if _bare(manifest["npz_sha256"]) != hashlib.sha256(raw).hexdigest():
        raise ValueError("history pool.npz digest differs from its manifest")
    if type(manifest.get("npz_bytes")) is not int or manifest["npz_bytes"] != len(raw):
        raise ValueError("history pool.npz size differs from its manifest")
    pool = _decode_pool(raw)
    config = _coerce_config(manifest["config"])
    if _bare(_prefixed(_sha256_text(canonical_json(config)))) \
            != _bare_checked(manifest["config_sha256"]):
        raise ValueError("history config digest is inconsistent")
    if manifest["row_count"] != len(pool):
        raise ValueError("history row count differs from its manifest")
    if manifest["class_counts"] != _class_counts(pool.y):
        raise ValueError("history class counts differ from its manifest")
    if manifest["source_rounds"] != _source_rounds(pool.source_round):
        raise ValueError("history source rounds differ from its manifest")
    recomputed = [row_digest(int(pool.y[index]), pool.x[index])
                  for index in range(len(pool))]
    if [str(value) for value in pool.row_sha256.tolist()] != recomputed:
        raise ValueError("history row content digests are inconsistent")
    if manifest["pool_fingerprint"] != _pool_fingerprint(pool):
        raise ValueError("history pool fingerprint differs from its manifest")
    if manifest.get("salt") != config["salt"]:
        raise ValueError("history salt differs from its manifest")
    stored_caps = manifest.get("caps") or {}
    expected_caps = {"max_samples": config["max_samples"],
                     "per_class_cap": config["per_class_cap"],
                     "max_state_bytes": config["max_state_bytes"]}
    if stored_caps != expected_caps:
        raise ValueError("history caps differ from its manifest")
    if len(raw) > config["max_state_bytes"]:
        raise ValueError("history pool exceeds the frozen max_state_bytes")
    pool.config = config
    pool.source = "state"
    pool.record = {"dedupe": dict(manifest.get("dedupe") or {}),
                   "pruned": dict(manifest.get("pruned") or {}),
                   "class_counts": dict(manifest["class_counts"]),
                   "source_rounds": dict(manifest["source_rounds"]),
                   "n_after": int(manifest["row_count"])}
    return pool, manifest


def _bare_checked(value):
    bare = _bare(value)
    if len(bare) != 64 or any(char not in "0123456789abcdef" for char in bare):
        raise ValueError("history manifest contains a malformed digest")
    return bare


def copy_state(source_directory, destination_directory):
    """Copy the verified ``gas_history`` state files to a candidate directory."""
    source = Path(source_directory) / HISTORY_DIR
    destination = Path(destination_directory) / HISTORY_DIR
    destination.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in (POOL_NAME, MANIFEST_NAME):
        origin = source / name
        if origin.is_symlink() or not origin.is_file():
            raise ValueError("history state file is missing: %s" % name)
        shutil.copyfile(origin, destination / name)
        copied.append(HISTORY_DIR + "/" + name)
    return copied


# ---------------------------------------------------------------------------
# training-side view / evidence
# ---------------------------------------------------------------------------

def fit_rows(pool, current_x, current_y, current_ids):
    """Split a merged pool into history rows + this round's train rows.

    ``pool`` order is canonical (previous pool order first, then this round's new
    rows), and the FIT order must stay exactly the frozen research frontier order
    ``[init_fit..., event1..., ..., eventN...]``.  Pool rows whose sample ID is
    re-delivered in the current train file must carry the same content
    (``merge_pool`` already resolved conflicts); they are replaced by the current
    row so the FIT order is exactly history-then-current.
    """
    validate_pool(pool)
    x, y, identifiers = _current_rows(current_x, current_y, current_ids)
    if len(pool) and _feature_count(pool) != x.shape[1]:
        raise ValueError("history pool feature count does not match this round")
    current_by_id = {}
    for position, identifier in enumerate(identifiers):
        current_by_id[identifier] = row_digest(int(y[position]), x[position])
    history_x, history_y, history_ids = [], [], []
    for position in range(len(pool)):
        identifier = str(pool.ids[position])
        if identifier in current_by_id:
            if str(pool.row_sha256[position]) != current_by_id[identifier]:
                raise ValueError("history pool row conflicts with current train content")
            continue
        history_x.append(pool.x[position])
        history_y.append(int(pool.y[position]))
        history_ids.append(identifier)
    if history_x:
        fit_x = np.concatenate([np.asarray(history_x, dtype=np.float64), x])
    else:
        fit_x = x
    if history_y:
        fit_y = np.concatenate([np.asarray(history_y, dtype=np.int64), y])
    else:
        fit_y = y
    return {
        "x": fit_x,
        "y": fit_y,
        "ids": history_ids + identifiers,
        "history_ids": history_ids,
        "n_history": int(len(history_ids)),
        "n_current": int(len(identifiers)),
        "n_merged": int(len(fit_y)),
    }


def pool_evidence(pool, manifest=None, *, source=None):
    """Bounded evidence block for ``decision.json`` / finish configuration (<8KB)."""
    if not isinstance(pool, HistoryPool):
        raise ValueError("history pool must be a HistoryPool")
    if manifest is None:
        manifest = pool_manifest(pool, pool.record, pool.config)
    evidence = {
        "format": FORMAT,
        "row_order": manifest.get("row_order", ROW_ORDER),
        "n_samples": int(len(pool)),
        "class_counts": _class_counts(pool.y),
        "source_rounds": _source_rounds(pool.source_round),
        "pool_fingerprint": manifest["pool_fingerprint"],
        "npz_sha256": manifest["npz_sha256"],
        "npz_bytes": int(manifest["npz_bytes"]),
        "state_bytes": int(manifest["npz_bytes"]),
        "manifest_sha256": manifest_digest(manifest),
        "caps": dict(manifest["caps"]),
        "caps_note": manifest.get("caps_note"),
        "config_sha256": manifest["config_sha256"],
        "salt": manifest["salt"],
        "eligibility": manifest["eligibility"],
        "source": source if source is not None else getattr(pool, "source", "unknown"),
    }
    encoded = len(canonical_json(evidence).encode("utf-8"))
    if encoded >= 8 * 1024:
        raise ValueError("history evidence exceeds the bounded 8KB contract")
    return evidence


def pools_equal(first, second):
    """Exact pool equality (dtype-aware arrays + id/digest/round sequences)."""
    if not isinstance(first, HistoryPool) or not isinstance(second, HistoryPool):
        return False
    if first.x.shape != second.x.shape or first.y.shape != second.y.shape:
        return False
    if first.x.dtype != np.float64 or second.x.dtype != np.float64:
        return False
    if first.y.dtype != np.int64 or second.y.dtype != np.int64:
        return False
    if not np.array_equal(first.x, second.x):
        return False
    if not np.array_equal(first.y, second.y):
        return False
    if first.ids_list() != second.ids_list():
        return False
    if ([str(value) for value in first.row_sha256.tolist()]
            != [str(value) for value in second.row_sha256.tolist()]):
        return False
    if not np.array_equal(first.source_round, second.source_round):
        return False
    return True


def describe_pool(pool):
    """Bounded human/machine description used by host-side tools."""
    return {
        "format": FORMAT,
        "row_order": ROW_ORDER,
        "n_samples": int(len(pool)),
        "feature_count": _feature_count(pool),
        "class_counts": _class_counts(pool.y),
        "source_rounds": _source_rounds(pool.source_round),
        "pool_fingerprint": _pool_fingerprint(pool),
        "source": getattr(pool, "source", "unknown"),
    }
