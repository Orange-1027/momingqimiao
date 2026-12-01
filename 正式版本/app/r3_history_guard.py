"""Pre-FIT gate for an independently verified host history ledger."""
import hashlib
from pathlib import Path
import re
import shutil
import zipfile

from baselines import history
from baselines.data import flatten, json_value, read_dataset, MAX_BYTES
from contest_harness.errors import HarnessError

COMMIT_KEY = "history_commit"
FORMAT = "zhixun.history-commit.v1"
REGISTRY = "gas_history/fit-ids.json"
REGISTRY_LIMIT = 4 * 1024 * 1024
FILES = (*history.relative_paths(), REGISTRY)
PROJECTION_ENV = "CONTEST_GAS_HISTORY_PROJECTION"


def _hex(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _identity(value):
    return (isinstance(value, dict) and set(value) == {
        "artifact_id", "steps", "checkpoint_sha256", "optimizer_sha256"
    } and isinstance(value["artifact_id"], str) and bool(value["artifact_id"])
        and type(value["steps"]) is int and value["steps"] >= 0
        and _hex(value["checkpoint_sha256"]) and _hex(value["optimizer_sha256"]))


def confirmed_commits(records, campaign, dataset, round_index, mode):
    """Use only host-returned completed history, never a state or candidate copy."""
    grouped = {}
    for row in records:
        configuration = row.get("configuration")
        block = configuration.get(COMMIT_KEY) if isinstance(configuration, dict) else None
        if not isinstance(block, dict) or block.get("format") != FORMAT:
            continue
        number = block.get("round")
        if (type(number) is not int or not 1 <= number < round_index
                or block.get("campaign") != campaign or block.get("dataset") != dataset):
            continue
        grouped.setdefault(number, []).append((row, block))
    result = {}
    for number, matches in grouped.items():
        if len(matches) != 1:
            continue
        row, block = matches[0]
        selected = block.get("selected_parent")
        fingerprint = block.get("pool_fingerprint")
        if (block.get("history_complete") is True and block.get("mode") == mode
                and _identity(selected) and _identity(block.get("previous_parent"))
                and "candidate_artifact_id" in block
                and (block["candidate_artifact_id"] is None
                     or isinstance(block["candidate_artifact_id"], str))
                and row.get("selected_artifact_id") == selected["artifact_id"]
                and row.get("accepted", True) is True
                and isinstance(fingerprint, str) and fingerprint.startswith("sha256:")
                and _hex(fingerprint[7:]) and _hex(block.get("registry_sha256"))):
            result[number] = {**block, "ack_accepted": True, "host_record_id": row["id"]}
    return result


def committed_decisions(commits):
    """Minimal lineage records for the existing continuation and rollback checks."""
    records = []
    for number, commit in sorted(commits.items()):
        selected, previous = commit["selected_parent"], commit["previous_parent"]
        outcome = commit.get("outcome")
        outcome = outcome if isinstance(outcome, dict) else {}
        records.append({
            "round": number, "candidate_artifact_id": commit["candidate_artifact_id"],
            "selected_artifact_id": selected["artifact_id"],
            "checkpoint_sha256": selected["checkpoint_sha256"],
            "parent_artifact_id": previous["artifact_id"],
            "parent_checkpoint_sha256": previous["checkpoint_sha256"],
            "lineage": {"parent": previous, "expected_next_parent": selected},
            "deterministic_guard_passed": outcome.get("guard_passed"),
            "local_public_parent": outcome.get("public_parent"),
            "local_public_candidate": outcome.get("public_candidate"),
            "training_decision": {"action": outcome.get("action", "TRAIN")},
        })
    return records


def prior_snapshot(incoming_state, previous):
    if previous is None or not _hex(previous.get("drift_snapshot_sha256")):
        return None
    path = incoming_state / f"A-r{previous['round']:02d}" / "decision.json"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
            return None
        snapshot = json_value(path.read_bytes()).get("drift_snapshot")
        if isinstance(snapshot, dict) and _snapshot_digest(snapshot) == previous["drift_snapshot_sha256"]:
            return snapshot
    except (OSError, ValueError, AttributeError):
        pass
    return None


def _snapshot_digest(snapshot):
    if snapshot is not None:
        return hashlib.sha256(history.canonical_json(snapshot).encode("utf-8")).hexdigest()


def _projection(path, parent_model):
    source = Path(path)
    if source.is_symlink() or not source.is_file() or source.stat().st_size > MAX_BYTES:
        raise ValueError("invalid public train file")
    raw = source.read_bytes()
    ids, xs, ys, registry = [], [], [], {}
    counts = {"rows": 0, "duplicate_id": 0, "conflict": 0}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        counts["rows"] += 1
        row = json_value(line)
        identifier = row.get("id") if isinstance(row, dict) else None
        if not isinstance(identifier, str) or not identifier or "inputs" not in row:
            raise ValueError("invalid public train row")
        paths, values = flatten(row["inputs"])
        if paths != parent_model.meta["paths"]:
            raise ValueError("public train feature schema differs from the parent")
        label = parent_model.meta["classes"].index(row.get("answer"))
        digest = history.row_digest(label, values)
        if identifier in registry:
            field = "duplicate_id" if registry[identifier] == digest else "conflict"
            counts[field] += 1
            continue
        ids.append(identifier)
        xs.append(values)
        ys.append(label)
        registry[identifier] = digest
    return {"ids": ids, "x": xs, "y": ys, "paths": parent_model.meta["paths"],
            "sha256": "sha256:" + hashlib.sha256(raw).hexdigest(), **counts}, registry


def _recover(rnd, state, root, previous):
    recovered, registries, failures = [], {}, {}
    if previous is None and rnd.round_index > 1:
        return recovered, registries, failures
    for source in ("state", "parent_fallback"):
        try:
            location = state
            if source == "parent_fallback":
                location = root / "history-parent"
                for name in FILES:
                    target = location / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(rnd.parent.path(name), target)
            pool, manifest = history.load_pool(location)
            path = location / REGISTRY
            if (previous is None or path.is_symlink() or not path.is_file()
                    or path.stat().st_size > REGISTRY_LIMIT):
                # At genesis even a byte-valid prior pool must fail the guard.
                if previous is None:
                    recovered.append((source, pool, manifest))
                    continue
                raise ValueError("verified ID registry unavailable")
            blob = path.read_bytes()
            if hashlib.sha256(blob).hexdigest() != previous["registry_sha256"]:
                raise ValueError("ID registry differs from committed SHA")
            registry = json_value(blob)
            if not isinstance(registry, dict) or any(
                    registry.get(id_) != digest for id_, digest in zip(pool.ids, pool.row_sha256)):
                raise ValueError("canonical rows do not match the committed ID registry")
            registries[source] = registry
            recovered.append((source, pool, manifest))
        except (HarnessError, ValueError, OSError, zipfile.BadZipFile) as exc:
            failures[source] = str(exc)[:160]
            recovered.append((source, None, None))
    return recovered, registries, failures


def prepare(rnd, *, state, root, parent, parent_model, records, config, mode, campaign_override=None):
    """Read public rows once and return a complete canonical FIT plan or evidence."""
    frame = getattr(rnd, "frame", {})
    campaign = campaign_override or (frame.get("run_id") if isinstance(frame, dict) else None)
    evidence = {"round": rnd.round_index, "dataset": rnd.dataset_key, "mode": mode,
                "campaign": campaign, "fit_allowed": False, "status": "DEGRADED"}
    if not isinstance(campaign, str) or not campaign or len(campaign) > 256:
        return None, {**evidence, "reason": "missing_host_run_id"}
    if mode not in ("cumulative", "incremental"):
        return None, {**evidence, "reason": "unconfirmed_projection_mode"}
    commits = confirmed_commits(records, campaign, rnd.dataset_key, rnd.round_index, mode)
    previous = commits.get(rnd.round_index - 1)
    if rnd.round_index > 1 and previous is None:
        return None, {**evidence, "reason": "missing_committed_prior_round"}
    try:
        current, incoming_ids = _projection(rnd.data.train_path, parent_model)
        validation = read_dataset(rnd.data.validation_path, "classification",
                                  parent_model.meta["classes"], parent_model.meta["paths"])
    except (ValueError, OSError) as exc:
        return None, {**evidence, "reason": "invalid_public_projection",
                      "error_type": type(exc).__name__}
    recovered, registries, failures = _recover(rnd, state, root, previous)
    pool, checked = assess(round_index=rnd.round_index, dataset=rnd.dataset_key,
                           campaign=campaign, parent=parent, previous=previous,
                           recovered=recovered, current=current, config=config, mode=mode)
    checked["projection"] = {k: current[k] for k in ("sha256", "rows", "duplicate_id", "conflict")}
    checked["recovery_failures"] = failures
    if pool is None:
        return None, checked
    old = registries.get(checked["source"], {})
    reason = None
    if current["conflict"] or any(k in old and old[k] != v for k, v in incoming_ids.items()):
        reason = "sample_id_content_conflict"
    elif mode == "cumulative" and old.keys() - incoming_ids.keys():
        reason = "cumulative_projection_missing_prior_ids"
    registry = old | incoming_ids
    if reason is None and set(validation["ids"]) & registry.keys():
        reason = "train_validation_id_overlap"
    blob = history.canonical_json(registry).encode("utf-8")
    if reason is None and len(blob) > REGISTRY_LIMIT:
        reason = "authorized_id_registry_over_capacity"
    if reason is not None:
        return None, {**checked, "fit_allowed": False, "status": "DEGRADED", "reason": reason}
    pool.source = checked["source"]
    return {"pool": pool, "commits": commits, "campaign": campaign, "mode": mode,
            "projection": current, "registry": blob,
            "registry_sha256": hashlib.sha256(blob).hexdigest()}, checked


def commitment(plan, rnd, *, selected_parent, previous_parent, candidate_id, outcome, snapshot):
    """Declare the frontier in finish only. The host must confirm completion."""
    return {"format": FORMAT, "campaign": plan["campaign"], "dataset": rnd.dataset_key,
            "round": rnd.round_index, "mode": plan["mode"], "history_complete": True,
            "pool_fingerprint": plan["pool"].record["pool_fingerprint"],
            "registry_sha256": plan["registry_sha256"], "selected_parent": selected_parent,
            "previous_parent": previous_parent, "candidate_artifact_id": candidate_id,
            "outcome": outcome, "drift_snapshot_sha256": _snapshot_digest(snapshot)}


def assess(*, round_index, dataset, campaign, parent, previous, recovered,
           current, config, mode):
    """recovered contains (source, pool, manifest) after SDK integrity checks.

    For cumulative repair, a reconstructed pool must carry original admission
    rounds and canonical order and pass the same independently anchored digest.
    """
    evidence = {"round": round_index, "campaign": campaign, "dataset": dataset,
                "mode": mode, "observed_parent": parent, "attempts": []}

    def degraded(reason):
        return None, {**evidence, "status": "DEGRADED", "reason": reason, "fit_allowed": False}

    if mode not in ("cumulative", "incremental"):
        return degraded("unconfirmed_projection_mode")
    if round_index == 1:
        if previous is not None or any(pool is not None for _, pool, _ in recovered):
            return degraded("unexpected_genesis_history")
        pool = history.empty_pool(config=config)
        evidence["source"] = "genesis"
    else:
        if not (isinstance(previous, dict) and previous.get("ack_accepted") is True
                and previous.get("round") == round_index - 1
                and previous.get("campaign") == campaign and previous.get("dataset") == dataset):
            return degraded("missing_committed_prior_round")
        if previous.get("selected_parent") != parent:
            return degraded("parent_differs_from_acked_selection")
        expected = previous.get("pool_fingerprint")
        evidence["expected_prior_pool"] = expected
        if not expected or previous.get("history_complete") is not True:
            return degraded("prior_completeness_unproven")
        pool = None
        for source, candidate, manifest in recovered:
            facts = {"source": source, "status": "missing_or_corrupt"}
            evidence["attempts"].append(facts)
            if candidate is None or manifest is None:
                continue
            try:
                actual = history.pool_manifest(candidate, config=config)
            except (ValueError, OSError) as exc:
                facts.update(status="invalid", detail=str(exc))
                continue
            facts.update(rows=len(candidate), fingerprint=actual["pool_fingerprint"])
            if any(int(r) >= round_index for r in candidate.source_round):
                facts["status"] = "uncommitted_or_future_rows"
                continue
            if (actual["pool_fingerprint"] != expected
                    or manifest["pool_fingerprint"] != expected
                    or manifest["config_sha256"] != actual["config_sha256"]):
                facts["status"] = "different_frontier_or_config"
                continue
            facts["status"] = "verified"
            if pool is None:
                pool = candidate
                evidence["source"] = source
        if pool is None:
            return degraded("no_recovered_pool_matches_committed_frontier")

    try:
        merged, record = history.merge_pool(pool, current["x"], current["y"], current["ids"],
                                            round_index=round_index, config=config)
    except (ValueError, OSError) as exc:
        evidence["detail"] = str(exc)
        return degraded("invalid_current_train")
    evidence["merge"] = record
    if record["dedupe"]["conflict"]:
        return degraded("sample_id_content_conflict")
    if record["n_pruned"]:
        return degraded("authorized_rows_pruned")
    if mode == "cumulative":
        current_rows = dict(zip(current["ids"], (history.row_digest(int(y), x)
                            for y, x in zip(current["y"], current["x"]))))
        if any(current_rows.get(str(id_)) != str(digest)
               for id_, digest in zip(pool.ids, pool.row_sha256)):
            return degraded("cumulative_projection_missing_prior_rows")
    return merged, {**evidence, "status": "COMPLETE", "fit_allowed": True,
                    "pool_fingerprint": record["pool_fingerprint"]}
