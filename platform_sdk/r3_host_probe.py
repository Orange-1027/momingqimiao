"""A-only host protocol instrumentation. No model fitting or history replay."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

from baselines.data import json_value
from contest_harness.errors import HarnessError
from contest_submission import (TASKS, PREDICT_ARGV, ack_summary, log_event,
                                parent_checkpoint, predict)

STATE_NAME = "r3-host-probe-v1.json"
SDK_CAP = 64 * 1024 * 1024
PROBE_CAP = 4 * 1024 * 1024


def canonical(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def project(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024**2:
        raise ValueError("invalid public projection")
    raw = path.read_bytes()
    ids, row_hashes = [], {}
    for line in raw.decode("utf-8").splitlines():
        if not line.strip():
            continue
        row = json_value(line)
        identifier = row.get("id") if isinstance(row, dict) else None
        if not isinstance(identifier, str) or not identifier or not {"inputs", "answer"} <= row.keys():
            raise ValueError("invalid public projection record")
        key = sha(identifier.encode())
        if key in row_hashes:
            raise ValueError("duplicate projection ID")
        ids.append(key)
        row_hashes[key] = sha(canonical(row))
    if not ids:
        raise ValueError("empty public projection")
    return {"summary": {"rows": len(ids), "sha256": sha(raw),
                        "ordered_id_sha256": sha(canonical(ids)),
                        "id_set_sha256": sha(canonical(sorted(ids)))},
            "rows_by_id_digest": row_hashes}


def overlap(previous, current):
    before, after = previous["rows_by_id_digest"], current["rows_by_id_digest"]
    common = before.keys() & after.keys()
    changed = sum(before[key] != after[key] for key in common)
    if not common:
        observation = "DISJOINT_CONSISTENT_WITH_INCREMENTAL"
    elif common == before.keys() and not changed:
        observation = "FULL_PRIOR_SUBSET_CONSISTENT_WITH_CUMULATIVE"
    else:
        observation = "PARTIAL_OVERLAP_OR_CHANGED"
    return {"previous_rows": len(before), "current_rows": len(after), "common_ids": len(common),
            "changed_common_rows": changed, "previous_only": len(before) - len(common),
            "current_only": len(after) - len(common), "observation": observation}


def train(rnd):
    mode = os.environ.get("ZHIXUN_R3_PROBE_MODE")
    campaign = os.environ.get("ZHIXUN_R3_PROBE_CAMPAIGN")
    first_round = int(os.environ.get("ZHIXUN_R3_FIRST_ROUND", "1"))
    if (mode not in ("observe", "state", "hosted") or not campaign or rnd.dataset_key != "A"
            or first_round < 1 or rnd.round_index not in (first_round, first_round + 1)):
        raise HarnessError("R3_PROBE_AUTHORIZATION_REQUIRED")
    parent_file = parent_checkpoint(rnd)
    parent = {"artifact_id": rnd.parent.artifact_id,
              "checkpoint_sha256": sha(parent_file.read_bytes())}
    projections = {name: project(getattr(rnd.data, name + "_path"))
                   for name in ("train", "validation")}
    summary = {key: value["summary"] for key, value in projections.items()}
    prior_host_state = rnd.state_sha256
    log_event("r3_projection", rnd, projections=summary, parent=parent,
              resource_limits=rnd.limits, sdk_state_max_bytes=SDK_CAP, sdk_state_max_files=64,
              parent_state_sha256=prior_host_state)
    if mode == "observe":
        return
    work = Path(tempfile.mkdtemp(prefix="r3-host-probe-", dir=os.environ.get("CONTEST_WORK", "/workspace")))
    state = rnd.state_workspace(work / "state")
    probe = state / STATE_NAME
    previous_sha = None
    comparison = {}
    if probe.is_file():
        raw = probe.read_bytes()
        previous_sha = sha(raw)
        previous = json_value(raw)
        if (previous["campaign"] != campaign or previous["dataset"] != rnd.dataset_key
                or previous["round"] != rnd.round_index - 1):
            log_event("r3_probe_state_unexpected", rnd, probe_sha256=previous_sha,
                      prior_round=previous["round"])
            raise HarnessError("R3_PROBE_PRIOR_STATE_MISMATCH")
        comparison = {key: overlap(previous["projections"][key], value)
                      for key, value in projections.items()}
    log_event("r3_state_readback", rnd, prior_probe_sha256=previous_sha,
              mounted_host_state_sha256=prior_host_state, comparison=comparison)
    probe.write_bytes(canonical({"campaign": campaign, "dataset": rnd.dataset_key,
                                 "round": rnd.round_index, "projections": projections}))
    entries = [p for p in state.rglob("*") if p.is_file()]
    size = sum(p.stat().st_size for p in entries)
    known_state_cap = os.environ.get("ZHIXUN_R3_STATE_MAX_BYTES")
    declared_state_cap = rnd.limits.get("max_state_bytes") if isinstance(rnd.limits, dict) else None
    cap = PROBE_CAP
    if type(declared_state_cap) is int and declared_state_cap >= 0:
        cap = min(cap, declared_state_cap)
    if known_state_cap is not None:
        cap = min(cap, int(known_state_cap))
    if len(entries) > 64 or size > cap:
        log_event("r3_state_probe_over_cap", rnd, upload_bytes=size, cap=cap, files=len(entries))
        raise HarnessError("R3_PROBE_STATE_LIMIT")
    probe_sha = sha(probe.read_bytes())
    log_event("r3_state_attempt", rnd, upload_bytes=size, files=len(entries), probe_sha256=probe_sha)
    host_state = rnd.save_state(state)
    log_event("r3_state_receipt", rnd, host_state_sha256=host_state, probe_sha256=probe_sha,
              upload_bytes=size)
    if mode == "state":
        return
    history_ids = [item["id"] for item in rnd.history()[-3:]]
    candidate = work / "candidate"
    candidate.mkdir()
    shutil.copyfile(parent_file, candidate / "checkpoint.npz")
    (candidate / "probe.json").write_bytes(canonical({"round": rnd.round_index, "campaign": campaign}))
    configuration = {"probe": "r3-host-probe-v1", "campaign": campaign, "projection": summary,
                     "parent": parent, "state_sha256": host_state, "prior_probe_sha256": previous_sha,
                     "uploaded_probe_sha256": probe_sha, "comparison": comparison}
    hypothesis = "Measure the host scoring and state protocol with a fixed checkpoint."
    change = "Candidate copies the parent checkpoint and declares a diagnostic marker."
    result = rnd.submit_candidate(candidate, hypothesis=hypothesis, change_summary=change,
                                  configuration=configuration, seed=42,
                                  checkpoint_paths=["checkpoint.npz"], code_paths=["probe.json"],
                                  predict_argv=PREDICT_ARGV)
    log_event("r3_candidate_receipt", rnd, artifact_id=result["artifact_id"],
              response_keys=sorted(result), summary=result.get("summary"),
              configuration=configuration)
    if result["artifact_id"] == parent["artifact_id"]:
        raise HarnessError("R3_PROBE_CANDIDATE_ID_REUSED")
    reply = rnd.model([{"role": "user", "content": "Protocol diagnostic with unchanged model weights. Reply KEEP."}],
                      max_tokens=min(16, rnd.max_output_tokens), temperature=0)
    log_event("r3_gateway_receipt", rnd, call_id=reply.call_id,
              response_keys=sorted(reply.response), usage=reply.response.get("usage"),
              reply_is_keep=reply.text.strip().upper() == "KEEP")
    if reply.text.strip().upper() != "KEEP":
        raise HarnessError("R3_PROBE_KEEP_RECEIPT_REQUIRED")
    try:
        ack = rnd.finish(selected_artifact_id=parent["artifact_id"], hypothesis=hypothesis,
                         change_summary=change, reason="Gateway returned KEEP for unchanged model weights.",
                         configuration=configuration, seed=42, history_ids=history_ids,
                         model_call_ids=[reply.call_id])
    except HarnessError as error:
        log_event("r3_ack_failed", rnd, error=error.code, uploaded_host_state_sha256=host_state,
                  expected_parent_if_accepted=parent)
        raise
    log_event("r3_ack", rnd, ack=ack_summary(ack), expected_next_parent=parent,
              expected_next_host_state_sha256=host_state)
