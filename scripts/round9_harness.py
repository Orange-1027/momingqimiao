"""Round-nine paired offline replay through the frozen Harness stages."""

import argparse
import copy
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import time

import numpy as np

from run_round6 import ROOT, ShiftEngineDriver, read_json, sha, write_json
from round6_audit import examine, load_seal
from verify_round8 import evidence
from zhixun_engine.harness.live_runner import LiveStreamRunner, _describe_source
from zhixun_engine.harness.live_stream import DecisionRecord
from zhixun_engine.harness.runtime import FileAccessRecorder
from zhixun_engine.harness.training_opportunity import affected_events

OUT = ROOT / "outputs/experiments/d5r9"
R8 = OUT.parent / "d5r8"
CONFIG = R8 / "preregistered/engine-control.json"
REF = R8 / "runs/engine-control"
POINTS = (1, 2, 4, 6, 7, 8)
CPU_PRICE, SLOT_PRICE, WASTE_PRICE = 0.0005, 0.005, 0.01


def relocate(node, original, target):
    if isinstance(node, str) and node.startswith(original + os.sep):
        return target + node[len(original):]
    if isinstance(node, dict):
        return {key: relocate(value, original, target) for key, value in node.items()}
    if isinstance(node, list):
        return [relocate(value, original, target) for value in node]
    return node


class TimedDriver(ShiftEngineDriver):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cpu_by_candidate = {}

    def train_candidate(self, *, candidate_id, **kwargs):
        started = time.process_time()
        try:
            return super().train_candidate(candidate_id=candidate_id, **kwargs)
        finally:
            self.cpu_by_candidate[candidate_id] = time.process_time() - started


class Replay(LiveStreamRunner):
    def eligible(self, event, row):
        budget = self.s["budget"]
        return (row.get("judgeable") and self.s.get("score_rows")
                and not self.s.get("pending_candidate")
                and not self._promotion_budget_spent()
                and budget["used"].get("candidates", 0) < budget["limits"]["max_total_candidates"]
                and affected_events(current=event.arrival_order, scored_horizon=len(self._events)) > 0)

    def _decide(self, event, row, diagnosis, history):
        if self.on_decision and event.arrival_order in POINTS and self.eligible(event, row):
            self.on_decision(self, event)
        return super()._decide(event, row, diagnosis, history)

    def _rule_decision(self, event, row, history):
        record = super()._rule_decision(event, row, history)
        if not self.eligible(event, row):
            return record
        current = event.arrival_order
        remaining = affected_events(current=current, scored_horizon=len(self._events))
        if self.override and self.override[0] == current:
            train = self.override[1] == "TRAIN"
        elif self.policy == "first":
            train = True
        elif self.policy == "release":
            train = len(history) >= 2 and all(r["judgeable"] for r in history[-2:])
        elif self.policy == "value":
            # Use released relative degradation, the registered horizon and remaining slots.
            scores = row["scores"]
            static = scores["E0"]["display"]["primary"]
            adaptive = scores["E2"]["display"]["primary"]
            budget = self.s["budget"]
            slots = budget["limits"]["max_total_candidates"] - budget["used"].get("candidates", 0)
            loss = max(0., (adaptive - static) / max(static, 1e-12))
            train = remaining * min(.04, .012 + .5 * loss) > .03 + .025 / slots
        else:
            return record
        return DecisionRecord("TRAIN" if train else "KEEP", "OFFLINE_RESEARCH",
                              "Preregistered offline policy",
                              preset_id=self.config["fit_rule"]["presets"][0]["preset_id"] if train else None,
                              reason_code="OFFLINE_POLICY")


def construct(path, name, recorder, policy="rule", override=None, on_decision=None,
              config_path=CONFIG):
    baseline = Path(os.environ["BASELINE_ROOT"])
    data = Path(os.environ["ZHIXUN_DATA_ROOT"])
    config = read_json(config_path)
    driver = TimedDriver(config=config, baseline_root=baseline)
    source = driver.build_source(config=config, data_root=data, baseline_root=baseline)
    runner = Replay(config=config, config_path=config_path, config_sha256=sha(config_path),
                    driver=driver, source=source, exp_dir=path, run_id=name, operator="lead",
                    interruption=None, recorder=recorder, data_root=data, baseline_root=baseline,
                    source_identity=_describe_source(driver=driver, source=source, config=config))
    runner.policy, runner.override, runner.on_decision = policy, override, on_decision
    return runner


def copy_at_decision(original, event, path):
    # The journal retains its immutable historical bytes. Only the working state
    # points to the branch's copies. SQLite backup includes committed WAL pages.
    shutil.copytree(original.exp_dir, path, ignore=shutil.ignore_patterns("ledger.sqlite*"))
    with sqlite3.connect(path / "ledgers/ledger.sqlite") as connection:
        original.ledger.conn.backup(connection)
    state = original.store.state
    digest = original.store.state_digest()
    from zhixun_engine.harness.resumable import StateStore

    snapshot = StateStore(path, original.store.run_id)
    snapshot.state_path.write_text(json.dumps(state, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    snapshot.load()
    assert snapshot.state_digest() == digest
    assert snapshot.verify_journal()["ok"] and snapshot.verify_cursor_history()["ok"]
    assert snapshot.find_committed("DECIDE", f"{event.event_id}:decision") is None
    assert snapshot.state["arms"] == state["arms"] and snapshot.state["budget"] == state["budget"]
    for record in list(state["arms"].values()) + list(state["candidates"].values()):
        if record.get("artifact_path"):
            copied = Path(relocate(record["artifact_path"], str(original.exp_dir), str(path)))
            assert sha(copied) == record["sha256"]
    return {"event": event.event_id, "state_sha256": digest,
            "budget": copy.deepcopy(state["budget"]),
            "arms": {key: value["sha256"] for key, value in state["arms"].items()},
            "data_frontier": [r["event_id"] for r in state["score_rows"] if r["judgeable"]],
            "trace_seq": original.ledger.trace._seq}


def runtime_at_decision(runner):
    source = dict(runner.source.__dict__)
    source["_payloads"] = dict(source["_payloads"])
    source["audit_log"] = copy.deepcopy(source["audit_log"])
    return {"source": source, "cpu": dict(runner.driver.cpu_by_candidate),
            "events": runner._events, "gate_events": runner._gate_events,
            "manifest": runner._manifest_sha256, "startup": runner._startup_audit_snapshot,
            "training": runner._training_seconds, "inference": runner._inference_seconds,
            "trace_seq": runner.ledger.trace._seq, "opens": list(runner.recorder.records),
            "checks": copy.deepcopy(runner._checks),
            "prefix_cpu": time.process_time() - runner._cpu_started,
            "prefix_wall": time.perf_counter() - runner._started_at}


def restore_branch(path, original, runtime, point, action, summary):
    recorder = FileAccessRecorder()
    recorder.records = list(runtime["opens"])
    override = None if action == "REFERENCE" else (point, action)
    branch = construct(path, original.name, recorder, override=override)
    branch.source.__dict__.update(runtime["source"])
    branch.source._payloads = dict(branch.source._payloads)
    branch.source.audit_log = copy.deepcopy(branch.source.audit_log)
    branch.driver.cpu_by_candidate = dict(runtime["cpu"])
    branch._events, branch._gate_events = runtime["events"], runtime["gate_events"]
    branch._manifest_sha256 = runtime["manifest"]
    branch._startup_audit_snapshot = runtime["startup"]
    branch.store.load()
    assert branch.store.state_digest() == summary["state_sha256"]
    branch.store._state = relocate(branch.s, str(original), str(path))
    branch._restore_runtime_state()
    branch._checks = runtime["checks"].copy()
    branch._training_seconds, branch._inference_seconds = runtime["training"], runtime["inference"]
    branch._cpu_started -= runtime["prefix_cpu"]
    branch._started_at -= runtime["prefix_wall"]
    branch.ledger.trace._seq = runtime["trace_seq"]
    return branch


def complete_decision(branch, event):
    # Resume at the action, preserving all previously committed stages.
    index = event.arrival_order - 1
    history = list(branch.s["score_rows"])
    row = next(r for r in history if r["event_id"] == event.event_id)
    diagnosis = read_json(branch.exp_dir / "diagnosis" / f"{event.event_id}.json")
    decision = branch._decide(event, row, diagnosis, history)
    branch._maybe_train(event, index, decision)
    branch._advance(index, event)
    seals = {arm: branch.store.find_committed("SEAL", f"{event.event_id}:{arm}")["result"]
             for arm in ("E0", "E2")}
    feedback = branch.store.find_committed("FEEDBACK", f"{event.event_id}:feedback")["result"]["feedback"]
    branch._write_json(f"events/{event.event_id}.json", {
        "event": event.to_json(), "n_samples": row["n_samples"],
        "feature_hash": seals["E2"]["feature_hash"],
        "seal_ids": {arm: seal["seal_id"] for arm, seal in seals.items()},
        "feedback_kind": feedback.get("kind"), "judgeable": row.get("judgeable"),
        "decision": decision.record(), "diagnosis_sha256": diagnosis.get("diagnosis_sha256")})


def finish(runner, name, recorder):
    result = runner.run()
    assert result["status"] == "COMPLETED", name
    audit = examine(runner.exp_dir)
    assert all(row["ok"] for row in audit["checks"]), name
    write_json(OUT / "harness" / f"{name}.json", {
        "audit": audit, "evidence": evidence(runner.exp_dir),
        "candidate_cpu_seconds": runner.driver.cpu_by_candidate})
    return result


def compare(reference, candidate):
    old = read_json(reference / "result.json")
    new = read_json(candidate / "result.json")
    assert old["budget"] == new["budget"]
    for a, b in zip(old["per_event"], new["per_event"], strict=True):
        assert (a["event_id"], a["decision"], a.get("reason_code")) == (
            b["event_id"], b["decision"], b.get("reason_code"))
        for arm in ("E0", "E2"):
            left = load_seal(reference, arm, a["event_id"])
            right = load_seal(candidate, arm, a["event_id"])
            assert left["sample_ids"] == right["sample_ids"] and left["values"] == right["values"]
    for key in ("promotions", "rollbacks"):
        for a, b in zip(old[key], new[key], strict=True):
            assert a.get("candidate_id", a.get("rollback_id")) == b.get("candidate_id", b.get("rollback_id"))
    for key in old["candidates"]:
        assert old["candidates"][key]["gate_decision"] == new["candidates"][key]["gate_decision"]
    return {"scored_events": len(old["per_event"]), "predictions_max_abs_delta": 0.0,
            "candidate_artifact_bytes_equal": {key: value["sha256"] == new["candidates"][key]["sha256"]
                                                for key, value in old["candidates"].items()}}


def utility(reference, path, start):
    previous = read_json(reference / "result.json")
    current = read_json(path / "result.json")
    obs = read_json(OUT / "harness" / f"{path.name}.json")
    rmse = lambda r: r["E2_primary"]
    events = []
    for a, b in zip(previous["per_event"], current["per_event"], strict=True):
        if a["role"] == "dev_stream" and a["arrival_order"] >= start:
            events.append({"event": a["event_id"], "gain": (rmse(a) - rmse(b)) / rmse(a)})
    gross = sum(row["gain"] for row in events)
    outcomes = [row["observed_outcome"] for row in obs["evidence"]
                if row["order"] >= start and row["observed_outcome"]]
    ids = {row["event"]: row["order"] for row in obs["evidence"]}
    trained = [key for key, value in current["candidates"].items()
               if ids[value["trained_after_event"]] >= start]
    cpu = sum(obs["candidate_cpu_seconds"][key] for key in trained)
    activated = sum(bool(row["scored_events_as_incumbent"]) for row in outcomes)
    no_effect = len(trained) - activated
    invalid = sum(row["decision"] == "TRAIN" and not row["observed_outcome"]
                  for row in obs["evidence"] if row["order"] >= start)
    cost = CPU_PRICE * cpu + SLOT_PRICE * len(trained) + WASTE_PRICE * (no_effect + invalid)
    return {"gross": gross, "training_cpu_seconds": cpu, "slots": len(trained),
            "activated": activated, "no_effect": no_effect, "unexecuted_train_requests": invalid,
            "verdict": current["verdict"], "events": events, "cost": cost,
            "net": {str(k): gross - k * cost for k in (.5, 1., 2.)}}


def run(suffix="", reference_only=False):
    path = OUT / "runs" / f"rule{suffix}"
    if path.exists():
        raise FileExistsError(path)
    snapshots = []
    def capture(runner, event):
        runtime = runtime_at_decision(runner)
        py_rng, np_rng = random.getstate(), np.random.get_state()
        pair = {}
        for action in ("REFERENCE", "TRAIN", "WAIT") if not snapshots else ("TRAIN", "WAIT"):
            label = f"{event.event_id}-{action.lower()}{suffix}"
            branch_path = OUT / "runs" / label
            pair[action] = (branch_path, copy_at_decision(runner, event, branch_path))
        assert pair["TRAIN"][1] == pair["WAIT"][1]
        snapshots.append((event, pair, runtime, py_rng, np_rng))

    with FileAccessRecorder() as recorder:
        runner = construct(path, path.name, recorder, on_decision=None if reference_only else capture)
        runner.prepare(resume=False)
        finish(runner, path.name, recorder)
    reference = compare(REF, path)
    write_json(OUT / "harness" / f"reference{suffix}.json", reference)
    if reference_only:
        return
    pairs = []
    for event, pair, runtime, py_rng, np_rng in snapshots:
        row = {"initial": pair["TRAIN"][1], "branches": {}}
        for action, (branch_path, summary) in pair.items():
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            branch = restore_branch(branch_path, path, runtime, event.arrival_order, action, summary)
            with branch.recorder:
                complete_decision(branch, event)
                finish(branch, branch.exp_dir.name, branch.recorder)
            if action == "REFERENCE":
                write_json(OUT / "harness" / f"copied-reference{suffix}.json",
                           compare(path, branch_path))
            else:
                row["branches"][action] = utility(path, branch_path, event.arrival_order)
            del branch
        pairs.append(row)
        write_json(OUT / "harness" / f"pair-{event.event_id}{suffix}.json", row)
    policies = {"rule": utility(path, path, 1)}
    for policy in ("first", "release", "value"):
        location = OUT / "runs" / (policy + suffix)
        if location.exists():
            raise FileExistsError(location)
        with FileAccessRecorder() as recorder:
            runner = construct(location, location.name, recorder, policy=policy)
            runner.prepare(resume=False)
            finish(runner, location.name, recorder)
        policies[policy] = utility(path, location, 1)
    write_json(OUT / "harness" / f"comparison{suffix}.json", {"pairs": pairs, "policies": policies})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--reference-only", action="store_true")
    args = parser.parse_args()
    run(args.suffix, args.reference_only)


