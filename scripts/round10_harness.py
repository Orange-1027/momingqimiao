"""Compare registered engine presets from paired real development snapshots."""

import argparse
import copy
from pathlib import Path
import random

import numpy as np

import round9_harness as replay
from round9_harness import CONFIG, REF, read_json, sha, write_json
from zhixun_engine.harness.live_stream import DecisionRecord

OUT = replay.OUT.parent / "d5r10"
EXISTING = "engine-temporal-histgb-cond-r5"
SMALL = "engine-temporal-histgb-cond-r10-small"


class MultiPresetReplay(replay.Replay):
    def _rule_decision(self, event, row, history):
        if not self.eligible(event, row):
            return super()._rule_decision(event, row, history)
        action = self.override[1] if self.override and event.arrival_order == self.override[0] else None
        if action in (EXISTING, SMALL, "WAIT"):
            return DecisionRecord("KEEP" if action == "WAIT" else "TRAIN", "OFFLINE_RESEARCH",
                                  "Paired registered action", preset_id=None if action == "WAIT" else action,
                                  reason_code="OFFLINE_R10")
        decision = super()._rule_decision(event, row, history)
        if self.policy == "small" and decision.decision == "TRAIN":
            decision.preset_id = SMALL
        return decision


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    replay.OUT = out
    replay.POINTS = (1, 7)
    replay.Replay = MultiPresetReplay
    cfg = read_json(CONFIG)
    preset = copy.deepcopy(cfg["fit_rule"]["presets"][0])
    assert preset["preset_id"] == EXISTING
    preset["preset_id"] = SMALL
    preset["params"]["max_iter"] = 100
    cfg["fit_rule"]["presets"].append(preset)
    cfg_path = out / "config.json"
    write_json(cfg_path, cfg)
    write_json(out / "protocol.json", {"config_sha256": sha(cfg_path), "frozen_sha256": sha(CONFIG),
                                      "code_sha256": sha(Path(__file__)), "points": replay.POINTS})
    # The previous copy helper uses a module-level constructor. Keep every branch on the same config.
    construct = replay.construct
    def configured(path, name, recorder, policy="rule", override=None, on_decision=None):
        return construct(path, name, recorder, policy, override, on_decision, config_path=cfg_path)
    replay.construct = configured
    base = out / "runs/reference"
    snapshots = []
    def capture(runner, event):
        runtime = replay.runtime_at_decision(runner)
        pair = {}
        for action in ("REFERENCE", "WAIT", EXISTING, SMALL):
            branch = out / "runs" / f"{event.event_id}-{action}"
            pair[action] = (branch, replay.copy_at_decision(runner, event, branch))
        assert all(row[1] == pair["REFERENCE"][1] for row in pair.values())
        snapshots.append((event, pair, runtime, random.getstate(), np.random.get_state()))
    with replay.FileAccessRecorder() as recorder:
        runner = configured(base, base.name, recorder, on_decision=capture)
        runner.prepare(resume=False)
        replay.finish(runner, base.name, recorder)
    frozen = replay.compare(REF, base)
    results = []
    for event, pair, runtime, py_rng, np_rng in snapshots:
        row = {"initial": pair["REFERENCE"][1], "arms": {}}
        for action, (path, summary) in pair.items():
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            branch = replay.restore_branch(path, base, runtime, event.arrival_order, action, summary)
            with branch.recorder:
                replay.complete_decision(branch, event)
                replay.finish(branch, branch.exp_dir.name, branch.recorder)
            row["arms"][action] = replay.utility(base, path, event.arrival_order)
            if action == "REFERENCE":
                row["copy_check"] = replay.compare(base, path)
        results.append(row)
        write_json(out / f"{event.event_id}.json", row)
    path = out / "runs/small-policy"
    with replay.FileAccessRecorder() as recorder:
        runner = configured(path, path.name, recorder, policy="small")
        runner.prepare(resume=False)
        replay.finish(runner, path.name, recorder)
    write_json(out / "result.json", {"frozen_check": frozen, "pairs": results,
              "policies": {"rule": replay.utility(base, base, 1), "small": replay.utility(base, path, 1)}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "harness")
    run(parser.parse_args().out.resolve())
