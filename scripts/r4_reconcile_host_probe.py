"""Reconcile two R3 probe logs with two independently exported parent checkpoints."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "platform_sdk"))
from baselines.model import Model, checkpoint_digest
from lineage import optimizer_sha256
from offline_smoke import stderr_events


def events(log):
    selected = [row for row in stderr_events(log) if row["event"].startswith("r3_")]
    assert len(selected) == len({row["event"] for row in selected}), "pass one log per round"
    return {row["event"]: row for row in selected}


def identity(path, declared):
    observed = checkpoint_digest(path).removeprefix("sha256:")
    assert observed == declared["checkpoint_sha256"], "exported checkpoint differs from host declaration"
    model = Model.load(path)
    return {**declared, "steps": model.meta["steps"], "optimizer_sha256": optimizer_sha256(model)}


def reconcile(first, second, first_model, second_model):
    a, b = events(first), events(second)
    before, after = a["r3_projection"], b["r3_projection"]
    assert before["dataset"] == after["dataset"] == "A" and before["round"] + 1 == after["round"]
    state = a["r3_state_receipt"]
    readback = b["r3_state_readback"]
    assert state["host_state_sha256"] == readback["mounted_host_state_sha256"]
    assert state["probe_sha256"] == readback["prior_probe_sha256"]
    assert a["r3_ack"]["ack"]["accepted"] and b["r3_ack"]["ack"]["accepted"]
    assert a["r3_ack"]["expected_next_parent"] == after["parent"]
    matching = identity(first_model, before["parent"])
    assert identity(second_model, after["parent"]) == matching, "KEEP parent changed"
    for round_ in (a, b):
        assert round_["r3_gateway_receipt"]["call_id"]
        assert round_["r3_candidate_receipt"]["summary"]["metrics"]
    return {"pass": True, "parent_keep_identity": matching,
            "rounds": [before["round"], after["round"]],
            "resource_limits": [before["resource_limits"], after["resource_limits"]],
            "state_readback": readback, "round1_state_receipt": state,
            "candidate_summary_fields": [sorted(r["r3_candidate_receipt"]["summary"]["metrics"]) for r in (a, b)],
            "gateway_call_ids": [r["r3_gateway_receipt"]["call_id"] for r in (a, b)],
            "evidence_class": "RECONCILED_INPUTS_REQUIRE_EXTERNAL_PROVENANCE"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first-log", "second-log", "first-checkpoint", "second-checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = reconcile(args.first_log, args.second_log, args.first_checkpoint, args.second_checkpoint)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
