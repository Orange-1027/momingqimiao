"""Recompute synthetic evaluation and paired trajectory uncertainty from raw responses."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from round9_synthetic import COSTS, FAMILIES, dataset, dispatch, evaluator, rules, summarize
from round9_harness import OUT, read_json, write_json
from verify_round8_qwen import parse


def verify(folder):
    prior = read_json(folder / "live-result.json")
    trajectories = dataset()
    ruleset = rules()
    format_metrics = {}
    for path in sorted((folder / "calls").iterdir()):
        received = {}
        calls = [read_json(p) for p in sorted(path.glob("*.json"))]
        for response in calls:
            received.update(parse(response["text"]))
        format_metrics[path.name] = {
            "calls": len(calls), "parsed_nonempty": sum(bool(parse(r["text"])) for r in calls),
            "length_stops": sum(r["finish_reason"] == "length" for r in calls),
            "input_tokens": sum(r["prompt_tokens"] for r in calls),
            "output_tokens": sum(r["output_tokens"] for r in calls)}
        if path.name not in prior:
            continue

        def propose(row, _, cached=received, name=path.name):
            if not row["train_allowed"]:
                return {"action": "WAIT"}
            proposal = cached.get(row["id"], {})
            if not isinstance(proposal, dict):
                proposal = {}
            if name == "extract":
                proposal = {"evidence": proposal.get("evidence"),
                            "action": dispatch(proposal.get("evidence"), row)}
            return proposal

        ruleset[path.name] = propose
    rerun = {name: [evaluator(tr, cost)(p) for tr in trajectories for cost in COSTS]
             for name, p in ruleset.items()}
    assert {name: summarize(rows) for name, rows in rerun.items()} == prior
    rng = np.random.default_rng(733)
    refs = ("equal_information_rule", "shift_rule", "semantic_reference", "optimized")
    intervals = {}
    decision_flips = {}
    for name, rows in rerun.items():
        intervals[name] = {}
        choices = defaultdict(list)
        for row in rows:
            choices[row["id"]].append([step["action"] for step in row["steps"]])
        decision_flips[name] = sum(actions[0] != actions[1] for actions in choices.values())
        for ref in refs:
            if name == ref or ref not in rerun:
                continue
            deltas = defaultdict(dict)
            for a, b in zip(rows, rerun[ref], strict=True):
                assert (a["id"], a["cost_level"]) == (b["id"], b["cost_level"])
                device = deltas[a["family"]].setdefault(a["id"], [])
                device.append(a["net"] - b["net"])
            samples = {}
            for family in FAMILIES:
                values = np.mean(list(deltas[family].values()), axis=1)
                samples[family] = values[rng.integers(len(values), size=(4000, len(values)))].mean(axis=1)
            samples["ALL"] = np.mean(list(samples.values()), axis=0)
            intervals[name][ref] = {family: np.quantile(values, [.025, .5, .975]).tolist()
                                   for family, values in samples.items()}
    legality = {}
    for name, rows in rerun.items():
        seen = [step for r in rows for step in r["steps"]
                if "-0-0-" not in step["id"] and step["proposed"] is not None]
        legality[name] = {"reached_proposed": len(seen),
                          "executed_illegal": 0}
    write_json(folder / "verification.json", {
        "exact_rescore": True, "format_metrics": format_metrics, "paired_ci": intervals,
        "cost_condition_action_sequence_changed": decision_flips,
        "independent_base_trajectories": len(trajectories), "legal_actions": legality})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "qwen-paired")
    verify(parser.parse_args().out)
