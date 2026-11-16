"""Paired whole-engine bootstrap for the bounded-anchor risk tradeoff."""

from collections import defaultdict

import numpy as np

from round6_audit import load_seal
from run_round7 import OUT, read_json, write_json


def evaluate():
    runs = OUT / "runs"
    control = runs / "engine-budget"
    bounded = runs / "engine-bounded"
    rng = np.random.default_rng(733)
    dev = defaultdict(list)
    gate = []
    for item in read_json(control / "result.json")["per_event"]:
        event = item["event_id"]
        released = read_json(control / "work/released" / (event + ".json"))
        seals = [load_seal(directory, arm, event) for directory, arm in
                 ((control, "E0"), (control, "E2"), (bounded, "E2"))]
        ids = released["sample_ids"]
        assert all(seal["sample_ids"] == ids for seal in seals)
        truth = np.asarray(released["labels"])
        errors = np.asarray([seal["values"] for seal in seals]) - truth
        indices = defaultdict(list)
        for i, key in enumerate(ids):
            indices[key.rsplit("c", 1)[0]].append(i)
        for unit, positions in indices.items():
            e = errors[:, positions]
            values = [len(positions), *np.sum(e**2, axis=1), *np.sum(e > 0, axis=1)]
            if item["role"] == "candidate_gate":
                gate.append(values)
            else:
                dev[unit.split("_")[0]].append(values)

    def totals(rows):
        table = np.asarray(rows, dtype=float)
        return table[rng.integers(len(table), size=(4000, len(table)))].sum(axis=1)

    def quantiles(values):
        return np.quantile(values, [.025, .5, .975]).tolist()

    dev_total = sum(totals(rows) for rows in dev.values())
    gate_total = totals(gate)
    write_json(OUT / "engine-uncertainty.json", {
        "method": "Paired 4000-replicate whole-unit bootstrap, stratified by subset on dev; conditional on trained trajectories and observed flow",
        "seed": 733, "dev_units": {key: len(rows) for key, rows in dev.items()},
        "fd003_units": len(gate),
        "dev_rmse_delta_bounded_minus_budget": quantiles(
            np.sqrt(dev_total[:, 3] / dev_total[:, 0]) - np.sqrt(dev_total[:, 2] / dev_total[:, 0])),
        "fd003_overestimate_delta_pp_bounded_minus_budget": quantiles(
            100 * (gate_total[:, 6] - gate_total[:, 5]) / gate_total[:, 0]),
        "fd003_overestimate_delta_pp_bounded_minus_static": quantiles(
            100 * (gate_total[:, 6] - gate_total[:, 4]) / gate_total[:, 0]),
    })


if __name__ == "__main__":
    evaluate()
