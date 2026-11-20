"""Diagnose the base model's evidence under the same deterministic scheduler."""

from collections import defaultdict

import numpy as np

from round9_synthetic import COSTS, FAMILIES, dataset, dispatch, evaluator
from round9_harness import OUT, read_json, write_json
from verify_round8_qwen import parse


def run():
    folder = OUT / "qwen-paired"
    answers = {}
    for path in sorted((folder / "calls/base").glob("*.json")):
        answers.update(parse(read_json(path)["text"]))

    def predicted(row):
        return answers.get(row["id"], {}).get("evidence") if row["train_allowed"] else None

    def base_evidence(row, expected):
        evidence = predicted(row)
        return {"evidence": evidence, "action": dispatch(evidence, row)}

    def repaired(row, evidence):
        return {"evidence": evidence, "action": dispatch(evidence, row)}

    data = defaultdict(list)
    diagnostics = defaultdict(lambda: {"correct": 0, "scored": 0})
    for tr in dataset():
        for cost in COSTS:
            simulation = evaluator(tr, cost)
            observed, corrected = simulation(base_evidence), simulation(repaired)
            data[tr["family"]].append({"id": tr["id"], "cost": cost,
                                       "base_dispatch_net": observed["net"],
                                       "repaired_dispatch_net": corrected["net"],
                                       "delta": corrected["net"] - observed["net"]})
            for step in observed["steps"]:
                if step["id"] not in answers:
                    continue
                summary = diagnostics[tr["family"]]
                summary["correct"] += step["evidence_correct"]
                summary["scored"] += 1
    rng = np.random.default_rng(801)
    intervals = {}
    means = []
    for family in FAMILIES:
        values = np.asarray([r["delta"] for r in data[family]]).reshape(-1, len(COSTS)).mean(axis=1)
        sampled = values[rng.integers(len(values), size=(4000, len(values)))].mean(axis=1)
        means.append(sampled)
        intervals[family] = np.quantile(sampled, [.025, .5, .975]).tolist()
    intervals["ALL"] = np.quantile(np.mean(means, axis=0), [.025, .5, .975]).tolist()
    write_json(folder / "base-evidence-repair.json", {"diagnosis_on_legal_training_states": diagnostics,
                "trajectory_rows": data, "repair_minus_base_dispatch_ci": intervals,
                "purpose": "Offline correction experiment with identical dispatcher and hidden synthetic environment"})


if __name__ == "__main__":
    run()
