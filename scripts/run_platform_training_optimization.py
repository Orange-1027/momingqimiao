"""Compare bounded sample priorities using R11 checkpoints and public data only."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "platform_sdk"))
sys.path.insert(0, str(ROOT / "src"))

from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset
from offline_smoke import PACKAGES, LEARNING_RATES, compare_report_scores, score_predictions
from round_decision import public_gate
from zhixun_engine.adapters.experiment.swanlab import log_new
import numpy as np

ARMS = {
    "A": ["class_balance", "boundary_priority"],
    "B": ["bearing_balance", "absolute_error_priority"],
    "C": ["overestimate_priority", "two_tail_priority"],
}
REFINEMENT_ARMS = {
    "A": ["double_rate", "quadruple_rate", "boundary_double_rate"],
    "B": ["half_rate", "double_rate", "bearing_balance_half_rate"],
    "C": ["half_rate", "double_rate", "nasa_leverage", "nasa_leverage_half_rate"],
}
ARM_OVERRIDES = {
    "half_rate": ("control", .5),
    "double_rate": ("control", 2),
    "quadruple_rate": ("control", 4),
    "boundary_double_rate": ("boundary_priority", 2),
    "bearing_balance_half_rate": ("bearing_balance", .5),
    "nasa_leverage_half_rate": ("nasa_leverage", .5),
}
PRIMARY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}
SUPPORT_FLOOR = 20
MAX_CLASS_RECALL_DROP = .02
MAX_GROUP_RMSE_INCREASE = .02


def write_json(path, payload):
    with path.open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def load_split(path, model):
    data = read_dataset(path, model.meta["task"], model.meta["classes"], model.meta["paths"])
    with path.open(encoding="utf-8") as file:
        metadata = [json.loads(line)["meta"] for line in file if line.strip()]
    if len(metadata) != len(data["y"]):
        raise ValueError("metadata rows do not match data")
    return data, metadata


def group_keys(task, metadata):
    if task == "B":
        return np.array([row["bearing"] for row in metadata])
    return np.array([f"{row['source_subset']}/{row['unit']}" for row in metadata])


def development_folds(task, metadata):
    if task == "A":
        order = np.argsort([int(row["source_index"]) for row in metadata], kind="stable")
        for start, stop in zip((.55, .70, .85), (.70, .85, 1.0)):
            yield order[:int(start * len(order))], order[int(start * len(order)):int(stop * len(order))]
        return
    groups = group_keys(task, metadata)
    strata = {}
    for group in sorted(set(groups)):
        stratum = group.split("_")[0] if task == "B" else group.split("/")[0]
        strata.setdefault(stratum, []).append(group)
    for part in range(3):
        held = [group for units in strata.values() for group in units[part::3]]
        mask = np.isin(groups, held)
        yield np.flatnonzero(~mask), np.flatnonzero(mask)


def weighted_rows(weights, seed):
    """Systematic resampling keeps the same row and Adam-step budgets."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 913]))
    order = rng.permutation(len(weights))
    edges = np.cumsum(weights[order])
    points = (rng.random() + np.arange(len(weights))) * (edges[-1] / len(weights))
    return np.sort(order[np.searchsorted(edges, points, side="right")])


def priority_weights(arm, task, y, predicted, metadata):
    if arm in ("class_balance", "bearing_balance"):
        group = y if task == "A" else group_keys(task, metadata)
        _, index, counts = np.unique(group, return_inverse=True, return_counts=True)
        weights = counts[index].astype(float) ** -.5
        return np.clip(weights / weights.mean(), .75, 1.5)
    if arm == "boundary_priority":
        return .75 + .75 * (1 - predicted[np.arange(len(y)), y])
    error = predicted - y
    if arm == "nasa_leverage":
        severity = np.where(error < 0, -error / 13, error / 10)
        threshold = float(np.quantile(severity, .95))
        return 1 + np.expm1(np.clip(severity - threshold, 0, np.log(4)))
    scale = max(float(np.quantile(np.abs(error), .90)), 1.0)
    if arm == "absolute_error_priority":
        # Tilt toward ordinary hard rows without weighting the extreme tail more heavily.
        return 1 + .35 * np.clip(np.abs(error) / scale, 0, 1)
    positive = .25 * np.clip(error / scale, 0, 1)
    negative = .125 * np.clip(-error / scale, 0, 1) if arm == "two_tail_priority" else 0
    return 1 + positive + negative


def fit_arm(task, arm, parent_path, data, metadata, indices):
    model = Model.load(parent_path)
    sampler_policy, rate_factor = ARM_OVERRIDES.get(arm, (arm, 1))
    model.meta["learning_rate"] = LEARNING_RATES[task] * rate_factor
    x, y = data["x"][indices], data["y"][indices]
    if sampler_policy == "control":
        sampler = np.arange(len(indices))
    else:
        weights = priority_weights(sampler_policy, task, y, model.predict(x), [metadata[i] for i in indices])
        sampler = weighted_rows(weights, model.meta["seed"])
    model.fit(x[sampler], y[sampler], 1)
    return model, len(set(sampler))


def predictions(task, model, x):
    values = model.predict(x)
    return values.argmax(axis=1) if task == "A" else values


def metric_set(task, y, predicted, metadata, classes):
    scores = score_predictions(task, y, predicted, len(classes))
    if task == "A":
        scores["classes"] = {}
        for index, name in enumerate(classes):
            mask = y == index
            support = int(mask.sum())
            scores["classes"][name] = {"support": support,
                "recall": float((predicted[mask] == index).mean()) if support else None}
        return scores
    error = predicted - y
    group = group_keys(task, metadata)
    scores["devices"] = {key: float(np.sqrt(np.mean(error[group == key] ** 2))) for key in sorted(set(group))}
    scores["equal_device_rmse"] = float(np.mean(list(scores["devices"].values())))
    scores["overestimate_p95"] = float(np.quantile(np.maximum(error, 0), .95))
    scores["underestimate_p95"] = float(np.quantile(np.maximum(-error, 0), .95))
    if task == "B":
        scores["condition_rmse"] = {}
        for condition in sorted({key.split("_")[0] for key in group}):
            values = [value for key, value in scores["devices"].items() if key.split("_")[0] == condition]
            scores["condition_rmse"][condition] = float(np.mean(values))
    return scores


def risk_guard(task, before, after):
    if task == "A":
        return all(row["recall"] >= before["classes"][key]["recall"] - MAX_CLASS_RECALL_DROP
                   for key, row in after["classes"].items() if row["support"] >= SUPPORT_FLOOR)
    if task == "B":
        return (after["equal_device_rmse"] <= before["equal_device_rmse"]
                and all(value <= before["condition_rmse"][key] * (1 + MAX_GROUP_RMSE_INCREASE)
                        for key, value in after["condition_rmse"].items()))
    return all(after[key] <= before[key] * (1 + MAX_GROUP_RMSE_INCREASE)
               for key in ("overestimate_p95", "underestimate_p95"))


def run_task(task, package, output, reference, arms):
    parent_path = package / "checkpoint.npz"
    parent = Model.load(parent_path)
    classes = parent.meta["classes"]
    train, train_meta = load_split(package / "public/train.jsonl", parent)
    indices_list = []
    arm_predictions = {arm: [] for arm in ["control", *arms]}
    coverage = {arm: [] for arm in arm_predictions}
    for fit, held in development_folds(task, train_meta):
        if not len(fit) or not len(held) or set(fit) & set(held):
            raise ValueError("invalid development split")
        indices_list.append(held)
        for arm in arm_predictions:
            model, unique = fit_arm(task, arm, parent_path, train, train_meta, fit)
            assert model.meta["steps"] == parent.meta["steps"] + (len(fit) + model.meta["batch_size"] - 1) // model.meta["batch_size"]
            arm_predictions[arm].append(predictions(task, model, train["x"][held]))
            coverage[arm].append({"fit_rows": len(fit), "distinct_fit_rows": unique, "score_rows": len(held)})
    indices = np.concatenate(indices_list)
    y = train["y"][indices]
    meta = [train_meta[i] for i in indices]
    dev = {arm: metric_set(task, y, np.concatenate(values), meta, classes) for arm, values in arm_predictions.items()}
    dev_gate = {}
    for arm in arms:
        directions = [public_gate(task, score_predictions(task, train["y"][held], control, len(classes)),
                                   score_predictions(task, train["y"][held], candidate, len(classes)))
                      for held, control, candidate in zip(indices_list, arm_predictions["control"], arm_predictions[arm], strict=True)]
        dev_gate[arm] = {"pooled_guard": public_gate(task, dev["control"], dev[arm]),
                         "risk_guard": risk_guard(task, dev["control"], dev[arm]),
                         "folds_passing": sum(directions)}
    eligible = [arm for arm, gate in dev_gate.items()
                if gate["pooled_guard"] and gate["risk_guard"] and gate["folds_passing"] >= 2]
    sign = -1 if task == "A" else 1
    selected = min(eligible, key=lambda arm: sign * dev[arm][PRIMARY[task]], default=None)

    full = np.arange(len(train["y"]))
    candidates = {"control": fit_arm(task, "control", parent_path, train, train_meta, full)[0]}
    if selected:
        candidates[selected], distinct = fit_arm(task, selected, parent_path, train, train_meta, full)
        if candidates[selected].meta["steps"] != candidates["control"].meta["steps"]:
            raise AssertionError("unequal Adam budgets")
    else:
        distinct = None
    write_json(output / f"{task}-development-lock.json", {"development": dev, "gates": dev_gate,
               "coverage": coverage, "selected_arm": selected, "fit_sha256": train["sha256"],
               "selected_distinct_full_fit_rows": distinct})

    # Load the public scoring projection only after the contender was locked.
    validation, validation_meta = load_split(package / "public/validation.jsonl", parent)
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("public training and scoring sample overlap")
    if task != "A" and set(group_keys(task, train_meta)) & set(group_keys(task, validation_meta)):
        raise ValueError("public training and scoring devices overlap")
    public = {}
    for arm, model in {"parent": parent, **candidates}.items():
        public[arm] = metric_set(task, validation["y"], predictions(task, model, validation["x"]),
                                 validation_meta, classes)
    parity = {arm: compare_report_scores(task, public[arm], reference[key])
              for arm, key in (("parent", "public_parent"), ("control", "public_candidate"))}
    if not all(field["passed"] for side in parity.values() for field in side.values()):
        raise ValueError(f"{task}: R11 round-one report reference failed")
    confirmed = bool(selected and all(public_gate(task, public[comparison], public[selected])
                      and risk_guard(task, public[comparison], public[selected]) for comparison in ("parent", "control")))
    candidate_sha = None
    if selected:
        checkpoint = output / f"{task}-{selected}.npz"
        candidates[selected].save(checkpoint)
        candidate_sha = checkpoint_digest(checkpoint)
        reloaded = Model.load(checkpoint)
        np.testing.assert_array_equal(predictions(task, reloaded, validation["x"]),
                                      predictions(task, candidates[selected], validation["x"]))
        for key in ("mean", "scale"):
            np.testing.assert_array_equal(getattr(reloaded, key), getattr(parent, key))
        if reloaded.meta["steps"] != candidates["control"].meta["steps"]:
            raise AssertionError("reloaded candidate step mismatch")
    return {"development": dev, "gates": dev_gate, "selected_arm": selected,
            "public_confirmed": confirmed, "public": public, "reference_parity": parity,
            "validation_sha256": validation["sha256"], "parent_sha256": checkpoint_digest(parent_path),
            "reference_steps": candidates["control"].meta["steps"], "candidate_sha256": candidate_sha}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="allocated system SwanLab experiment directory")
    parser.add_argument("--refinement", action="store_true", help="test step size and NASA-tail priorities")
    args = parser.parse_args()
    baseline, output = args.baseline.resolve(), args.output.resolve()
    ref_bytes = args.reference.read_bytes()
    reference = json.loads(ref_bytes)
    arms = REFINEMENT_ARMS if args.refinement else ARMS
    write_json(output / "protocol.json", {"evidence_class": "A_SIMULATED", "arms": arms,
               "arm_overrides": ARM_OVERRIDES if args.refinement else {},
               "split": {"A": "three disjoint forward windows after 55/70/85% prefixes",
                         "B": "three whole-bearing folds stratified by documented working condition",
                         "C": "three whole-engine folds stratified by source subset"},
               "min_passing_folds": 2, "same_adam_steps": True,
               "risk": {"class_support": SUPPORT_FLOOR, "class_recall_max_drop": MAX_CLASS_RECALL_DROP,
                        "group_or_tail_max_relative_increase": MAX_GROUP_RMSE_INCREASE},
               "public_scoring": "freeze at most one contender per task before reading validation",
               "reference_sha256": hashlib.sha256(ref_bytes).hexdigest()})
    started = perf_counter()
    tasks = {}
    for task, name in PACKAGES.items():
        tasks[task] = run_task(task, baseline / name, output, reference["tasks"][task][0], arms[task])
        print(f"{task}: {tasks[task]['selected_arm']}, confirmed={tasks[task]['public_confirmed']}", flush=True)
    result = {"evidence_class": "A_SIMULATED", "tasks": tasks, "seconds": perf_counter() - started,
              "gateway_calls": 0, "official_trials": 0}
    write_json(output / "result.json", result)
    log_new(output.name, output, mode="offline", config={
        "dataset": "A/B/C", "data_scope": "A_SIMULATED", "group": "r11-public-optimization",
        "job_type": "paired_frozen_continuation", "runtime_seconds": result["seconds"],
        "conclusion": "Matched-budget training priority and official public reference check.",
    }, tags=["r11", "A_SIMULATED"], description="Fixed-budget continuation selection.", emit=lambda swan: swan.log(
        {f"{task}/public_confirmed": int(item["public_confirmed"]) for task, item in tasks.items()}, step=1))


if __name__ == "__main__":
    main()
