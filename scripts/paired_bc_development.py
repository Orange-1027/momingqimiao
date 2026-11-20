"""Fixed-step offline development replay on published or already released B/C evidence."""
import argparse
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from bc_batch9_independent import frozen
from next_stage_preflight import ROOT, read, save, sha, sdk_predict
from baselines.data import read_dataset
from baselines.model import Model
from lineage import optimizer_sha256
from round13_bearing import continuation_fit

EXP = ROOT / "outputs/experiments"
CACHE = EXP / "d5r13/engine/cache/released_rows.npz"


def projection(root, task, split, model):
    package = "cpu-b-rul-20261110-v1" if task == "B" else "cpu-c-guide-20261110-v1"
    path = root / package / "public" / (split + ".jsonl")
    rows = [__import__("json").loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    parsed = read_dataset(path, "regression", expected_paths=model.meta["paths"])
    return rows, parsed["x"], parsed["y"], sha(path)


def report(target, prediction):
    error = prediction - target
    positive, negative = error[error > 0], -error[error < 0]
    return {"n": len(error), "rmse": float(np.sqrt(np.mean(error ** 2))),
            "overrate": float(np.mean(error > 0)), "underrate": float(np.mean(error < 0)),
            "over_p95": float(np.quantile(positive, .95)) if len(positive) else None,
            "under_p95": float(np.quantile(negative, .95)) if len(negative) else None}


def candidate(parent, path, x, y, ids, steps, rate, arm, task, recent=None):
    model = Model.load(parent)
    before = optimizer_sha256(model)
    start = model.meta["steps"]
    size = model.meta["batch_size"] * steps
    rng = np.random.default_rng(42)
    order = rng.choice(len(x), size, replace=False)
    if arm == "E3" and task == "C":
        recent_idx = np.flatnonzero(recent)
        older_idx = np.flatnonzero(~recent)
        quota = min(len(recent_idx), size // 2)
        order = np.r_[rng.choice(recent_idx, quota, replace=False),
                      rng.choice(older_idx, size - quota, replace=False)]
    fit_x, fit_y = x[order], y[order]
    model.meta["learning_rate"] = rate
    if arm == "E3" and task == "B":
        parent_logits = model.forward(model.normalized(fit_x))[1][:, 0].copy()
        continuation_fit(model, fit_x, fit_y, epochs=1, sampler="row", unit_index=None,
                         freeze="full", anchor_lambda=1.0, parent_logits=parent_logits)
    else:
        model.fit(fit_x, fit_y, 1)
    assert model.meta["steps"] == start + steps
    model.save(path)
    reloaded = Model.load(path)
    assert optimizer_sha256(reloaded) == optimizer_sha256(model) != before
    assert np.array_equal(reloaded.mean, Model.load(parent).mean)
    assert np.array_equal(reloaded.scale, Model.load(parent).scale)
    return reloaded, {"checkpoint_sha256": sha(path), "parent_sha256": sha(parent),
                      "optimizer_start": before, "optimizer_final": optimizer_sha256(reloaded),
                      "initial_steps": start, "final_steps": start + steps, "lr": rate, "seed": 42,
                      "batch": model.meta["batch_size"], "eligible_rows": len(x),
                      "fit_ids": ids[order].tolist()}


def bearing(root, output, parent=None):
    if parent is None:
        parent, _ = frozen("B")
    model = Model.load(parent)
    train, train_x, train_y, train_sha = projection(root, "B", "train", model)
    valid, valid_x, valid_y, valid_sha = projection(root, "B", "validation", model)
    rows = train + valid
    x, y = np.vstack((train_x, valid_x)), np.r_[train_y, valid_y]
    devices = np.array([row["meta"]["bearing"] for row in rows])
    ids = np.array([row["id"] for row in rows])
    old_fit = np.isin(devices, ["Bearing1_1", "Bearing1_2", "Bearing2_1"])
    old_eval = np.isin(devices, ["Bearing1_3", "Bearing2_2", "Bearing2_3"])
    results = {}
    for held in ("Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4"):
        target = devices == held
        test = old_eval | target
        augmented = old_fit | (np.char.startswith(devices, "Bearing3_") & ~target)
        assert not np.any(augmented & test)
        group = {}
        for arm in ("E0", "E1", "E2", "E3"):
            fit = old_fit if arm == "E1" else augmented
            path = output / f"B-{held}-{arm}.npz"
            fitted, record = (model, {"checkpoint_sha256": sha(parent)}) if arm == "E0" else candidate(
                parent, path, x[fit], y[fit], ids[fit], 6, .0003, arm, "B")
            sdk_path = parent if arm == "E0" else path
            pred = fitted.predict(x[test])
            sample = int(np.flatnonzero(test)[0])
            assert abs(sdk_predict(sdk_path, "B", "regression", rows[sample]["inputs"])["value"] - pred[0]) < 1e-9
            slices = {name: report(y[test][devices[test] == name], pred[devices[test] == name])
                      for name in sorted(set(devices[test]))}
            group[arm] = {**record, "device": slices, "40hz": slices[held],
                          "35hz": slices["Bearing1_3"],
                          "37_5hz": report(y[test][np.char.startswith(devices[test], "Bearing2")],
                                           pred[np.char.startswith(devices[test], "Bearing2")])}
        results[held] = group
    return {"unit": "minutes", "results": results, "public_sha256": [train_sha, valid_sha],
            "fit_policy": "six full updates, 34D official inputs; held root excluded from candidate FIT only"}


def engine(root, output, parent=None):
    if parent is None:
        parent, _ = frozen("C")
    model = Model.load(parent)
    with np.load(CACHE, allow_pickle=False) as archive:
        x, y, units, ids, source = (archive[key] for key in ("x", "y", "units", "ids", "source"))
    published, old_x, old_y, old_sha = projection(root, "C", "validation", model)
    old = np.array([row["meta"]["source_subset"] == "FD001" for row in published])
    assert set(np.unique(source)) == set(range(14))
    domains = np.array([unit[:5].upper() for unit in units])
    results = {}
    combined = {arm: [] for arm in ("E0", "E1", "E2", "E3")}
    for event in range(2, 13):
        test = source == event
        older = source < event - 1
        augmented = source < event
        assert set(units[augmented]).isdisjoint(set(units[test]) | set(units[source == 13]))
        group = {}
        for arm in combined:
            fit = older if arm == "E1" else augmented
            path = output / f"C-event{event:02}-{arm}.npz"
            fitted, record = (model, {"checkpoint_sha256": sha(parent)}) if arm == "E0" else candidate(
                parent, path, x[fit], y[fit], ids[fit], 40, .0002, arm, "C", source[fit] == event - 1)
            prediction = fitted.predict(x[test])
            combined[arm].append(prediction)
            gate = source == 13
            group[arm] = {**record, "next": report(y[test], prediction),
                          "FD001_public_validation": report(old_y[old], fitted.predict(old_x[old])),
                          "FD003_historical_gate": report(y[gate], fitted.predict(x[gate]))}
        results[event] = group
    target = np.concatenate([y[source == event] for event in results])
    domain = np.concatenate([domains[source == event] for event in results])
    pooled = {}
    for arm, parts in combined.items():
        pred = np.concatenate(parts)
        pooled[arm] = {"overall": report(target, pred),
                       "by_fd": {name: report(target[domain == name], pred[domain == name])
                                 for name in ("FD002", "FD004")},
                       "by_stage": {name: report(target[mask], pred[mask]) for name, mask in
                                    (("lt30", target < 30), ("30to99", (target >= 30) & (target < 100)),
                                     ("ge100", target >= 100))}}
    return {"unit": "cycles", "results": results, "pooled_forward": pooled, "cache_sha256": sha(CACHE),
            "old_domain_public_sha256": old_sha, "policy": "reset from frozen parent at each event; latest release excluded from E1"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.startswith("bc-paired-") or not args.run.replace("-", "").isalnum():
        parser.error("invalid run name")
    output = EXP / args.run
    output.mkdir()
    for task, function in (("B", bearing), ("C", engine)):
        save(output / f"{task}-result.json", function(args.baseline_root, output))
    save(output / "execution.json", {"scope": "DEVELOPMENT_REPLAY", "locked_raw_opened": False,
          "sources": {name: sha(ROOT / name) for name in ("scripts/paired_bc_development.py",
           "scripts/round13_bearing.py", "platform_sdk/baselines/model.py", "platform_sdk/contest_submission.py")}})


if __name__ == "__main__":
    main()
