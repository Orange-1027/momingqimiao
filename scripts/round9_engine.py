"""Grouped, causal engine residual screen on already released development data."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from round9_harness import CONFIG, OUT, REF, sha, read_json, write_json, load_seal
from zhixun_engine.harness.live_stream import _peak_rss_mib
from zhixun_engine.tasks.engine_rul import round4, round5

WINDOW, MIN_POINTS, SEED = 30, 5, 91
ARMS = ("zero", "constant", "window", "same_condition")


def group_ids(ids):
    return np.asarray([round5.parse_sample_id(key)[0] for key in ids])


def split_groups(groups, folds, seed):
    stratified = defaultdict(list)
    for group in np.unique(groups):
        stratified[group.split("_")[0]].append(group)
    rng = np.random.default_rng(seed)
    parts = [set() for _ in range(folds)]
    for names in stratified.values():
        for index, name in enumerate(rng.permutation(names)):
            parts[index % folds].add(name)
    return [np.isin(groups, list(part)) for part in parts]


def designs(x, ids, fitted):
    settings = round5.settings_matrix(x)
    normalized = round5.condition_features(x, fitted)
    original = np.hstack((round5.window_summary_matrix(normalized, ids, width=WINDOW), settings))
    condition = round5.assign_conditions(x, fitted)
    sensors = normalized[:, :21]
    by_unit = defaultdict(list)
    for index, key in enumerate(ids):
        device, cycle = round5.parse_sample_id(key)
        by_unit[device].append((cycle, index))
    slopes = np.zeros_like(sensors)
    supported = np.zeros(len(ids), dtype=bool)
    for trajectory in by_unit.values():
        trajectory.sort()
        cycles, indices = np.asarray(trajectory).T
        for current in np.unique(condition[indices]):
            positions = np.flatnonzero(condition[indices] == current)
            matched_cycles = cycles[positions]
            starts = np.searchsorted(matched_cycles, matched_cycles - WINDOW + 1)
            for end, start in enumerate(starts):
                if end - start + 1 < MIN_POINTS:
                    continue
                fit = positions[start:end + 1]
                u = cycles[fit].astype(float)
                u -= u.mean()
                row = indices[positions[end]]
                slopes[row] = u @ sensors[indices[fit]] / (u @ u)
                supported[row] = True
    return original, slopes, supported


def statistics(error):
    positive = error[error > 0]
    return {"n": len(error), "rmse": float(np.sqrt(np.mean(error**2))),
            "overestimate_rate": float(np.mean(error > 0)),
            "positive_count": len(positive),
            "positive_p95": float(np.quantile(positive, .95)) if len(positive) else 0.,
            "positive_part_p95": float(np.quantile(np.maximum(error, 0), .95))}


def read_frozen(run):
    data, events = [], []
    start = 0
    for row in read_json(run / "result.json")["per_event"]:
        event = row["event_id"]
        path = run / "work/released" / f"{event}.json"
        release = read_json(path)
        e0, e2 = [load_seal(run, arm, event) for arm in ("E0", "E2")]
        assert release["sample_ids"] == e0["sample_ids"] == e2["sample_ids"]
        end = start + len(release["sample_ids"])
        events.append((event, slice(start, end), row["role"], sha(path)))
        data.append((release["sample_ids"], release["features"], release["labels"],
                     e0["values"], e2["values"]))
        start = end
    ids, x, y, e0, incumbent = map(np.concatenate, zip(*data, strict=True))
    return ids, x, y, e0, incumbent, events


def fit_ridge(x, y, weights):
    scaler = StandardScaler().fit(x, sample_weight=weights)
    model = Ridge(alpha=1).fit(scaler.transform(x), y, sample_weight=weights)
    return lambda design: model.predict(scaler.transform(design))


def weights_for(devices):
    _, indices, counts = np.unique(devices, return_inverse=True, return_counts=True)
    return 1. / counts[indices]


def evaluate(ids, y, e0, predictions, events):
    groups = group_ids(ids)
    subset = np.asarray([g.split("_")[0].upper() for g in groups])

    number = np.asarray([int(re.search(r"(\d+)$", g)[1]) for g in groups])
    dev = subset != "FD003"
    fit = ((subset == "FD002") & (number <= 182)) | ((subset == "FD004") & (number <= 174))
    visible = ((subset == "FD002") & (number <= 221)) | ((subset == "FD004") & (number <= 211))
    masks = {"pooled_dev": dev, "official_fit": fit,
             "official_validation": visible & ~fit, "outside_official_dev": dev & ~visible}
    masks.update({name: subset == name for name in np.unique(subset)})
    all_stats = {}
    for name, pred in predictions.items():
        error = pred - y
        metrics = {key: statistics(error[mask]) for key, mask in masks.items()}
        last = np.r_[groups[1:] != groups[:-1], True]
        metrics["dev_endpoints"] = statistics(error[dev & last])
        metrics["event"] = {}
        for event, index, role, _ in events:
            metrics["event"][event] = statistics(error[index])
            metrics["event"][event]["relative_e0"] = (
                metrics["event"][event]["rmse"] / statistics((e0-y)[index])["rmse"] - 1.)
        metrics["worst_relative_e0"] = max(metrics["event"], key=lambda key: metrics["event"][key]["relative_e0"])
        all_stats[name] = metrics
    return all_stats


def run(out, reference):
    out.mkdir(parents=True, exist_ok=False)
    started, cpu = time.perf_counter(), time.process_time()
    ids, x, y, e0, incumbent, events = read_frozen(reference)
    groups = group_ids(ids)
    dev = np.asarray([not name.lower().startswith("fd003") for name in groups])
    init = read_json(reference / "work/init_fit.json")["init_fit"]
    init_ids = np.asarray([r["sample_id"] for r in init])
    init_x = np.asarray([r["features"] for r in init])
    init_y = np.asarray([r["label"] for r in init])
    assert not set(group_ids(init_ids)) & set(groups)
    preset = read_json(CONFIG)["fit_rule"]["presets"][0]
    assert preset["official_anchor"] == .5
    params = preset["params"]
    outer = split_groups(groups, 3, SEED)
    predictions = {arm: incumbent.copy() for arm in ARMS}
    fold_records = []
    prefix_delta = 0.
    for outer_index, part in enumerate(outer):
        train = dev & ~part
        # Gate labels are only used in scoring. Partition gate devices across outer predictors.
        test = part
        assert not set(groups[train]) & set(groups[test])
        x_train, ids_train, y_train = x[train], ids[train], y[train]
        train_groups = groups[train]
        inner = split_groups(train_groups, 2, SEED + outer_index + 1)
        oof_hist = np.empty(len(y_train))
        fit_cpu = []
        for held in inner:
            assert not set(train_groups[held]) & set(train_groups[~held])
            then = time.process_time()
            payload = round5.fit_cond_temporal(
                features=np.concatenate((init_x, x_train[~held])),
                labels=np.concatenate((init_y, y_train[~held])),
                sample_ids=np.concatenate((init_ids, ids_train[~held])), params=params)
            oof_hist[held] = round5.predict_cond_temporal(payload, x_train[held], ids_train[held])
            fit_cpu.append(time.process_time() - then)
        then = time.process_time()
        partition = round5.fit_condition_model(np.concatenate((init_x, x_train)),
                                                n_conditions=params["n_conditions"])
        a, b, support = designs(x_train, ids_train, partition)
        av, bv, valid_support = designs(x[test], ids[test], partition)
        sample_cycles = np.asarray([round5.parse_sample_id(key)[1] for key in ids[test]])
        prefix = sample_cycles <= 30
        ap, bp, sp = designs(x[test][prefix], ids[test][prefix], partition)
        assert np.array_equal(sp, valid_support[prefix])
        prefix_delta = max(prefix_delta, float(np.max(np.abs(ap-av[prefix]))),
                           float(np.max(np.abs(bp-bv[prefix]))))
        residual = y_train - (.5 * e0[train] + .5 * oof_hist)
        weights = weights_for(train_groups)
        constant = .5 * np.average(residual, weights=weights)
        corrections = {
            "constant": np.full(test.sum(), constant),
            "window": fit_ridge(a, residual, weights)(av),
            "same_condition": np.where(valid_support,
                fit_ridge(np.hstack((a, b))[support], residual[support],
                          weights_for(train_groups[support]))(np.hstack((av, bv))), 0.),
        }
        for arm, values in corrections.items():
            predictions[arm][test] = np.maximum(0, incumbent[test] + values)
        fold_records.append({"outer": outer_index, "train_devices": sorted(set(train_groups)),
                             "test_devices": sorted(set(groups[test])),
                             "inner_held_devices": [sorted(set(train_groups[h])) for h in inner],
                             "constant": float(constant), "trend_test_support": int(valid_support.sum()),
                             "crossfit_train_predict_cpu_seconds": fit_cpu,
                             "residual_and_design_cpu_seconds": time.process_time() - then,
                             "unanchored_oof_rmse": statistics(oof_hist-y_train)["rmse"],
                             "anchored_oof_rmse": statistics(-residual)["rmse"]})
    assert prefix_delta < 1e-9
    scores = evaluate(ids, y, e0, predictions, events)
    zero, window, trend = (scores[name] for name in ("zero", "window", "same_condition"))
    metric = lambda row, group, name="rmse": row[group][name]
    worst = lambda row: row["event"][row["worst_relative_e0"]]["relative_e0"]
    checks = {
        "pooled_gain": metric(zero, "pooled_dev") - metric(trend, "pooled_dev") >= .5,
        "beats_window": metric(window, "pooled_dev") > metric(trend, "pooled_dev"),
        "fd003_overestimate": metric(zero, "FD003", "overestimate_rate") - metric(trend, "FD003", "overestimate_rate") >= .01,
        "fd003_tails": all(metric(trend, "FD003", key) <= metric(zero, "FD003", key)
                           for key in ("positive_p95", "positive_part_p95")),
        "outside_gain": metric(trend, "outside_official_dev") < metric(zero, "outside_official_dev"),
        "worst_event": worst(trend) <= worst(zero),
        "peak_rss": _peak_rss_mib() <= 2048,
    }
    np.savez_compressed(out / "predictions.npz", ids=ids, truth=y, official=e0, **predictions)
    write_json(out / "result.json", {"scope": "A_SIMULATED / offline grouped screen",
               "base": "Frozen per-event E2 plus OOF-anchored residual. Outer dev folds reuse previously released events, so screen is not an online replay.",
               "events": {key: digest for key, _, _, digest in events},
               "folds": fold_records, "metrics": scores, "checks": checks,
               "shadow_eligible_on_metrics": all(checks.values()), "prefix_max_abs_delta": prefix_delta,
               "wall_seconds": time.perf_counter() - started,
               "cpu_seconds": time.process_time() - cpu, "peak_rss_mib": _peak_rss_mib(),
               "predictions_sha256": sha(out / "predictions.npz")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "engine")
    parser.add_argument("--reference", type=Path, default=REF)
    args = parser.parse_args()
    run(args.out, args.reference)


