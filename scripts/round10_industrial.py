"""Forward gas diagnosis and grouped bearing and engine mechanism screens."""

import argparse
import os
from pathlib import Path
from statistics import mean
import time

import numpy as np
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import StandardScaler

from round6_bearing import LOO, SOURCE_TRAIN, measures
from round7_bearing import load, AMPLITUDE
from round9_engine import (CONFIG, REF, SEED, designs, evaluate, group_ids, read_frozen,
                           split_groups, weights_for)
from round9_gas import stats
from round9_harness import R8, load_seal, read_json, sha, write_json
from zhixun_engine.harness.live_stream import _peak_rss_mib
from zhixun_engine.tasks.engine_rul import round5

OUT = R8.parent / "d5r10"


def gas(out):
    run = R8 / "runs/gas-control"
    rows = read_json(run / "result.json")["per_event"]
    history, reports = [], []
    for i, row in enumerate(rows):
        event = row["event_id"]
        assert row["unit_id"] == f"gas.batch{i+3}" and i < 6
        release = run / "work/released" / f"{event}.json"
        payload = read_json(release)
        seal = load_seal(run, "E2", event)
        assert seal["sample_ids"] == payload["sample_ids"]
        x, p = np.asarray(payload["features"]), np.asarray(seal["probabilities"])
        live = p.argmax(axis=1)+1
        prediction = live.copy()
        mechanism = {}
        if history:
            train, target = map(np.concatenate, zip(*history[-2:], strict=True))
            def transform(raw):
                return np.sign(raw)*np.log1p(np.abs(raw))
            normalized = transform(train)
            scaler = StandardScaler().fit(normalized)
            z, v = scaler.transform(normalized), scaler.transform(transform(x))
            labels = np.unique(target)
            prototypes = np.asarray([np.median(z[target == label], axis=0) for label in labels])
            distances = lambda m: np.mean((m[:, None, :] - prototypes[None, :, :])**2, axis=2)
            train_dist, current_dist = distances(z), distances(v)
            predicted_class = labels[current_dist.argmin(axis=1)]
            train_min, current_min = train_dist.min(axis=1), current_dist.min(axis=1)
            # Class-balanced thresholds avoid fitting the alarm to a common class.
            threshold = mean(float(np.quantile(train_min[target == label], .95)) for label in labels)
            threshold4 = float(np.quantile(train_min[target == 4], .9)) if 4 in labels else 0
            rescue = ((predicted_class == 4) & (current_min <= threshold4)
                      & (live != 4) & (p.max(axis=1) <= .80))
            prediction[rescue] = 4
            mechanism = {"reference_batches": list(range(max(3, i+1), i+3)),
                         "label_free_ood_share": float(np.mean(current_min > threshold)),
                         "label_free_prototype_class4_share": float(np.mean(predicted_class == 4)),
                         "overrides": int(rescue.sum())}
        # Labels enter scoring and the next fit only after both predictions are formed.
        y = np.asarray(payload["labels"], dtype=int)
        margin = p[:, 3] - np.max(p[:, [0, 1, 2, 4, 5]], axis=1)
        target = y == 4
        reports.append({"batch": row["unit_id"], "control": stats(live, y),
                        "shadow": stats(prediction, y), "evidence": mechanism,
                        "released_class4_share": float(target.mean()),
                        "released_class4_median_margin": float(np.median(margin[target])) if target.any() else None,
                        "released_class4_confusions": np.bincount(live[target], minlength=7).tolist(),
                        "release_sha256": sha(release)})
        history.append((x, y))
        np.savez_compressed(out / f"{event}.npz", ids=seal["sample_ids"], control=live, shadow=prediction)
    aggregate = {arm: {"mean": mean(r[arm]["macro_f1"] for r in reports),
                       "worst": min(r[arm]["macro_f1"] for r in reports)}
                 for arm in ("control", "shadow")}
    return {"scope": "A_SIMULATED / offline forward shadow", "events": reports, "aggregate": aggregate}


def bearing(out):
    public = Path(os.environ["BASELINE_ROOT"]) / "cpu-b-rul-20261110-v1/public"
    devices = load(public, LOO / "work/predict-control/predictions.raw.jsonl")
    control = ("Bearing1_1", "Bearing1_2", "Bearing2_1")
    probes = [key for key in devices if key.startswith("Bearing3_")]
    assert set(probes) == {"Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4"}

    def prefix_spread(x):
        logamp = np.log1p(np.abs(x[:, AMPLITUDE]))
        count = np.minimum(np.arange(1, len(x)+1), 12)[:, None]
        window = np.arange(len(x)).clip(max=11)
        avg = np.cumsum(logamp[:12], axis=0)[window]/count
        return np.median(avg, axis=1)

    supported = np.concatenate([prefix_spread(devices[key][0]["absolute"])[11:] for key in control])
    low, high = np.quantile(supported, [.05, .95])
    records = {}
    for name in probes:
        x, y, base = devices[name]
        spread = prefix_spread(x["absolute"])
        np.testing.assert_array_equal(spread[:20], prefix_spread(x["absolute"][:20]))
        in_domain = (spread >= low) & (spread <= high) & (np.arange(len(y)) >= 11)
        scale = .8182170317598253
        pred = {"official": base, "frozen_scale": scale*base,
                "support_fallback": np.where(in_domain, scale*base, base)}
        records[name] = {"supported_fraction": float(in_domain.mean()),
                         "official_exposure": "fit" if name in SOURCE_TRAIN else "validation",
                         "metrics": {key: measures(value, y) for key, value in pred.items()}}
        np.savez_compressed(out / f"{name}.npz", truth=y, **pred)
    return {"scope": "A_SIMULATED / causal prefix offline probe", "reference_devices": control,
            "support_range": [float(low), float(high)], "devices": records}


def engine(out):
    ids, x, y, e0, incumbent, events = read_frozen(REF)
    groups = group_ids(ids)
    dev = ~np.char.startswith(groups, "fd003")
    init = read_json(REF / "work/init_fit.json")["init_fit"]
    ix = np.asarray([r["features"] for r in init])
    iy = np.asarray([r["label"] for r in init])
    ii = np.asarray([r["sample_id"] for r in init])
    params = read_json(CONFIG)["fit_rule"]["presets"][0]["params"]
    predictions = {name: incumbent.copy() for name in ("control", "huber", "bounded_support")}
    support = []
    for n, test in enumerate(split_groups(groups, 3, SEED)):
        train = dev & ~test
        train_groups = groups[train]
        tx, ti, ty = x[train], ids[train], y[train]
        held_prediction = np.empty(train.sum())
        for inner in split_groups(train_groups, 2, SEED+n+1):
            payload = round5.fit_cond_temporal(features=np.concatenate((ix, tx[~inner])),
                    labels=np.concatenate((iy, ty[~inner])),
                    sample_ids=np.concatenate((ii, ti[~inner])), params=params)
            held_prediction[inner] = round5.predict_cond_temporal(payload, tx[inner], ti[inner])
        partition = round5.fit_condition_model(np.concatenate((ix, tx)), n_conditions=params["n_conditions"])
        a, _, _ = designs(tx, ti, partition)
        b, _, _ = designs(x[test], ids[test], partition)
        cycles = np.asarray([round5.parse_sample_id(key)[1] for key in ids[test]])
        prefix = cycles <= 20
        np.testing.assert_allclose(b[prefix], designs(x[test][prefix], ids[test][prefix], partition)[0],
                                   atol=1e-9, rtol=0)
        w = weights_for(train_groups)
        scaler = StandardScaler().fit(a, sample_weight=w)
        at, bt = scaler.transform(a), scaler.transform(b)
        residual = ty - .5 * (e0[train] + held_prediction)
        huber = HuberRegressor(epsilon=1.35, alpha=.001, max_iter=500)
        huber.fit(at, residual, sample_weight=w / w.mean())
        adjustment = huber.predict(bt)
        outside = np.mean((bt < np.quantile(at, .01, axis=0)) |
                          (bt > np.quantile(at, .99, axis=0)), axis=1)
        bounded = np.clip(huber.predict(np.clip(bt, -4., 4.)), -20., 10.)
        weight = np.clip(1 - 5 * outside, 0., 1.)
        predictions["huber"][test] = np.maximum(0, incumbent[test] + adjustment)
        predictions["bounded_support"][test] = np.maximum(0, incumbent[test] + weight*bounded)
        fd003 = ~dev[test]
        support.append({"fold": n, "train_devices": sorted(set(train_groups)),
                        "test_devices": sorted(set(groups[test])), "huber_iterations": int(huber.n_iter_),
                        "adjustment_abs_p99": float(np.quantile(np.abs(adjustment), .99)),
                        "FD003_adjustment_abs_p99": float(np.quantile(np.abs(adjustment[fd003]), .99)),
                        "FD003_no_support_fraction": float(np.mean(weight[fd003] == 0)),
                        "dev_no_support_fraction": float(np.mean(weight[~fd003] == 0))})
    result = evaluate(ids, y, e0, predictions, events)
    control = result["control"]
    checks = {}
    for name, metric in result.items():
        checks[name] = {"pooled": control["pooled_dev"]["rmse"] - metric["pooled_dev"]["rmse"] >= .5,
                        "outside": metric["outside_official_dev"]["rmse"] < control["outside_official_dev"]["rmse"],
                        "FD003": all(metric["FD003"][k] <= control["FD003"][k] for k in
                                     ("rmse", "overestimate_rate", "positive_p95", "positive_part_p95")),
                        "worst": max(v["relative_e0"] for v in metric["event"].values()) <=
                                 max(v["relative_e0"] for v in control["event"].values())}
    np.savez_compressed(out / "predictions.npz", ids=ids, y=y, e0=e0, **predictions)
    return {"scope": "A_SIMULATED / offline grouped screen", "metrics": result,
            "folds": support, "checks": checks, "events": {e: h for e, _, _, h in events}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("gas", "bearing", "engine"))
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or OUT / args.task
    out.mkdir(parents=True, exist_ok=False)
    start, cpu = time.perf_counter(), time.process_time()
    result = {"gas": gas, "bearing": bearing, "engine": engine}[args.task](out)
    result.update({"wall_seconds": time.perf_counter()-start, "cpu_seconds": time.process_time()-cpu,
                   "peak_rss_mib": _peak_rss_mib(), "code_sha256": sha(Path(__file__)),
                   "prediction_sha256": {p.name: sha(p) for p in out.glob("*.npz")}})
    write_json(out / "result.json", result)
