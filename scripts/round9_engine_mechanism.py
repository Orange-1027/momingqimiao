"""Prespecified unanchored grouped engine mechanism control."""

import argparse
from pathlib import Path
import time

import numpy as np

from round9_engine import read_frozen, split_groups, group_ids, evaluate, CONFIG, OUT, REF
from round9_harness import read_json, sha, write_json
from zhixun_engine.harness.live_stream import _peak_rss_mib
from zhixun_engine.tasks.engine_rul import round5


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    start, cpu = time.perf_counter(), time.process_time()
    ids, x, y, e0, incumbent, events = read_frozen(REF)
    groups = group_ids(ids)
    dev = np.char.startswith(groups, "fd002") | np.char.startswith(groups, "fd004")
    assert dev.sum() == 115008
    init = read_json(REF / "work/init_fit.json")["init_fit"]
    init_ids = np.asarray([r["sample_id"] for r in init])
    init_x = np.asarray([r["features"] for r in init])
    init_y = np.asarray([r["label"] for r in init])
    params = read_json(CONFIG)["fit_rule"]["presets"][0]["params"]
    original_folds = read_json(OUT / "engine/result.json")["folds"]
    prediction = np.empty(len(y))
    fit_seconds = []
    for i, part in enumerate(split_groups(groups, 3, 91)):
        train = dev & ~part
        assert sorted(set(groups[train])) == original_folds[i]["train_devices"]
        assert sorted(set(groups[part])) == original_folds[i]["test_devices"]
        then = time.perf_counter()
        model = round5.fit_cond_temporal(features=np.concatenate((init_x, x[train])),
            labels=np.concatenate((init_y, y[train])),
            sample_ids=np.concatenate((init_ids, ids[train])), params=params)
        fit_seconds.append(time.perf_counter() - then)
        prediction[part] = round5.predict_cond_temporal(model, x[part], ids[part])
    np.savez_compressed(out / "predictions.npz", ids=ids, predictions=prediction)
    write_json(out / "result.json", {"scope": "A_SIMULATED / offline mechanism control",
            "metrics": evaluate(ids, y, e0, {"unanchored": prediction}, events)["unanchored"],
            "fit_wall_seconds": fit_seconds, "cpu_seconds": time.process_time()-cpu,
            "wall_seconds": time.perf_counter()-start, "peak_rss_mib": _peak_rss_mib(),
            "predictions_sha256": sha(out / "predictions.npz")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "engine-from-scratch")
    run(parser.parse_args().out)
