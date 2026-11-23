"""Scratch probe 2: in-fit vs out-of-fit behaviour of the frozen B predictors."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk" / "sdk"), str(ROOT / "scripts")]
from baselines.model import Model  # noqa: E402

D = ROOT / "outputs/experiments/r28-b/diagnosis/projections"
E2 = ROOT / "outputs/experiments/r27-final-20261123/E2-B"


def load(tag):
    arrays = np.load(D / (tag + ".npz"), allow_pickle=True)
    record = json.loads((D / (tag + ".json")).read_text(encoding="utf-8"))
    meta = record["meta"]
    bearing = np.array([row.get("bearing") for row in meta])
    snapshot = np.array([row.get("snapshot", -1) for row in meta])
    return arrays["x"], arrays["y"], bearing, snapshot, record


xf, yf, bf, sf, rf = load("train_r10")
xv, yv, bv, sv, rv = load("val_r1")

initial = Model.load(ROOT / "configs/data_protocols/r20-frozen-v2/../..") if False else None
from run_r20_replay import Protocol  # noqa: E402
cfg = json.loads((E2 / "frozen-config.json").read_text(encoding="utf-8"))
bl = Path(cfg["invocation"][cfg["invocation"].index("--baseline") + 1])
dt = Path(cfg["invocation"][cfg["invocation"].index("--data") + 1])
protocol = Protocol(ROOT / "configs/data_protocols/r20-frozen-v2", "high_utilization", "B", bl, dt)
initial = protocol.model
r05 = Model.load(E2 / "artifacts/r25-E2-B-candidate-r05/checkpoint.npz")

for name, model in (("initial", initial), ("r05_mlp", r05)):
    p = model.predict(xf)
    err = p - yf
    print(name, "FIT r10 rmse %.2f mae %.2f" % (np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err))))
    for bearing in sorted(set(bf)):
        mask = bf == bearing
        print("   FIT %-12s rmse %7.2f mae %7.2f" % (
            bearing, np.sqrt(np.mean(err[mask] ** 2)), np.mean(np.abs(err[mask]))))
    pv = model.predict(xv)
    ev = pv - yv
    print("   VAL rmse %.2f" % np.sqrt(np.mean(ev ** 2)))
    for bearing in sorted(set(bv)):
        mask = bv == bearing
        print("   VAL %-12s rmse %7.2f bias %8.2f" % (
            bearing, np.sqrt(np.mean(ev[mask] ** 2)), np.mean(ev[mask])))

# sklearn ET/RF/HGB fit-in vs fit-out capability (r10 FIT, 1679 val)
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

for label, estimator in (
        ("et100", ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=20261123)),
        ("hgb_default", HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1,
                                                      max_leaf_nodes=31, early_stopping=False,
                                                      random_state=20261123))):
    estimator.fit(xf, yf)
    for tag, x, y, b in (("FIT", xf, yf, bf), ("VAL", xv, yv, bv)):
        p = estimator.predict(x)
        err = p - y
        line = "%s %s rmse %8.2f" % (label, tag, np.sqrt(np.mean(err ** 2)))
        for bearing in sorted(set(b)):
            mask = b == bearing
            line += " | %s %7.1f" % (bearing.split("_")[0] + "_" + bearing.split("_")[1], np.sqrt(np.mean(err[mask] ** 2)))
        print(line)
    p = estimator.predict(xv)
    long_mask = yv > 1000
    print("   %s VAL long-life(>1000) pred mean %.1f (true %.1f) rmse %.1f" % (
        label, p[long_mask].mean(), yv[long_mask].mean(),
        np.sqrt(np.mean((p[long_mask] - yv[long_mask]) ** 2))))
