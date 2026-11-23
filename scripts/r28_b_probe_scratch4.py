"""Scratch probe 4: condition-aware transfer + feasibility of condition routing."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk" / "sdk"), str(ROOT / "scripts")]
D = ROOT / "outputs/experiments/r28-b/diagnosis/projections"


def load(tag):
    arrays = np.load(D / (tag + ".npz"), allow_pickle=True)
    record = json.loads((D / (tag + ".json")).read_text(encoding="utf-8"))
    meta = record["meta"]
    bearing = np.array([row.get("bearing") for row in meta])
    return arrays["x"], arrays["y"], bearing


xf, yf, bf = load("train_r05")
xv, yv, bv = load("val_r1")
cond_f = np.array([b.split("_")[0] for b in bf])
cond_v = np.array([b.split("_")[0] for b in bv])
print("FIT conditions:", {c: int((cond_f == c).sum()) for c in sorted(set(cond_f))})
print("VAL conditions:", {c: int((cond_v == c).sum()) for c in sorted(set(cond_v))})

from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

configs = {
    "et100_raw": ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=20261123),
    "et100_sqrt": None,
    "hgb_raw": HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                             early_stopping=False, random_state=20261123),
}


def eval_model(label, p, y, b):
    err = p - y
    line = "%-34s rmse %8.2f mae %8.2f severe %.3f" % (
        label, np.sqrt(np.mean(err ** 2)), np.mean(np.abs(err)), np.mean(err > 120))
    for bearing in sorted(set(b)):
        mask = b == bearing
        line += " | %s %7.1f" % (bearing, np.sqrt(np.mean(err[mask] ** 2)))
    long_mask = y > 1000
    line += " | long1k %7.1f predmean %7.1f" % (
        np.sqrt(np.mean(err[long_mask] ** 2)), p[long_mask].mean())
    print(line)


for name, estimator in (("et100", ExtraTreesRegressor(n_estimators=100, n_jobs=1, random_state=20261123)),
                        ("hgb", HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1,
                                                              max_leaf_nodes=31, early_stopping=False,
                                                              random_state=20261123))):
    for scope in ("all", "cond3", "cond1", "cond2"):
        if scope == "all":
            fit_mask = np.ones(len(yf), bool)
        else:
            condition = scope.replace("cond", "Bearing")
            fit_mask = cond_f == condition
        estimator.fit(xf[fit_mask], yf[fit_mask])
        p = estimator.predict(xv)
        eval_model("%s fit=%s" % (name, scope), p, yv, bv)
    print()

# condition identifiability from features: 3-class classifier trained per-row on FIT
from sklearn.ensemble import ExtraTreesClassifier
clf = ExtraTreesClassifier(n_estimators=200, n_jobs=1, random_state=20261123)
clf.fit(xf, cond_f)
pred_cond = clf.predict(xv)
for condition in sorted(set(cond_v)):
    mask = cond_v == condition
    print("condition route %s: accuracy %.4f (n=%d)" % (
        condition, np.mean(pred_cond[mask] == condition), int(mask.sum())))
print("confusion val:", {pair: int(np.sum((pred_cond == a) & (cond_v == b)))
                         for a in sorted(set(cond_f)) for b in sorted(set(cond_v))})
