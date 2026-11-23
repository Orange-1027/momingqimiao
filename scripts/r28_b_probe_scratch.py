"""Scratch probe for the R28-B diagnosis (not part of the deliverable pipeline)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
D = ROOT / "outputs/experiments/r28-b/diagnosis/projections"


def load(tag):
    arrays = np.load(D / (tag + ".npz"), allow_pickle=True)
    record = json.loads((D / (tag + ".json")).read_text(encoding="utf-8"))
    meta = record["meta"]
    bearing = np.array([row.get("bearing") for row in meta])
    snapshot = np.array([row.get("snapshot", -1) for row in meta])
    return arrays["x"], arrays["y"], bearing, snapshot, record


xf, yf, bf, sf, rf = load("train_r10")
xv, yv, bv, sv, rv = load("val_r1")
names = [p.split('"')[-2] for p in rv["feature_paths"]]
print("feature names 0..33:", list(enumerate(names)))

for index in (11, 28, 6, 23, 3, 20, 13, 30):
    print("feature", index, names[index])
    for tag, bearing, snapshot, x in (("3_1", bf, sf, xf), ("3_2", bf, sf, xf),
                                      ("3_3", bf, sf, xf), ("3_4", bv, sv, xv)):
        mask = bearing == "Bearing" + tag
        order = np.argsort(snapshot[mask])
        values = x[mask][order][:, index]
        life = values.shape[0]
        picks = [0, life // 4, life // 2, 3 * life // 4, life - 1]
        print("  %s n=%d " % (tag, life),
              " ".join("s%d:%.4g" % (order[p] + 1, values[p]) for p in picks))
