"""Scratch probe 3: feature-space neighbourhood / conditional-RUL ceiling."""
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
    snapshot = np.array([row.get("snapshot", -1) for row in meta])
    return arrays["x"], arrays["y"], bearing, snapshot


xf, yf, bf, sf = load("train_r10")
xv, yv, bv, sv = load("val_r1")
print("val bearing block structure:")
for bearing in sorted(set(bv)):
    mask = bv == bearing
    print("  %s rows=%d snapshot %d..%d contiguous=%s y=%d..%d" % (
        bearing, int(mask.sum()), sv[mask].min(), sv[mask].max(),
        np.array_equal(np.sort(sv[mask]), np.arange(sv[mask].min(), sv[mask].max() + 1)),
        int(yv[mask].min()), int(yv[mask].max())))
print("id samples:", " ".join(str(s) for s in []))

# standardize with train statistics (robust: median/IQR) then nearest neighbours
center = np.median(xf, axis=0)
scale = np.percentile(xf, 75, axis=0) - np.percentile(xf, 25, axis=0)
scale[scale < 1e-9] = 1.0
zf = (xf - center) / scale
zv = (xv - center) / scale
# per-feature z-shift: B3_4 healthy vs FIT healthy (y>1000)
for label, mask in (("val B3_4 healthy (y>1000)", (bv == "Bearing3_4") & (yv > 1000)),
                    ("FIT healthy (y>1000)", yf > 1000)):
    print(label, "rows", int(mask.sum()))
shift = (zv[(bv == "Bearing3_4") & (yv > 1000)].mean(axis=0)
         - zf[yf > 1000].mean(axis=0))
print("feature z-shift (B3_4 healthy vs FIT healthy):", np.round(shift, 2))
print("largest shifts:", sorted(enumerate(np.abs(shift)), key=lambda t: -t[1])[:8])

# kNN conditional RUL for validation rows (k smallest distances)
for k in (5, 25, 100):
    chunk = 200
    predictions = np.empty(len(zv))
    neighbor_bearings = []
    for start in range(0, len(zv), chunk):
        block = zv[start:start + chunk]
        distances = ((block[:, None, :] - zf[None, :, :]) ** 2).sum(axis=2)
        nearest = np.argpartition(distances, k, axis=1)[:, :k]
        predictions[start:start + chunk] = yf[nearest].mean(axis=1)
        if start < 600 or True:
            neighbor_bearings.append(bf[nearest])
    error = predictions - yv
    print("kNN k=%d overall RMSE %.2f" % (k, np.sqrt(np.mean(error ** 2))))
    for low, high in ((-1, 100), (100, 200), (200, 300), (300, 500), (500, 1000), (1000, 1e9)):
        mask = (yv > low) & (yv <= high)
        print("   bin (%g,%g] rows %4d pred mean %7.1f true mean %7.1f rmse %7.1f" % (
            low, high, mask.sum(), predictions[mask].mean(), yv[mask].mean(),
            np.sqrt(np.mean(error[mask] ** 2))))
    if k == 25:
        all_neighbors = np.concatenate(neighbor_bearings, axis=0)
        for bearing in ("Bearing3_4",):
            mask = bv == bearing
            healthy = mask & (yv > 1000)
            counts = {b: int((all_neighbors[healthy] == b).sum()) for b in sorted(set(bf))}
            total = int(healthy.sum()) * k
            print("   k=25 neighbours of B3_4 healthy rows:", {
                b: "%.1f%%" % (100.0 * c / total) for b, c in counts.items() if c})
            print("   their RUL quartiles:",
                  np.percentile(yf[all_neighbors[healthy]], [10, 25, 50, 75, 90]).round(0))
