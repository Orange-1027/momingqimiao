"""Scratch probe 5: ceilings/floors for the report + R27 arm cross-checks."""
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
    bearing = np.array([row.get("bearing") for row in record["meta"]])
    return arrays["x"], arrays["y"], bearing


xv, yv, bv = load("val_r1")
total = len(yv)
b3 = bv == "Bearing3_4"
print("=== no-signal floors on the frozen 1679-row union ===")
# (i) per-device constant (device mean RUL, no stage knowledge)
mse = 0.0
for bearing in sorted(set(bv)):
    mask = bv == bearing
    constant = yv[mask].mean()
    mse += float(np.sum((yv[mask] - constant) ** 2))
    print("  device %-12s rows %4d mean %7.2f constant_rmse %7.2f" % (
        bearing, mask.sum(), constant, np.sqrt(np.mean((yv[mask] - constant) ** 2))))
print("  -> overall per-device-constant floor RMSE %.2f" % np.sqrt(mse / total))
# (ii) true RUL-bin means (oracle stage knowledge)
edges = (-1.0, 100.0, 200.0, 300.0, 500.0, 1000.0, np.inf)
mse = 0.0
for low, high in zip(edges[:-1], edges[1:]):
    mask = (yv > low) & (yv <= high)
    constant = yv[mask].mean()
    mse += float(np.sum((yv[mask] - constant) ** 2))
    print("  bin (%g,%g] rows %4d mean %7.1f constant_rmse %7.2f" % (
        low, high, mask.sum(), constant, np.sqrt(np.mean((yv[mask] - constant) ** 2))))
print("  -> overall true-bin-mean floor RMSE %.2f" % np.sqrt(mse / total))
# (iii) B3_4 long-life rows only: best constant
for label, mask in (("B3_4 all", b3), ("B3_4 RUL>1000", b3 & (yv > 1000)),
                    ("B3_4 RUL 500..1000", b3 & (yv > 500) & (yv <= 1000))):
    print("  %-20s rows %4d mean %7.1f constant_rmse %7.2f" % (
        label, mask.sum(), yv[mask].mean(), np.std(yv[mask])))
# (iv) hypothetical device RMSEs with B1_4/B2_4 at R27 levels
b1 = bv == "Bearing1_4"
b2 = bv == "Bearing2_4"
fixed = 122 * 251.7508695901771 ** 2 + 42 * 334.6575049696731 ** 2
print("\n=== overall 1679 RMSE vs hypothetical B3_4 RMSE (B1_4=251.75, B2_4=334.66) ===")
for value in (664.02, 657.2, 640.0, 620.0, 600.0, 550.0, 500.0, 470.0, 450.0, 400.0):
    mse = fixed + 1515 * value ** 2
    print("  B3_4 RMSE %7.1f -> overall RMSE %7.2f (delta %+7.2f)" % (
        value, np.sqrt(mse / total), np.sqrt(mse / total) - 636.5991808182206))
# (v) 1% target requires B3_4:
target = 636.5991808182206 * 0.99
needed = np.sqrt((target ** 2 * total - fixed) / 1515)
print("  1%% gain (RMSE<=%.2f) needs B3_4 RMSE <= %.2f" % (target, needed))

# (vi) R27 E1f-B final selected strata for reference
for arm in ("E1f-B", "E1-B", "E2-B"):
    records = [json.loads(line) for line in
               (ROOT / "outputs/experiments/r27-final-20261123" / arm / "rounds.jsonl")
               .read_text(encoding="utf-8").splitlines()]
    last = records[-1]
    clean = last.get("audit_clean") or {}
    selected = clean.get("selected") or {}
    parent = clean.get("parent") or {}
    print("\n%s final round %d selected rmse %.4f mae %.4f severe %.4f devEq %.4f" % (
        arm, last["round"], selected.get("rmse", -1), selected.get("mae", -1),
        selected.get("severe_overestimate_rate", -1), selected.get("device_equal_mean_rmse", -1)))
    for bearing in sorted((selected.get("strata") or {})):
        row = selected["strata"][bearing]
        print("   %-12s rows %4d rmse %7.2f sev %.4f" % (
            bearing, row["rows"], row["rmse"], row["severe_overestimate_rate"]))
    for name in ("(0,100]", "(100,200]"):
        if name in (selected.get("rul_bins") or {}):
            print("   bin %-9s rmse %7.2f" % (name, selected["rul_bins"][name]["rmse"]))
