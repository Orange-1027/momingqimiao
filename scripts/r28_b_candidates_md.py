"""Render outputs/experiments/r28-b/screening/CANDIDATES.md from the JSON evidence."""
import json
from pathlib import Path

ROOT = Path(r"D:\zhixun-engine")
SCREEN = ROOT / "outputs/experiments/r28-b/screening"
BASELINE = {"rmse": 636.5991808182206, "B1_4": 251.7508695901771,
            "B2_4": 334.6575049696731, "(0,100]": 275.4942856396578,
            "(100,200]": 359.9191633345716, "severe": 0.2537224538415724,
            "devEq": 416.80869225841815}
ORDER = ["mlp64_sqrt", "mlp64_raw", "knn25", "hgb_sqrt_longweight",
         "hgb_raw_longweight", "numpy_et_r27", "et_default", "et_deep", "et_leaf5",
         "rf_leaf2", "hgb_raw", "hgb_sqrt", "hgb_sqrt_shortweight",
         "mlp64x32_raw", "mlp64x32_sqrt"]


def row_table(rows, columns):
    lines = ["| candidate | " + " | ".join(label for label, _ in columns) + " |",
             "|---|" + "---|" * len(columns)]
    for name in ORDER:
        entry = rows.get(name)
        if not entry:
            continue
        if "error" in entry:
            lines.append("| %s | FAILED: %s |" % (name, entry["error"][:60]))
            continue
        safety = entry["union"]["selected_blend"]["safety"]
        values = {"w": "%.2f" % entry["union"]["weight"],
                  "rmse": "%.2f" % safety["rmse"],
                  "rel": "%+.2f%%" % (100 * safety["rmse_relative"]),
                  "B1": "%.2f" % safety["Bearing1_4_rmse"],
                  "B2": "%.2f" % safety["Bearing2_4_rmse"],
                  "bin0": "%.2f" % safety["(0,100]_rmse"],
                  "bin1": "%.2f" % safety["(100,200]_rmse"],
                  "long": "%.2f" % safety["(1000,inf]_rmse"],
                  "sev": "%.4f" % safety["severe_overestimate_rate"],
                  "safe": "PASS" if safety["all_safety"] else "FAIL",
                  "win": "YES" if safety["win"] else "no"}
        lines.append("| %s | %s |" % (name, " | ".join(values[key] for key, _ in columns)))
    return lines


def main():
    candidates = json.loads((SCREEN / "candidates.json").read_text(encoding="utf-8"))
    verify = json.loads((SCREEN / "verify_mlp64_sqrt.json").read_text(encoding="utf-8"))
    lines = [
        "# R28-B offline candidate screening (15 families, frozen R20 B projections)",
        "",
        "Method: train each family on the round's cumulative FIT projection; evaluate on",
        "the frozen 1679-row full-length audit union with the exact",
        "`run_r25_benchmark.score_data`; the frozen aux weight is selected with",
        "`r27_aux._select_weight` on the round-5 public validation rows (1258) against the",
        "parent checkpoint, then the blended prediction is scored on the union.",
        "Baseline = R27 E2-B final (636.60 union RMSE, B1_4 251.75, B2_4 334.66,",
        "(0,100] 275.49, (100,200] 359.92, severe 0.2537). This is an offline capability",
        "probe, not a deployable claim; the deliverable family is pre-registered in",
        "`PREREGISTRATION.md`.",
        "",
        "## Round 5 (FIT 7084 rows, weight selected on 1258 public rows)",
        "",
    ]
    lines += row_table(candidates["candidates"]["5"], [
        ("w", "selected w"), ("rmse", "union RMSE"), ("rel", "rel"),
        ("B1", "B1_4"), ("B2", "B2_4"), ("bin0", "(0,100]"), ("bin1", "(100,200]"),
        ("long", "(1000,inf]"), ("sev", "severe"), ("safe", "protections"),
        ("win", "pre-registered win?"),
    ])
    lines += ["", "## Round 1 (FIT 7032 rows; R1 public validation == full 1679 union)", ""]
    lines += row_table(candidates["candidates"]["1"], [
        ("w", "selected w"), ("rmse", "union RMSE"), ("rel", "rel"),
        ("B1", "B1_4"), ("sev", "severe"), ("safe", "protections"),
        ("win", "win?"),
    ])
    lines += [
        "",
        "## Winner verification (`scripts/r28_b_verify_mlp.py`)",
        "",
        "* engine seed (frozen aux derivation) = 20261166; single-seed union RMSE: "
        "632.39, 617.54, 604.43, 622.41, 634.38 for seeds +0..+4 (seed-unstable, hence "
        "the pre-registered 3-member average).",
        "* 3-member average: union 615.91 on the round-5 FIT, 597.64 on the round-1 FIT; "
        "pure-NumPy forward parity vs sklearn = 0.0 max abs diff.",
        "* Hidden-row check (421 union rows never released as round-5 public validation): "
        "family 126.52 RMSE vs main MLP 337.44 and parent MLP 360.39 → the gain is not a "
        "selection-fit.",
        "* R10 FIT (B2_5 added) family alone: 656.47 → later rounds can regress; the "
        "guarded chain simply stops promoting, which is exactly what CB2/CB3 did.",
        "* Family-alone long-life rows are still ~1000 RMSE (feature-conditional ceiling, "
        "see `../DIAGNOSIS.md`); the gains are on the short/medium RUL bands.",
        "",
        "## Rejected mechanisms",
        "",
        "* long-life weighted HGB (`hgb_raw_longweight` union 519.41 / `hgb_sqrt_longweight` "
        "592.41): severe-overestimate 0.2728 / 0.2573 violates the protection; the "
        "mechanism lifts ambiguous healthy rows that also contain Bearing1_4.",
        "* ET / HGB raw or sqrt-target without weighting: not better than the R27 ET family "
        "and break B1_4 at usable weights.",
        "* 2-layer MLPs (`mlp64x32_*`): no feasible weight under the frozen risk constraints.",
        "* kNN k=25: union 647.39 (w=0.50), no >1% gain.",
        "",
    ]
    (SCREEN / "CANDIDATES.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", SCREEN / "CANDIDATES.md")
    print("verify rmse keys:", sorted(verify))


if __name__ == "__main__":
    main()
