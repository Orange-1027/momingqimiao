"""One feature correction and one stage-weighted objective on released development data."""
import argparse
import json
from pathlib import Path

from paired_bc_development import CACHE, EXP, Model, candidate, frozen, np, projection, report, save, sha
from lineage import optimizer_sha256
from round13_engine import _fit_round13

PRIOR = EXP / "bc-paired-20261118"


def bear(root, out):
    parent, _ = frozen("B")
    base = Model.load(parent)
    left, left_x, left_y, left_sha = projection(root, "B", "train", base)
    right, right_x, right_y, right_sha = projection(root, "B", "validation", base)
    rows = left + right
    x, y = np.vstack((left_x, right_x)), np.r_[left_y, right_y]
    ids = np.array([row["id"] for row in rows])
    device = np.array([row["meta"]["bearing"] for row in rows])
    speeds = np.array([{"1": 35., "2": 37.5, "3": 40.}[unit[-3]] for unit in device])
    columns = [index for index, name in enumerate(base.meta["paths"]) if "spectral_centroid" in name]
    assert len(columns) == 2
    corrected = x.copy()
    corrected[:, columns] *= (35. / speeds)[:, None]
    fields = [index for index, name in enumerate(base.meta["paths"])
              if any(token in name for token in ("spectral", "band", "rms", "kurtosis"))]
    profile = {}
    for speed in (35., 37.5, 40.):
        mask = speeds == speed
        profile[str(speed)] = {"rows": int(mask.sum()), "feature_quantiles_10_50_90":
                               np.quantile(x[mask][:, fields], [.1, .5, .9], axis=0).T.tolist(),
                               "corrected_centroid_median": np.median(corrected[mask][:, columns], axis=0).tolist()}
    history = np.isin(device, ["Bearing1_1", "Bearing1_2", "Bearing2_1"])
    old = np.isin(device, ["Bearing1_3", "Bearing2_2", "Bearing2_3"])
    prior = json.loads((PRIOR / "B-result.json").read_bytes())["results"]
    results = {}
    for held, archived in prior.items():
        mask = old | (device == held)
        fit = history | ((speeds == 40) & (device != held))
        assert not np.any(mask & fit)
        changed, record = candidate(parent, out / f"B-{held}-centroid.npz", corrected[fit], y[fit],
                                    ids[fit], 6, .0003, "E2", "B")
        assert record["fit_ids"] == archived["E2"]["fit_ids"]
        arms = {"WAIT": (base, x), "hist": (Model.load(PRIOR / f"B-{held}-E1.npz"), x),
                "same_data": (Model.load(PRIOR / f"B-{held}-E2.npz"), x), "centroid": (changed, corrected)}
        results[held] = {"candidate": record}
        for arm, (model, matrix) in arms.items():
            pred = model.predict(matrix[mask])
            targets, groups = y[mask], device[mask]
            per_device = {}
            for unit in np.unique(groups):
                within = groups == unit
                errors = pred[within] - targets[within]
                stages = {}
                for label, segment in (("last60", targets[within] < 60),
                                       ("60to299", (targets[within] >= 60) & (targets[within] < 300)),
                                       ("ge300", targets[within] >= 300)):
                    if np.any(segment):
                        stages[label] = {"rows": int(segment.sum()), "sse": float(np.sum(errors[segment] ** 2))}
                per_device[unit] = {**report(targets[within], pred[within]), "stage_sse": stages}
            results[held][arm] = {"pooled": report(targets, pred), "device": per_device}
    return {"profile": profile, "feature_names": [base.meta["paths"][index] for index in fields],
            "centroid_indices": columns, "sources": [left_sha, right_sha], "results": results,
            "transform": "centroid * (35 / nominal_hz), for both channels; external condition key required"}


def engine(root, out):
    parent, _ = frozen("C")
    base = Model.load(parent)
    with np.load(CACHE, allow_pickle=False) as archive:
        x, y, units, ids, source = (archive[key] for key in ("x", "y", "units", "ids", "source"))
    validation, vx, vy, vsha = projection(root, "C", "validation", base)
    old_mask = np.array([row["meta"]["source_subset"] == "FD001" for row in validation])
    gate = source == 13
    prior = json.loads((PRIOR / "C-result.json").read_bytes())["results"]
    pools, runs = {"WAIT": [], "MSE": [], "short_weight": []}, {}
    diagnostic = {}
    domains = np.array([unit[:5].upper() for unit in units])
    settings = [index for index, field in enumerate(base.meta["paths"]) if "settings" in field]
    assert len(settings) == 3
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        mask = domains == fd
        residual = base.predict(x[mask]) - y[mask]
        diagnoses = {"rows": int(mask.sum()), "setting_quantiles_10_50_90": np.quantile(x[mask][:, settings], [.1,.5,.9], axis=0).tolist(),
                     "mean_signed_error": float(residual.mean()), "short_over_30": int(np.sum((y[mask] < 30) & (residual > 30)))}
        diagnostic[fd] = diagnoses
    truth = []
    for event in range(2, 13):
        eligible = source < event
        test = source == event
        assert set(units[eligible]).isdisjoint(set(units[test]) | set(units[gate]))
        select = np.random.default_rng(42).choice(int(eligible.sum()), 10240, replace=False)
        assert ids[eligible][select].tolist() == prior[str(event)]["E2"]["fit_ids"]
        tx, ty = x[eligible][select], y[eligible][select]
        model = Model.load(parent)
        before = optimizer_sha256(model)
        model.meta["learning_rate"] = .0002
        weight = np.where(ty < 30, 2.0, 1.0)
        _fit_round13(model, tx, ty, row_weights=weight / weight.mean())
        assert model.meta["steps"] == 6670 and optimizer_sha256(model) != before
        path = out / f"C-{event:02}-short-weight.npz"
        model.save(path)
        model = Model.load(path)
        original_path = PRIOR / f"C-event{event:02}-E2.npz"
        assert sha(original_path) == prior[str(event)]["E2"]["checkpoint_sha256"]
        truth.append(y[test])
        runs[event] = {"sha256": sha(path), "parent_sha256": sha(parent), "start_optimizer": before,
                       "final_optimizer": optimizer_sha256(model), "fit_ids": ids[eligible][select].tolist()}
        for key, fitted in (("WAIT", base), ("MSE", Model.load(original_path)), ("short_weight", model)):
            preds = fitted.predict(x[test])
            pools[key].append(preds)
            gate_pred = fitted.predict(x[gate])
            runs[event][key] = {"next": report(y[test], preds), "fd003": report(y[gate], gate_pred),
                                "fd003_prediction_shift": float(np.mean(gate_pred - base.predict(x[gate]))),
                                "fd001": report(vy[old_mask], fitted.predict(vx[old_mask]))}
    y_all = np.concatenate(truth)
    pooled = {}
    for key, sequences in pools.items():
        pred = np.concatenate(sequences)
        short = y_all < 30
        pooled[key] = {"all": report(y_all, pred), "short": report(y_all[short], pred[short])}
    return {"diagnostic": diagnostic, "runs": runs, "pooled": pooled, "cache_sha256": sha(CACHE),
            "validation_sha256": vsha, "weight": "2 below 30 cycles, otherwise 1; normalized to mean 1"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    if not args.run.startswith("bc-targeted-") or not args.run.replace("-", "").isalnum():
        parser.error("invalid run name")
    out = EXP / args.run
    out.mkdir()
    save(out / "contract.json", {"source_sha256": sha(Path(__file__)), "prior_b": sha(PRIOR / "B-result.json"),
                                "prior_c": sha(PRIOR / "C-result.json"), "scope": "development only",
                                "locked_raw_opened": False, "B_steps": 6, "C_steps": 40})
    save(out / "B.json", bear(args.baseline_root, out))
    save(out / "C.json", engine(args.baseline_root, out))


if __name__ == "__main__":
    main()
