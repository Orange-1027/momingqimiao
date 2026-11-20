"""Development-only paired probes of B's historical scale and C's E3p residual.

Use the already frozen R19 native checkpoint trajectory. These probes do not
select artifacts, open acceptance data, or change the frozen release.
"""
import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_a_simulated import Model, digest, join, load_shard, read, write
from zhixun_engine.tasks.engine_rul.round5 import condition_features, fit_condition_model
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

HISTGB = {"max_iter": 200, "max_depth": 6, "learning_rate": .1, "min_samples_leaf": 50,
          "l2_regularization": 1., "random_state": 42}
ARMS = {"B": "historical", "C": "guarded_current"}


def score(task, truth, prediction, group):
    delta = prediction - truth
    result = {"rmse": float(np.sqrt(np.mean(delta ** 2))), "mae": float(np.mean(np.abs(delta))),
              "group_rmse": {name: float(np.sqrt(np.mean(delta[group == name] ** 2)))
                             for name in np.unique(group)}}
    if task == "C":
        result.update(nasa_score=float(np.expm1(np.where(delta < 0, -delta / 13, delta / 10)).sum()),
                      severe_overestimate_rate=float(np.mean(delta > 25)))
    return result


def run(task, data, matrix, manifest):
    initial = data / task / "initial.npz"
    validation = load_shard(data, manifest, f"{task}/valid/01.npz", Model.load(initial))
    arm = matrix / task / ARMS[task]
    paths = {digest(initial): initial}
    fit_parts, results, historical_scale = [], [], None
    for step in range(1, 11):
        chronology = read(arm / f"round-{step:02}.json")
        candidate = arm / f"r{step:02}/checkpoint.npz"
        if "candidate_sha256" in chronology:
            if digest(candidate) != chronology["candidate_sha256"]:
                raise ValueError("the native candidate differs from its sealed identity")
            paths[chronology["candidate_sha256"]] = candidate
        model = Model.load(paths[chronology["selected_sha256"]])
        relative = f"{task}/fit/{step:02}.npz"
        if relative in manifest["files"]:
            fit_parts.append(load_shard(data, manifest, relative, model))
        fit = join(fit_parts)
        if fit["sha256"] != chronology["fit_sha256"] or set(fit["ids"]) & set(validation["ids"]):
            raise ValueError("unverified FIT frontier")
        start = time.monotonic()
        native = model.predict(validation["x"])
        record = {"round": step, "native": score(task, validation["y"], native, validation["groups"]),
                  "fit_rows": len(fit["ids"]), "fit_sha256": fit["sha256"],
                  "native_checkpoint_sha256": chronology["selected_sha256"]}
        if task == "B":
            if step == 2:
                predicted = Model.load(initial).predict(fit["x"])
                historical_scale = float((predicted @ fit["y"]) / (predicted @ predicted))
            if historical_scale is not None:
                # This displaces the native temper, so factors are never compounded.
                model.meta.pop("predict_calibration", None)
                prediction = model.predict(validation["x"]) * historical_scale
                record.update(comparator=score(task, validation["y"], prediction, validation["groups"]),
                              scale=historical_scale)
        else:
            native_fit = model.predict(fit["x"])
            condition = fit_condition_model(fit["x"], n_conditions=6)
            design = np.column_stack((condition_features(fit["x"], condition), native_fit / 100.))
            holdout = np.column_stack((condition_features(validation["x"], condition), native / 100.))
            residual = HistGradientBoostingRegressor(**HISTGB)
            residual.fit(design, fit["y"] - native_fit)
            corrected = np.maximum(0., native + np.clip(residual.predict(holdout), -15., 15.))
            record["comparator"] = score(task, validation["y"], corrected, validation["groups"])
        record["elapsed_seconds"] = time.monotonic() - start
        results.append(record)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.data / "manifest.json")
    if manifest["mode"] != "development" or read(args.matrix / "matrix.json")["protocol_sha256"] != manifest["protocol_sha256"]:
        parser.error("matched development matrix and FIT partitions required")
    payload = {"scope": "A_SIMULATED paired development diagnostics after policy freeze",
               "protocol_sha256": manifest["protocol_sha256"],
               "B_reference": "R18 S1 through-origin scale refit with first two FIT releases, then frozen",
               "C_reference": "R18 E3p single-cycle condition HistGB residual clipped to ±15 cycles",
               "C_parameters": HISTGB, "tasks": {task: run(task, args.data, args.matrix, manifest) for task in ARMS}}
    if args.output.exists():
        raise FileExistsError(args.output)
    write(args.output, payload)


if __name__ == "__main__":
    main()
