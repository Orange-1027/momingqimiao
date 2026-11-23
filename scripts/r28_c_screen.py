"""R28-C stage 2: offline screening of sklearn HGB variants, frozen C protocol.

For every round of the frozen R20 ``high_utilization`` C projection (rounds 1..10)
this trains each registered HGB variant on that round's cumulative FIT rows and
evaluates it exactly the way the Harness would:

* the blend weight comes from the frozen ``r27_aux._select_weight`` -- same coarse
  grid, same minimum-gain rule, same NASA/per-regime/severe risk constraints,
  same reference (the round's parent checkpoint), same current-round public
  validation rows;
* for C the public validation rows *are* the clean audit rows (the frozen
  protocol never promotes validation rows into FIT, observed gap 0 on every
  round), so the simulated weight is the weight the Harness would choose and the
  audit metric is what the candidate gate would see;
* the trained model is written through the real deployable path
  (``aux_family`` backend + ``aux_family.target_inverse`` + ``aux_family.blend``)
  and the metric arithmetic is verified against the production ``score_data``
  once per round before the vectorised scorer is used.

The locked terminal set is never opened.  Writes ``results-C.json`` after every
screened round.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk/sdk"), str(ROOT / "scripts")]

import aux_family  # noqa: E402
import r27_aux  # noqa: E402
from baselines.model import Model  # noqa: E402
from run_r25_benchmark import RUL_BINS, score_data  # noqa: E402

SEED = 20261123
R26 = ROOT / "outputs/experiments/r26-final-20261123"
DEFAULT_OUT = ROOT / "outputs/experiments/r28-c/screening"

VARIANTS = [
    {"name": "sqrt_default", "params": {"target_transform": "sqrt"}},
    {"name": "sqrt_iter300", "params": {"target_transform": "sqrt", "max_iter": 300}},
    {"name": "sqrt_lr05_iter300", "params": {"target_transform": "sqrt", "learning_rate": 0.05,
                                             "max_iter": 300}},
    {"name": "sqrt_leaves15", "params": {"target_transform": "sqrt", "max_leaf_nodes": 15}},
    {"name": "sqrt_leaves63", "params": {"target_transform": "sqrt", "max_leaf_nodes": 63}},
    {"name": "sqrt_msl40", "params": {"target_transform": "sqrt", "min_samples_leaf": 40}},
    {"name": "sqrt_l2_1", "params": {"target_transform": "sqrt", "l2_regularization": 1.0}},
    {"name": "sqrt_es", "params": {"target_transform": "sqrt", "early_stopping": True,
                                   "n_iter_no_change": 10}},
    {"name": "log1p_default", "params": {"target_transform": "log1p"}},
    {"name": "raw_default", "params": {"target_transform": "raw"}},
    {"name": "sqrt_regularized", "params": {"target_transform": "sqrt", "max_iter": 200,
                                            "learning_rate": 0.05, "min_samples_leaf": 30,
                                            "l2_regularization": 0.5}},
]
BLEND_SPACES = ("raw", "sqrt")
AGGREGATE_KEYS = ("rmse", "mae", "nasa_score", "severe_overestimate_rate",
                  "unit_equal_mean_rmse")
PARITY_TOLERANCE = 1e-6


class Adapter:
    def __init__(self, task, paths, predict_fn, profile="C"):
        self.meta = {"task": task, "classes": [], "paths": list(paths), "profile": profile}
        self._predict = predict_fn

    def predict(self, x):
        return np.asarray(self._predict(np.asarray(x, dtype=np.float64)), dtype=np.float64)


def initial_checkpoint():
    path = R26 / "E1-C" / "initial" / "checkpoint.npz"
    if not path.is_file():
        raise SystemExit("missing frozen R26 C initial checkpoint: %s" % path)
    return path


def load_round(cache_dir, number):
    npz = cache_dir / f"task-C.r{number:02d}.npz"
    meta = cache_dir / f"task-C.r{number:02d}.json"
    if not (npz.is_file() and meta.is_file()):
        raise SystemExit("missing cache for C R%d: run extract_cache.py first" % number)
    arrays = np.load(npz)
    record = json.loads(meta.read_text(encoding="utf-8"))
    return record, arrays


def fast_metrics(prediction, expected, meta):
    """Vectorised copy of the C branch of ``score_data`` (verified each round)."""
    prediction = np.asarray(prediction, dtype=np.float64)
    error = prediction - expected
    result = {"rows": int(len(expected)),
              "rmse": float(np.sqrt(np.mean(error ** 2))),
              "mae": float(np.mean(np.abs(error))),
              "nasa_score": float(np.expm1(np.where(error < 0, -error / 13.0,
                                                   error / 10.0)).sum()),
              "severe_overestimate_rate": float(np.mean(error > 25))}
    groups = {}
    for name in sorted({str(row.get("source_subset", "MISSING")) for row in meta}):
        mask = np.asarray([str(row.get("source_subset", "MISSING")) == name for row in meta])
        subset = prediction[mask] - expected[mask]
        groups[name] = {"rows": int(mask.sum()),
                        "rmse": float(np.sqrt(np.mean(subset ** 2))),
                        "mae": float(np.mean(np.abs(subset))),
                        "nasa_score": float(np.expm1(np.where(subset < 0, -subset / 13.0,
                                                             subset / 10.0)).sum()),
                        "severe_overestimate_rate": float(np.mean(subset > 25))}
    result["strata"] = groups
    edges = RUL_BINS["C"]
    bins = {}
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (expected > low) & (expected <= high)
        if not mask.any():
            continue
        subset = prediction[mask] - expected[mask]
        bins["(%g,%g]" % (low, high)] = {"rows": int(mask.sum()),
                                         "rmse": float(np.sqrt(np.mean(subset ** 2))),
                                         "mae": float(np.mean(np.abs(subset)))}
    result["rul_bins"] = bins
    units = ["%s/u%s" % (row.get("source_subset", "MISSING"), row.get("unit", "MISSING"))
             for row in meta]
    unit_rmse = {}
    for unit in sorted(set(units)):
        mask = np.asarray(units) == unit
        unit_rmse[unit] = float(np.sqrt(np.mean(error[mask] ** 2)))
    result["unit_rmse"] = unit_rmse
    result["unit_equal_mean_rmse"] = float(np.mean(list(unit_rmse.values())))
    return result


def parity_check(fast, production):
    """Assert the vectorised scorer matches ``score_data`` on the shared keys."""
    problems = []
    for key in AGGREGATE_KEYS:
        if key in fast and production.get(key) is not None:
            if abs(fast[key] - production[key]) > PARITY_TOLERANCE * max(1.0, abs(production[key])):
                problems.append((key, fast[key], production[key]))
    for name, row in fast["strata"].items():
        other = (production.get("strata") or {}).get(name) or {}
        if other.get("rmse") is not None and abs(row["rmse"] - other["rmse"]) > 1e-6:
            problems.append(("strata:" + name, row["rmse"], other["rmse"]))
    return problems


def screen_round(number, cache_dir, backend, parent_path):
    record, arrays = load_round(cache_dir, number)
    paths = record["feature_paths"]
    meta = record["clean_meta"]
    expected = np.asarray(arrays["y_clean"], dtype=np.float64)
    x_clean = np.asarray(arrays["x_clean"], dtype=np.float64)
    train_x = np.asarray(arrays["x_train"], dtype=np.float64)
    train_y = np.asarray(arrays["y_train"], dtype=np.float64)
    candidate_path = Path(record["r26"]["candidate_path"])
    candidate_model = Model.load(candidate_path)
    parent_model = Model.load(parent_path)
    seed = int(candidate_model.meta["seed"]) + r27_aux.AUX_SEED_SALT
    started = time.monotonic()

    parent_predictions = np.asarray(parent_model.predict(x_clean), dtype=np.float64)
    candidate_predictions = np.asarray(candidate_model.predict(x_clean), dtype=np.float64)
    parent_metrics = fast_metrics(parent_predictions, expected, meta)
    candidate_metrics = fast_metrics(candidate_predictions, expected, meta)
    # One production-verified comparison per round: the vectorised scorer must
    # reproduce score_data on the same arrays before its numbers are recorded.
    production_parent = score_data("C", Adapter("regression", paths, parent_model.predict),
                                   {"ids": record["clean_ids"], "x": x_clean, "y": expected,
                                    "meta": meta, "groups": record["clean_groups"],
                                    "paths": paths})
    problems = parity_check(parent_metrics, production_parent)
    if problems:
        raise SystemExit("vectorised scorer disagrees with score_data at R%d: %r"
                         % (number, problems[:4]))
    recorded = record["r26"]["r26_audit_clean"]
    identity = {"r26_recorded_parent_rmse": (recorded.get("parent") or {}).get("rmse"),
                "recomputed_parent_rmse": parent_metrics["rmse"],
                "r26_recorded_candidate_rmse": (recorded.get("candidate") or {}).get("rmse"),
                "recomputed_candidate_rmse": candidate_metrics["rmse"]}
    identity["parent_abs_diff"] = abs((identity["r26_recorded_parent_rmse"] or 0.0)
                                      - identity["recomputed_parent_rmse"])
    identity["candidate_abs_diff"] = abs((identity["r26_recorded_candidate_rmse"] or 0.0)
                                         - identity["recomputed_candidate_rmse"])
    print(f"[screen-C] R{number:02d} clean={len(expected)} fit={record['fit_rows']} "
          f"parent(MLP) rmse={parent_metrics['rmse']:.4f} candidate={candidate_metrics['rmse']:.4f} "
          f"(r26 parent {identity['r26_recorded_parent_rmse']:.4f} "
          f"diff={identity['parent_abs_diff']:.2e}; scorer parity OK)", flush=True)

    groups = record["clean_groups"]
    rows = []
    for variant in VARIANTS:
        fit_started = time.monotonic()
        params = dict(variant["params"])
        target_transform = params.pop("target_transform", "sqrt")
        model = backend.train("regression", train_x,
                              aux_family.target_forward(train_y, target_transform),
                              seed=seed, params=params)
        fit_seconds = time.monotonic() - fit_started
        native = np.asarray(backend.predict(model, x_clean), dtype=np.float64)
        family_predictions = aux_family.target_inverse(native, target_transform)
        family_only = fast_metrics(family_predictions, expected, meta)
        row = {"variant": variant["name"], "round": number, "params": params,
               "target_transform": target_transform, "fit_seconds": fit_seconds,
               "family_only": family_only,
               "family_only_delta_vs_parent": {
                   key: family_only[key] - parent_metrics[key] for key in AGGREGATE_KEYS},
               "blend_spaces": {}}
        for space in BLEND_SPACES:
            selection = r27_aux._select_weight("C", candidate_predictions, family_predictions,
                                               expected, groups, [],
                                               parent_predictions=parent_predictions,
                                               blend_space=space)
            weight = float(selection["selected_weight"])
            if weight > 0:
                blended = aux_family.blend(candidate_predictions, family_predictions,
                                           weight, space)
                deployed = fast_metrics(blended, expected, meta)
            else:
                deployed = dict(candidate_metrics)
            row["blend_spaces"][space] = {
                "attached": weight > 0, "weight": weight,
                "selected_metrics": selection.get("selected_metrics"),
                "deployed": deployed,
                "deployed_delta_vs_parent": {
                    key: deployed[key] - parent_metrics[key] for key in AGGREGATE_KEYS},
                "deployed_delta_vs_candidate": {
                    key: deployed[key] - candidate_metrics[key] for key in AGGREGATE_KEYS},
            }
        print(f"[screen-C]   {variant['name']:18s} fit={fit_seconds:5.1f}s "
              + " ".join(f"{space}:w={row['blend_spaces'][space]['weight']:.2f}"
                         f"/rmse={row['blend_spaces'][space]['deployed']['rmse']:.3f}"
                         f"/nasa={row['blend_spaces'][space]['deployed']['nasa_score']:.2e}"
                         for space in BLEND_SPACES), flush=True)
        rows.append(row)
    return {"round": number, "clean_rows": int(len(expected)), "fit_rows": record["fit_rows"],
            "parent_path": str(parent_path), "candidate_path": str(candidate_path),
            "r26_selected_path": str(record["r26"]["selected_path"]),
            "parent": parent_metrics, "candidate": candidate_metrics,
            "identity_check": identity, "scorer_parity": "score_data match",
            "rows": rows, "wall_seconds": time.monotonic() - started}


def summarize(payload):
    summary = {}
    for variant in VARIANTS:
        entry = {"attached": [], "gains": {}, "nasa_worse": [], "severe_worse": [],
                 "strata_worse_beyond_5pct": []}
        gains = {space: [] for space in BLEND_SPACES}
        for record in payload["records"]:
            row = next(item for item in record["rows"] if item["variant"] == variant["name"])
            parent = record["parent"]
            for space in BLEND_SPACES:
                block = row["blend_spaces"][space]
                deployed = block["deployed"]
                item = {"round": record["round"], "weight": block["weight"],
                        "attached": block["attached"], "rmse": deployed["rmse"],
                        "parent_rmse": parent["rmse"],
                        "relative_gain": (parent["rmse"] - deployed["rmse"]) / parent["rmse"],
                        "nasa_gain": (parent.get("nasa_score") or 0.0)
                        - (deployed.get("nasa_score") or 0.0),
                        "severe_delta": (deployed.get("severe_overestimate_rate") or 0.0)
                        - (parent.get("severe_overestimate_rate") or 0.0),
                        "mae_gain": (parent.get("mae") or 0.0) - (deployed.get("mae") or 0.0),
                        "unit_gain": (parent.get("unit_equal_mean_rmse") or 0.0)
                        - (deployed.get("unit_equal_mean_rmse") or 0.0),
                        "strata_delta": {
                            name: ((deployed.get("strata") or {}).get(name) or {}).get("rmse", 0.0)
                            - ((parent.get("strata") or {}).get(name) or {}).get("rmse", 0.0)
                            for name in (parent.get("strata") or {})}}
                gains[space].append(item)
                if block["attached"]:
                    entry["attached"].append({"round": record["round"], "space": space,
                                              "weight": block["weight"]})
                if (deployed.get("nasa_score") is not None
                        and parent.get("nasa_score") is not None
                        and deployed["nasa_score"] > parent["nasa_score"]):
                    entry["nasa_worse"].append({"round": record["round"], "space": space})
                if (deployed.get("severe_overestimate_rate") or 0.0) > (
                        parent.get("severe_overestimate_rate") or 0.0):
                    entry["severe_worse"].append({"round": record["round"], "space": space})
                for name, delta in item["strata_delta"].items():
                    before = (parent.get("strata") or {}).get(name, {}).get("rmse")
                    if before and delta > 0.05 * before:
                        entry["strata_worse_beyond_5pct"].append(
                            {"round": record["round"], "space": space, "fd": name,
                             "relative_delta": delta / before})
        for space in BLEND_SPACES:
            series = gains[space]
            relative = [item["relative_gain"] for item in series]
            entry["gains"][space] = {
                "per_round": series,
                "mean_relative_gain": float(np.mean(relative)) if relative else None,
                "min_relative_gain": float(np.min(relative)) if relative else None,
                "max_relative_gain": float(np.max(relative)) if relative else None,
                "rounds_positive": int(sum(1 for value in relative if value > 0)),
                "rounds_ge_1pct": int(sum(1 for value in relative if value >= 0.01)),
                "mean_nasa_gain": float(np.mean([item["nasa_gain"] for item in series]))
                if series else None,
                "mean_severe_delta": float(np.mean([item["severe_delta"] for item in series]))
                if series else None,
                "worst_fd_relative_delta": {
                    name: max(((item["strata_delta"].get(name) or 0.0)
                               / (((record["parent"].get("strata") or {}).get(name) or {}).get("rmse") or 1.0))
                              for item, record in zip(series, payload["records"]))
                    for name in (series[0]["strata_delta"] if series else {})},
            }
        summary[variant["name"]] = entry
    payload["summary"] = summary
    return summary


def main(args):
    out = args.output
    cache_dir = out / "cache"
    out.mkdir(parents=True, exist_ok=True)
    backend = aux_family.get("hgb")
    rounds = sorted(set(args.rounds))
    payload = {"schema": "zhixun.r28-c-screening/1", "scope": "A_SIMULATED",
               "task": "C", "seed": SEED, "rounds": rounds,
               "variants": [dict(variant) for variant in VARIANTS],
               "blend_spaces": list(BLEND_SPACES),
               "protocol": "frozen R20 high_utilization C; clean audit rows only; "
                           "no terminal rows",
               "reference": "same-round parent = frozen R26 E1-C per-round incumbent",
               "note": "supplementary (confirmatory) evidence for "
                       "outputs/experiments/r28-c/PREREGISTRATION.md",
               "records": []}
    target = out / "results-C.json"
    parent = initial_checkpoint()
    for number in rounds:
        record = screen_round(number, cache_dir, backend, parent)
        payload["records"].append(record)
        parent = Path(record["r26_selected_path"])
        summarize(payload)
        payload["wall_seconds_cumulative"] = sum(item["wall_seconds"] for item in payload["records"])
        target.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                          encoding="utf-8")
        print(f"[screen-C] wrote {target} after R{number:02d}", flush=True)
    table = {name: {space: round(entry["gains"][space]["mean_relative_gain"] * 100, 3)
                    for space in BLEND_SPACES}
             for name, entry in payload["summary"].items()}
    print(json.dumps(table, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--rounds", nargs="+", type=int, default=list(range(1, 11)))
    main(parser.parse_args())
