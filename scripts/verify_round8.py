"""Rescore sealed predictions and export observed Harness decision outcomes."""

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

import numpy as np

from round6_audit import examine, gas_class4_diagnostic, load_seal
from round6_bearing import measures
from round7_split_audit import PACKAGES, membership
from run_round8 import ARMS, OUT, R7, ROOT, read_json, sha, write_json
from verify_round7 import paired
from zhixun_engine.harness.live_stream import ArmModel
from zhixun_engine.tasks.engine_rul.round8 import predict


def evidence(run):
    result = read_json(run / "result.json")
    ledger = run / "ledgers/ledger-export"
    permits = read_json(ledger / "training_permits.json")
    gates = read_json(ledger / "gates.json")
    decisions = read_json(ledger / "decisions.json")
    effects = read_json(ledger / "effects.json")
    by_event = {r["event_id"]: r for r in result["per_event"]}
    order = {key: row["arrival_order"] for key, row in by_event.items()}
    candidates = {p["event_id"]: (p, result["candidates"][p["candidate_id"]]) for p in permits}
    rows = []
    for name, event in by_event.items():
        past = [e for e in effects if order[e["event_id"]] < order[name]]
        promotion_spent = sum(e["kind"] == "PROMOTION" for e in past)
        trained = sum(order[p["event_id"]] < order[name] for p in permits)
        diagnosis_file = run / "diagnosis" / f"{name}.json"
        current = [e for e in effects if e["event_id"] == name]
        row = {"event": name, "order": order[name], "role": event["role"],
               "diagnosis_sha256": sha(diagnosis_file) if diagnosis_file.exists() else None,
               "diagnosis_ref": diagnosis_file.relative_to(OUT.parent).as_posix()
               if diagnosis_file.exists() else None,
               "decision": event["decision"], "reason": event["reason_code"],
               "candidate_spent_before": trained,
               "promotions_before_decision": promotion_spent +
               sum(e["kind"] == "PROMOTION" for e in current),
               "budget_limits": result["budget"]["limits"],
               "known_gate_decisions": [{"event": d["subject"], "candidate": d["object_id"],
                                         "verdict": d["decision"], "reason": d["reason"]}
                                        for d in decisions if d["kind"] == "gate"
                                        and d["frontier_order"] <= order[name]],
               "observed_outcome": None}
        if name in candidates:
            permit, candidate = candidates[name]
            candidate_id = candidate["candidate_id"]
            fit_ids = candidate["fit_summary"]["fit_event_ids"]
            assert all(key == "init_fit" or (
                order[key] <= order[name] and by_event[key]["role"] == "dev_stream") for key in fit_ids)
            assert sha(Path(candidate["artifact_path"])) == candidate["sha256"]
            observations = []
            for gate in gates:
                if gate["candidate_id"] != candidate_id:
                    continue
                assert order[gate["event_id"]] > order[name]
                observed = {"event": gate["event_id"], "verdict": gate["decision"]}
                for key in ("candidate", "incumbent"):
                    metric = json.loads(gate[f"{key}_metrics_json"])
                    observed[f"{key}_primary"] = metric["display"]["primary"]
                observations.append(observed)
            row["observed_outcome"] = {
                "candidate_sha256": candidate["sha256"], "fit_event_ids": fit_ids,
                "preset": json.loads(permit["preset_json"])["preset_id"],
                "gate": observations,
                "scheduled_effects": [e for e in effects if e["candidate_id"] == candidate_id],
                "scored_events_as_incumbent": [e["event_id"] for e in by_event.values()
                                               if e["E2_model_sha256"] == candidate["sha256"]]}
        rows.append(row)
    by_target = defaultdict(list)
    for effect in effects:
        target = effect["effective_from_event"]
        if target in order:
            assert order[effect["event_id"]] < order[target]
            by_target[target].append(effect)
    for target, applicable in by_target.items():
        # A rollback at the same frontier supersedes a pending promotion.
        winner = max(applicable, key=lambda item: item["kind"] == "ROLLBACK")
        assert by_event[target]["E2_model_sha256"] == winner["to_sha256"]
    assert result["resources"]["qwen_calls"] == result["resources"]["cloud_writes"] == 0
    return rows


def engine_stats(run):
    result = read_json(run / "result.json")
    groups = defaultdict(list)
    for row in result["per_event"]:
        event = row["event_id"]
        released = read_json(run / "work/released" / f"{event}.json")
        seal = load_seal(run, "E2", event)
        ids = released["sample_ids"]
        assert ids == seal["sample_ids"]
        truth, values = np.asarray(released["labels"]), np.asarray(seal["values"])
        for key, y, p in zip(ids, truth, values, strict=True):
            subset = key.split("_", 1)[0].upper()
            groups[subset].append((p, y))
            if row["role"] == "dev_stream":
                groups["pooled_dev"].append((p, y))
                unit = int(key.split("_u", 1)[1].split("_c", 1)[0])
                fit, valid = {"FD002": (182, 221), "FD004": (174, 211)}[subset]
                exposure = "official_fit" if unit <= fit else (
                    "official_validation" if unit <= valid else "outside_official_inputs")
                groups[exposure].append((p, y))
            else:
                cycle = int(key.rsplit("c", 1)[1])
                groups[f"FD003_cycles_{'1_30' if cycle <= 30 else '31_100' if cycle <= 100 else '101_plus'}"].append((p, y))
    return {group: {"rows": len(rows), **measures(*np.asarray(rows).T)}
            for group, rows in groups.items()}


def engine_uncertainty(control, stage):
    groups = defaultdict(list)
    for row in read_json(control / "result.json")["per_event"]:
        event = row["event_id"]
        release = read_json(control / "work/released" / f"{event}.json")
        seals = [load_seal(path, "E2", event) for path in (control, stage)]
        assert all(seal["sample_ids"] == release["sample_ids"] for seal in seals)
        errors = np.asarray([seal["values"] for seal in seals]) - release["labels"]
        devices = defaultdict(list)
        for i, key in enumerate(release["sample_ids"]):
            devices[key.rsplit("c", 1)[0]].append(i)
        for key, rows in devices.items():
            subset = key.split("_", 1)[0].upper()
            selected = errors[:, rows]
            groups[subset].append([len(rows), *np.sum(selected ** 2, axis=1),
                                   *np.sum(selected > 0, axis=1)])
    rng = np.random.default_rng(733)
    samples = {}
    for group, values in groups.items():
        table = np.asarray(values)
        samples[group] = table[rng.integers(len(table), size=(4000, len(table)))].sum(axis=1)
    dev = samples["FD002"] + samples["FD004"]
    gate = samples["FD003"]
    rmse_delta = np.sqrt(dev[:, 2] / dev[:, 0]) - np.sqrt(dev[:, 1] / dev[:, 0])
    risk_delta = 100 * (gate[:, 4] - gate[:, 3]) / gate[:, 0]
    return {"whole_device_counts": {k: len(v) for k, v in groups.items()},
            "seed": 733, "replicates": 4000,
            "conditional_on_observed_flow_and_fitted_models": True,
            "dev_pooled_rmse_delta_p025_p50_p975": np.quantile(rmse_delta, [.025, .5, .975]).tolist(),
            "fd003_overestimate_pp_delta_p025_p50_p975": np.quantile(risk_delta, [.025, .5, .975]).tolist()}


def prefix_check(run):
    from types import SimpleNamespace

    result = read_json(run / "result.json")
    data = read_json(run / "work/released/rul-dev-07.json")
    ids, x = data["sample_ids"], np.asarray(data["features"])
    early = [i for i, key in enumerate(ids) if int(key.rsplit("c", 1)[1]) <= 30]
    maximum = 0
    for a in result["candidates"].values():
        model = ArmModel(arm_id=a["candidate_id"], artifact_path=a["artifact_path"],
                         sha256=a["sha256"], digests=a["digests"], meta=a["meta"])
        driver = SimpleNamespace(unit_label="cycles")
        full = predict(driver, model=model, features=x, sample_ids=ids, scratch_dir=None)
        prefix = predict(driver, model=model, features=x[early],
                         sample_ids=[ids[i] for i in early], scratch_dir=None)
        maximum = max(maximum, float(np.max(np.abs(np.asarray(full.values)[early] - prefix.values))))
    assert maximum <= 1e-8
    return {"rows": len(early), "max_delta": maximum}


def bearing_binding():
    run = R7 / "runs/bearing-control"
    result = read_json(run / "result.json")
    candidate, = result["candidates"].values()
    source = read_json(run / "work/init_fit.json")
    released = read_json(run / "work/released/bearing-dev-01.json")
    fit_ids = sorted([row["sample_id"] for row in source["init_fit"]] + released["sample_ids"])
    gate = read_json(run / "gates/cand-B-1-1.json")["verdict"]["detail"]["decision_basis"]
    report = ROOT / gate["loo_report_path"]
    loo = read_json(report)["candidates"][gate["loo_candidate_id"]]
    assert len(set(fit_ids)) == len(fit_ids) == candidate["fit_summary"]["n_fit_samples"]
    assert sha(report) == gate["loo_report_sha256"]
    assert sha(Path(candidate["artifact_path"])) == candidate["sha256"]
    units = sorted({key.rsplit("_", 1)[0].removeprefix("xjtu_") for key in fit_ids})
    public = Path(os.environ["BASELINE_ROOT"]) / PACKAGES["B"] / "public/train.jsonl"
    with public.open(encoding="utf-8") as stream:
        public_rows = [row for line in stream if (row := json.loads(line))["meta"]["bearing"] in units]
    assert sorted(row["id"] for row in public_rows) == fit_ids
    scale = candidate["fit_summary"]["affine_scale"]
    assert units == sorted(loo["pool_units"]) and len(fit_ids) == loo["pool_rows"]
    assert abs(scale - loo["affine_scale"]) < 1e-12
    with np.load(run / "arms/E0/checkpoint.npz", allow_pickle=False) as base, np.load(
            candidate["artifact_path"], allow_pickle=False) as tuned:
        for key in ("w1", "w2", "b1", "b2", "mean", "scale"):
            np.testing.assert_array_equal(base[key], tuned[key])
        base_meta = json.loads(base["metadata"].item())
        tuned_meta = json.loads(tuned["metadata"].item())
        for key in ("target_scale", "target_mean"):
            np.testing.assert_allclose(tuned_meta[key], base_meta[key] * scale, rtol=1e-12)
    return {"reconstructed_fit_id_sha256": hashlib.sha256(
                "\n".join(fit_ids).encode()).hexdigest(),
            "fit_units": units, "rows": len(fit_ids), "online_scale": scale,
            "loo_pool_scale": loo["affine_scale"], "loo_report_sha256": sha(report),
            "candidate_sha256": candidate["sha256"],
            "public_source_sha256": sha(public),
            "candidate_checkpoint_matches_affine_scale": True,
            "matches_at_unit_count_and_pool_coefficient_level": True,
            "runtime_gate_binds_fit_id_and_artifact": False}


def bearing_stats():
    left, right = OUT / "bearing", OUT / "bearing-repro"
    data = read_json(left / "result.json")
    folds, total = {}, 0
    for fold, row in data["folds"].items():
        assert not set(row["fit_devices"]) & set(row["held_devices"])
        summary = {}
        for arm, info in row["arms"].items():
            relative = []
            for device, metrics in info["devices"].items():
                name = Path("predictions") / fold / f"{device}-{arm}.json"
                assert sha(left / name) == sha(right / name)
                sealed = read_json(left / name)
                recalculated = measures(np.asarray(sealed["prediction"]), np.asarray(sealed["truth"]))
                assert all(abs(value - metrics[key]) < 1e-9 for key, value in recalculated.items())
                relative.append(recalculated["rmse"] / row["arms"]["absolute"]["devices"][device]["rmse"] - 1)
                total += 1
            summary[arm] = {"mean_rmse": mean(v["rmse"] for v in info["devices"].values()),
                            "worst_relative_rmse": max(relative)}
        folds[fold] = summary
    return {"byte_identical_files": total, "folds": folds}


def main(suffix):
    manifest = read_json(OUT / "preregistered/manifest.json")
    for file, digest in manifest["code"].items():
        assert sha(ROOT / file) == digest
    runs = OUT / "runs"
    report = {"industrial": {}, "reference_pairs": {}}
    baseline_root = Path(os.environ["BASELINE_ROOT"])
    report["official_input_membership"] = {
        task: membership(baseline_root / package, task) for task, package in PACKAGES.items()}
    for arm, ref in ARMS.items():
        entry = manifest["arms"][arm]
        assert sha(R7 / "runs" / ref / "result.json") == entry["reference_run"]
        assert sha(R7 / "preregistered" / f"{ref}.json") == entry["reference_config"]
        assert sha(OUT / "preregistered" / f"{arm}.json") == entry["config"]
        report["industrial"][arm] = examine(runs / arm)
        report["reference_pairs"][arm] = paired(
            R7 / "runs" / ref if arm.endswith("control") else runs / arm,
            runs / arm if arm.endswith("control") else runs / (arm + "-repro"),
            tolerance=1e-7)
    for arm in ("bearing-control", "gas-svc", "gas-contrast", "gas-gain", "engine-bounded"):
        report["industrial"][f"round7-{arm}"] = examine(R7 / "runs" / arm)
    prior_qwen = read_json(R7 / "qwen-diagnosis/result.json")
    report["round7_qwen_case_utility"] = {
        arm: mean(mean(row["utility"][arm] for row in rows)
                  for rows in prior_qwen["cases"].values())
        for arm in ("rules", "qwen", "hybrid")}
    assert report["round7_qwen_case_utility"] == prior_qwen["macro_case_utility"]
    report["gas_batch7"] = {arm: gas_class4_diagnostic(runs / arm) for arm in ("gas-control", "gas-domain")}
    report["engine_prefix"] = prefix_check(runs / "engine-stage")
    report["engine_metrics"] = {name: engine_stats(runs / name) for name in ("engine-control", "engine-stage")}
    report["engine_uncertainty"] = engine_uncertainty(runs / "engine-control", runs / "engine-stage")
    report["bearing"] = bearing_stats()
    report["bearing_substitute_gate_binding"] = bearing_binding()
    harness = {arm: evidence(runs / arm) for arm in ARMS}
    harness["bearing-control"] = evidence(R7 / "runs/bearing-control")
    harness["engine_without_budget_guard"] = evidence(R7 / "runs/engine-control")
    report["engine_budget_prediction_delta"] = paired(
        R7 / "runs/engine-control", runs / "engine-control", tolerance=0)
    write_json(OUT / f"harness-observations{suffix}.json", {
        "scope": "LOCAL A_SIMULATED / OBSERVED_ACTIONS_ONLY",
        "decision_features": "Event, diagnosis reference, budget and gate decisions known by DECIDE. observed_outcome is evaluation only.",
        "counterfactuals": "Unobserved outcomes for the other action are null; repeated replays are not independent flows.",
        "runs": harness,
    })
    write_json(OUT / f"verification{suffix}.json", report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="")
    main(parser.parse_args().suffix)
