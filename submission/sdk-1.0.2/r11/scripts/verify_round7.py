"""Check round-seven paired predictions, frozen references and temporal prefixes."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from round6_audit import load_seal
from run_round7 import ARMS, OUT, ROOT, read_json, sha, write_json
from zhixun_engine.harness.live_stream import ArmModel
from zhixun_engine.tasks.engine_rul import round7


def paired(reference, candidate, *, tolerance):
    old = read_json(reference / "result.json")
    new = read_json(candidate / "result.json")
    assert [row["event_id"] for row in old["per_event"]] == [row["event_id"] for row in new["per_event"]]
    maximum = 0.0
    for event in new["per_event"]:
        for arm in ("E0", "E2"):
            left = load_seal(reference, arm, event["event_id"])
            right = load_seal(candidate, arm, event["event_id"])
            assert left["sample_ids"] == right["sample_ids"]
            delta = float(np.max(np.abs(np.asarray(left["values"]) - right["values"])))
            assert delta <= tolerance, (reference, candidate, event["event_id"], arm, delta)
            maximum = max(maximum, delta)
    assert old["verdict"]["status"] == new["verdict"]["status"]
    return maximum


def bounded_prefix(directory):
    run = read_json(directory / "result.json")
    artifact = next(iter(run["candidates"].values()))
    model = ArmModel(arm_id="prefix-probe", artifact_path=artifact["artifact_path"],
                     sha256=artifact["sha256"], digests=artifact["digests"], meta=artifact["meta"])
    event = read_json(directory / "work/released/rul-dev-07.json")
    ids = event["sample_ids"]
    features = np.asarray(event["features"])
    prefix = [i for i, key in enumerate(ids) if int(key.rsplit("c", 1)[1]) <= 30]

    class Driver:
        unit_label = "cycles"

    full = round7.predict(Driver(), model=model, features=features, sample_ids=ids, scratch_dir=None)
    cut = round7.predict(Driver(), model=model, features=features[prefix],
                         sample_ids=[ids[index] for index in prefix], scratch_dir=None)
    delta = float(np.max(np.abs(np.asarray(full.values)[prefix] - cut.values)))
    assert delta <= 1e-8
    return {"prefix_rows": len(prefix), "max_abs_delta": delta}


def engine_risk(run_name):
    directory = OUT / "runs" / run_name
    risk = {}
    for event in ("rul-dev-07", "rul-dev-11", "rul-gate-01"):
        release = read_json(directory / "work/released" / (event + ".json"))
        e0, e2 = (load_seal(directory, arm, event) for arm in ("E0", "E2"))
        assert e0["sample_ids"] == e2["sample_ids"] == release["sample_ids"]
        e0_error = np.asarray(e0["values"]) - release["labels"]
        e2_error = np.asarray(e2["values"]) - release["labels"]
        rows = defaultdict(list)
        stages = defaultdict(list)
        for index, key in enumerate(release["sample_ids"]):
            unit, cycle = key.rsplit("c", 1)
            rows[unit].append(index)
            stage = "1-30" if int(cycle) <= 30 else "31-100" if int(cycle) <= 100 else "101+"
            stages[stage].append(index)

        def delta(indices):
            old, new = e0_error[indices], e2_error[indices]
            return {"rows": len(indices), "rmse_relative": float(np.linalg.norm(new) / np.linalg.norm(old) - 1),
                    "overestimate_delta_pp": 100 * float(np.mean(new > 0) - np.mean(old > 0)),
                    "positive_p95_relative": float(np.quantile(new[new > 0], .95) /
                                                   np.quantile(old[old > 0], .95) - 1)
                    if np.any(new > 0) and np.any(old > 0) else None}

        risk[event] = {"devices": {key: delta(index) for key, index in rows.items()},
                       "stages": {key: delta(index) for key, index in stages.items()}}
    return risk


def verify(output):
    manifest = read_json(OUT / "preregistered/manifest.json")
    for record in manifest["arms"].values():
        for name in ("config", "control", "reference_result"):
            digest = {"config": "sha256", "control": "control_sha256",
                      "reference_result": "reference_sha256"}[name]
            assert sha(ROOT / record[name]) == record[digest]
    report = {"paired_max_abs_delta": {}}
    runs = OUT / "runs"
    for name in ("gas-control", "bearing-control", "engine-control"):
        old = ROOT / manifest["arms"][name]["reference_result"]
        report["paired_max_abs_delta"][name] = paired(old.parent, runs / name, tolerance=1e-7)
    report["paired_max_abs_delta"]["engine-budget-vs-control"] = paired(
        runs / "engine-control", runs / "engine-budget", tolerance=0)
    for name in ("engine-budget", "engine-bounded", "gas-gain"):
        report["paired_max_abs_delta"][name + "-repro"] = paired(
            runs / name, runs / (name + "-repro"), tolerance=1e-7)
    control_repro = runs / "engine-control-repro"
    if (control_repro / "result.json").is_file():
        report["paired_max_abs_delta"]["engine-control-repro"] = paired(
            runs / "engine-control", control_repro, tolerance=1e-7)
    assert read_json(runs / "engine-budget/result.json")["budget"]["used"]["candidates"] == 2
    original = OUT / "bearing-loco-run/predictions"
    repro = OUT / "bearing-loco-repro/predictions"
    report["bearing_identical_prediction_files"] = len(list(original.glob("*.json")))
    assert report["bearing_identical_prediction_files"] == 33
    assert all(sha(path) == sha(repro / path.name) for path in original.glob("*.json"))
    report["engine_bounded_prefix"] = bounded_prefix(runs / "engine-bounded")
    report["engine_risk"] = {name: engine_risk(name) for name in ("engine-control", "engine-bounded")}
    for name in (*ARMS, "gas-gain", "engine-budget-repro", "engine-bounded-repro", "gas-gain-repro"):
        result = read_json(runs / name / "result.json")
        assert result["resources"]["qwen_calls"] == 0 and all(row["ok"] for row in result["checks"])
        assert all(value <= result["budget"]["limits"]["max_" + key]
                   for key, value in result["budget"]["used"].items() if key != "candidates")
        assert result["budget"]["used"]["candidates"] <= result["budget"]["limits"]["max_total_candidates"]
        assert any(row["ok"] and "locked" in row["id"] for row in result["checks"])
    write_json(output, report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "verification.json")
    verify(parser.parse_args().out)
