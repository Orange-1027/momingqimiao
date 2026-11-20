"""Read-only round-nine independent rescoring and frozen-input verification."""

from collections import defaultdict
import hashlib
import platform
from pathlib import Path
import time

import numpy as np

from round9_harness import OUT, R8, REF, ROOT, CONFIG, read_json, sha, write_json, compare
from round6_audit import examine


def check_engine():
    windows, linux = [OUT / label for label in ("engine", "engine-linux")]
    result = read_json(windows / "result.json")
    gate = read_json(linux / "result.json")
    assert result["checks"] == gate["checks"]
    with np.load(windows / "predictions.npz") as a, np.load(linux / "predictions.npz") as b:
        assert np.array_equal(a["ids"], b["ids"])
        differences = {key: float(np.max(np.abs(a[key] - b[key])))
                       for key in a.files if key != "ids"}
        assert max(differences.values()) < 1e-8
        assert sha(windows / "predictions.npz") == result["predictions_sha256"]
        stats = defaultdict(list)
        groups = defaultdict(list)
        for i, key in enumerate(a["ids"]):
            groups[key.rsplit("_c", 1)[0]].append(i)
        pred = a["same_condition"]
        zero = a["zero"]
        y = a["truth"]
        for name, rows in groups.items():
            fd = name.split("_")[0].upper()
            e0, e1 = zero[rows] - y[rows], pred[rows] - y[rows]
            stats[fd].append([len(rows), np.sum(e0**2), np.sum(e1**2),
                              np.sum(e0 > 0), np.sum(e1 > 0)])
        seed = np.random.default_rng(733)
        totals = {}
        for fd, values in stats.items():
            table = np.asarray(values)
            totals[fd] = table[seed.integers(len(table), size=(4000, len(table)))].sum(axis=1)
        dev = totals["FD002"] + totals["FD004"]
        gate = totals["FD003"]
        interval = lambda value: np.quantile(value, [.025, .5, .975]).tolist()
        raw = np.asarray(stats["FD002"] + stats["FD004"]).sum(axis=0)
        for index, arm in enumerate(("zero", "same_condition"), 1):
            assert abs(np.sqrt(raw[index] / raw[0]) - result["metrics"][arm]["pooled_dev"]["rmse"]) < 1e-9
        return {"windows_linux_max_delta": differences,
                "paired_device_counts": {fd: len(table) for fd, table in stats.items()},
                "dev_rmse_delta_p025_p50_p975": interval(np.sqrt(dev[:, 2]/dev[:, 0]) - np.sqrt(dev[:, 1]/dev[:, 0])),
                "fd003_overestimate_pp_delta_p025_p50_p975": interval(100 * (gate[:, 4]-gate[:, 3])/gate[:, 0]),
                "scope": "conditional on observed development units and fitted models"}


def run():
    started = time.perf_counter()
    historical = OUT.parent / "d5r6/runs/engine-anchor-shift-fixed"
    old = read_json(historical / "result.json")
    candidates = old["candidates"]
    third = candidates["cand-C-9-3"]
    assert third["gate_decision"] == "PASS" and third["status"] == "PROMOTION_BUDGET_EXHAUSTED"
    assert all(row["E2_model_sha256"] != third["sha256"] for row in old["per_event"])
    references = {"engine": REF, "gas": R8 / "runs/gas-control",
                  "bearing": OUT.parent / "d5r7/runs/bearing-control"}
    frozen = {}
    for key, directory in references.items():
        result = read_json(directory / "result.json")
        audit = examine(directory)
        assert all(c["ok"] for c in audit["checks"])
        config = Path(result["config_path"])
        assert sha(config) == result["config_sha256"]
        artifact = directory / "arms/E0/checkpoint.npz"
        assert sha(artifact) == result["initial_arm_sha256"]
        frozen[key] = {"run_result_sha256": sha(directory / "result.json"),
                       "config_sha256": sha(config), "official_sha256": sha(artifact),
                       "candidates": {name: row["sha256"] for name, row in result["candidates"].items()},
                       "checks": audit["checks"], "resources": result["resources"]}
    out = {"engine": check_engine(), "frozen": frozen,
           "control_rerun": compare(REF, OUT / "runs/rule-preflight"),
           "historical_third_candidate": {"candidate_id": third["candidate_id"],
                                          "artifact_sha256": third["sha256"],
                                          "gate": third["gate_decision"], "status": third["status"],
                                          "activated": False},
           "platform": platform.platform(), "wall_seconds": time.perf_counter() - started}
    copied = OUT / "harness/copied-reference-final.json"
    if copied.exists():
        out["copied_reference"] = compare(REF, OUT / "runs/rul-dev-01-reference-final")
    write_json(OUT / "verification.json", out)


if __name__ == "__main__":
    run()
