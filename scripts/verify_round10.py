"""Independently recalculate round-ten decision metrics and check saved evidence."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from round9_harness import REF, R8, load_seal, read_json, sha, write_json

OUT = R8.parent / "d5r10"


def run(out):
    base = read_json(OUT / "decision-normalized/result.json")
    assert base == read_json(OUT / "decision-repro/result.json")
    trace = read_json(OUT / "decision-normalized/trajectories.json")
    assert trace == read_json(OUT / "decision-repro/trajectories.json")
    for arm, rows in trace.items():
        assert len(rows) == 64 and len({r["flow"] for r in rows}) == 32
        for key in ("net", "gross", "cost", "regret"):
            assert abs(mean(r[key] for r in rows) - base[arm][key]) < 1e-12
        for key in ("slot_used", "gated", "activated", "rollback"):
            assert sum(r[key] for r in rows) == base[arm][key]
        for r in rows:
            assert abs(r["gross"] - r["cost"] - r["net"]) < 1e-12
            assert 0 <= r["activated"] <= r["gated"] <= r["slot_used"] <= 1
            assert sum(item.get("action") in ("ADAPT", "ROBUST") for item in r["trace"]) == r["slot_used"]
    matches = {}
    for kind in ("gas", "bearing"):
        a, b = [read_json(OUT / f"{kind}-{suffix}/result.json") for suffix in ("verified", "repro")]
        ignored = {"wall_seconds", "cpu_seconds", "peak_rss_mib", "code_sha256"}
        assert {k:v for k,v in a.items() if k not in ignored} == {k:v for k,v in b.items() if k not in ignored}
        for file, digest in a["prediction_sha256"].items():
            assert sha(OUT / f"{kind}-verified" / file) == digest
            assert sha(OUT / f"{kind}-repro" / file) == digest
        matches[kind] = a["prediction_sha256"]
    gate = read_json(OUT / "bearing-gate-verified/result.json")["runs"]
    assert gate["bound"]["verdict"]["reason_code"] == "PASS_SUBSTITUTE_LOO"
    assert gate["wrong_hash"]["verdict"]["reason_code"] == "SUBSTITUTE_PROOF_MISMATCH"
    assert len(gate["bound"]["promotions"]) == 1 and not gate["wrong_hash"]["promotions"]
    protocol = read_json(OUT / "protocol-linux/result.json")
    assert sha(OUT / "protocol-linux/harness.tar") == protocol["archive_sha256"]
    for task, r in protocol["tasks"].items():
        assert r["lineage"][0]["child"] == r["lineage"][1]["parent"]
        for i, stage in enumerate(r["lineage"], 1):
            folder = OUT / "protocol-linux" / task / f"round-{i}"
            for key, name in (("child", "checkpoint.npz"), ("history_sha256", "history.jsonl"),
                              ("training_sha256", "training.json")):
                assert sha(folder / name) == stage[key]
    engine = {}
    with (
        np.load(OUT / "engine/predictions.npz", allow_pickle=False) as a,
        np.load(OUT / "engine-linux/predictions.npz", allow_pickle=False) as b,
    ):
        for key in ("ids", "y", "e0", "control"):
            np.testing.assert_array_equal(a[key], b[key])
        dev = ~np.char.startswith(a["ids"], "fd003")
        for key in ("control", "huber", "bounded_support"):
            rmse = lambda x: float(np.sqrt(np.mean((x[key][dev]-x["y"][dev])**2)))
            engine[key] = {"windows_rmse": rmse(a), "linux_rmse": rmse(b),
                           "max_prediction_delta": float(np.max(np.abs(a[key]-b[key])))}
    harness = read_json(OUT / "harness-run/result.json")
    assert all(harness["frozen_check"]["candidate_artifact_bytes_equal"].values())
    assert all(all(r["copy_check"]["candidate_artifact_bytes_equal"].values()) for r in harness["pairs"])
    assert all(r["copy_check"]["predictions_max_abs_delta"] == 0. for r in harness["pairs"])
    gas_paths = [OUT / f"gas-official-parent{suffix}/official-parent"
                 for suffix in ("", "-repro", "-wsl-verified")]
    gas_runs = [read_json(p / "result.json") for p in gas_paths]
    assert all(r["aggregation"] == gas_runs[0]["aggregation"] for r in gas_runs[1:])
    for row in gas_runs[0]["per_event"]:
        for arm in ("E0", "E2"):
            a, b, c = [load_seal(path, arm, row["event_id"]) for path in gas_paths]
            assert (a["sample_ids"], a["values"], a["model_sha256"]) == (
                b["sample_ids"], b["values"], b["model_sha256"])
            assert a["sample_ids"] == c["sample_ids"] and a["values"] == c["values"]
    gate_repro = read_json(OUT / "bearing-gate-repro/result.json")["runs"]
    for name in gate:
        assert gate[name]["verdict"] == gate_repro[name]["verdict"]
        assert gate[name]["candidate_sha256"] == gate_repro[name]["candidate_sha256"]
    for task, r in protocol["tasks"].items():
        root = OUT / "protocol-linux" / task
        with np.load(root / "round-1/checkpoint.npz") as a, np.load(root / "round-2/checkpoint.npz") as b:
            for order in ("first", "second"):
                keys = [f"adam_{order}_{k}" for k in ("w1", "w2", "b1", "b2")]
                assert all(np.isfinite(b[k]).all() for k in keys)
                assert any(not np.array_equal(a[k], b[k]) for k in keys)
    write_json(out, {"decision_arms_recalculated": len(trace), "industrial_prediction_matches": matches,
                     "engine_cross_platform": engine, "harness_pairs": len(harness["pairs"]),
                     "gas_official_parent_predictions_identical": True,
                     "protocol_tasks": list(protocol["tasks"]), "archive_sha256": protocol["archive_sha256"],
                     "frozen_engine_result_sha256": sha(REF / "result.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "verification.json")
    run(parser.parse_args().out)
