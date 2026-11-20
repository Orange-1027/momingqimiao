"""Verify final paired replay invariants and summarize the research run."""

import argparse
from pathlib import Path

import numpy as np

from round9_harness import CONFIG, OUT, POINTS, REF, ROOT, compare, read_json, sha, write_json
from zhixun_engine.harness.resumable import StateStore


def run(out):
    main = OUT / "runs/rule-final"
    comparison = read_json(OUT / "harness/comparison-final.json")
    assert [int(p["initial"]["event"].rsplit("-", 1)[1]) for p in comparison["pairs"]] == list(POINTS)
    names = [f"{pair['initial']['event']}-{action}-final" for pair in comparison["pairs"]
             for action in ("train", "wait")]
    names += ["rule-final", "first-final", "release-final", "value-final", "rul-dev-01-reference-final"]
    records = {}
    for name in names:
        run = OUT / "runs" / name
        r = read_json(run / "result.json")
        data = read_json(OUT / "harness" / f"{name}.json")
        state = StateStore(run, "run-" + r["run_id"])
        state.load()
        assert r["config_sha256"] == sha(CONFIG)
        assert state.verify_journal()["ok"] and state.verify_cursor_history()["ok"]
        assert r["status"] == "COMPLETED" and all(a["ok"] for a in data["audit"]["checks"])
        assert r["resources"]["qwen_calls"] == r["resources"]["cloud_writes"] == 0
        records[name] = {"result_sha256": sha(run / "result.json"), "checks": len(data["audit"]["checks"]),
                         "budget": r["budget"]["used"], "resources": r["resources"]}
    for pair in comparison["pairs"]:
        start = pair["initial"]["event"]
        point = int(start.rsplit("-", 1)[1])
        for action in ("TRAIN", "WAIT"):
            run = OUT / "runs" / f"{start}-{action.lower()}-final"
            result = read_json(run / "result.json")
            decision = next(row for row in result["per_event"] if row["event_id"] == start)
            assert decision["decision"] == ("TRAIN" if action == "TRAIN" else "KEEP")
            frontier = pair["initial"]["data_frontier"]
            assert max(int(event.rsplit("-", 1)[1]) for event in frontier) == point
            assert not any("gate" in event for event in frontier)
    linux = OUT / "runs/rule-linux-final"
    linux_check = compare(REF, linux)
    windows = read_json(main / "result.json")
    linux_result = read_json(linux / "result.json")
    artifact_differences = {}
    for name, record in windows["candidates"].items():
        a = Path(record["artifact_path"])
        relative = Path(linux_result["candidates"][name]["artifact_path"]).parts[-4:]
        b = linux.joinpath(*relative)
        with np.load(a) as x, np.load(b) as y:
            assert set(x.files) == set(y.files)
            artifact_differences[name] = [key for key in x.files if not np.array_equal(x[key], y[key])]
    resources = read_json(OUT / "linux-resource-final/measurement.json")
    assert resources["exit_code"] == 0 and resources["process_tree_peak_rss_mib"] <= 2048
    code = {p.name: sha(p) for p in sorted((ROOT / "scripts").glob("*round9*.py"))}
    write_json(out, {"paired_runs": records, "code_sha256": code,
                "copied_reference": compare(REF, OUT / "runs/rul-dev-01-reference-final"),
                "linux_reference": linux_check, "linux_candidate_different_arrays": artifact_differences,
                "linux_measurement": resources, "preliminary_verification_sha256": sha(OUT / "verification.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "verification-final.json")
    run(parser.parse_args().out)

