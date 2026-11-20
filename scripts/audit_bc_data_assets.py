"""Reconcile B/C custody, exposure and stream metadata without opening holdouts."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "outputs/experiments"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, sort_keys=True)
        handle.write("\n")


def projections(package, task):
    result = {}
    exposed = {}
    for split in ("train", "validation"):
        path = package / f"public/{split}.jsonl"
        counts = Counter()
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                meta = json.loads(line)["meta"]
                key = meta["bearing"] if task == "B" else (meta["source_subset"], int(meta["unit"]))
                counts[key] += 1
        if exposed.keys() & counts.keys():
            raise ValueError("official split overlaps at device level")
        exposed.update(dict.fromkeys(counts, split))
        result[split] = {"path": str(path), "sha256": sha(path), "rows": sum(counts.values()),
                         "groups": [{"id": key, "rows": value} for key, value in sorted(counts.items())]}
    return result, exposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if not args.run_name.startswith("bc-assets-") or not args.run_name.replace("-", "").isalnum():
        parser.error("invalid run name")

    source_paths = {
        "raw_registry": ROOT / "outputs/data_audit/manifest.json",
        "raw_file_registry": ROOT / "outputs/data_audit/file_inventory.json",
        "bearing_split": ROOT / "configs/data_splits/bearing.json",
        "bearing_r5_roles": ROOT / "configs/data_splits/bearing_r5.json",
        "engine_split": ROOT / "configs/data_splits/rul.json",
        "bearing_stream": ROOT / "configs/drift/bearing_stream_r5.json",
        "engine_stream": ROOT / "configs/drift/engine_stream_r5.json",
        "bearing_coverage": EXPERIMENTS / "d5r13/bearing/per-root-coverage.json",
        "engine_coverage": EXPERIMENTS / "d5r13/engine/coverage/per_machine_coverage.json",
        "bearing_events": EXPERIMENTS / "d5r5-bearing/bearing-stream-r5-fixed-20261112T182330Z/per_event.json",
        "engine_events": EXPERIMENTS / "d5r8/runs/engine-control/per_event.json",
    }
    evidence = {key: {"path": str(path), "sha256": sha(path)} for key, path in source_paths.items()}
    bd, cd = (read(source_paths[key]) for key in ("bearing_split", "engine_split"))
    roots = read(source_paths["bearing_coverage"])["roots"]
    engine_coverage = read(source_paths["engine_coverage"])
    machines = {row["unit_id"]: row for row in engine_coverage["machines"]}
    scoring_units = engine_coverage["scoring_only"]["rul-gate-01"]["units"]
    public = {}
    exposures = {}
    for task, name in (("B", "cpu-b-rul-20261110-v1"), ("C", "cpu-c-guide-20261110-v1")):
        package = args.baseline_root / name
        public[task], exposures[task] = projections(package, task)
        public[task]["checkpoint"] = {"path": str(package / "checkpoint.npz"),
                                      "sha256": sha(package / "checkpoint.npz")}
        public[task]["descriptions"] = {file: sha(package / file) for file in
            ("START.md", "TASK.md", "baseline-info.json") if (package / file).is_file()}
    units = read(source_paths["raw_registry"])["units"]
    inventory = {file["rel_path"]: file for file in read(source_paths["raw_file_registry"])["files"]}
    bearing_locked = set(bd["roles"]["locked_final"]["unit_ids"])
    bearing, engine = [], []
    for unit in units:
        unit_id = unit["unit_id"]
        if unit["dataset_key"] == "xjtu_sy_bearing":
            attrs = unit["attributes"]
            device = attrs["code"]
            coverage = roots.get(device)
            bearing.append({"id": device, "condition": attrs["condition"], "snapshots": unit["file_count"],
                            "signal_rows": unit["rows"], "files": unit["files"], "raw_opened": False,
                            "registered_locked_in_r3": unit_id in bearing_locked,
                            "explicitly_sealed_in_later_research": device == "Bearing3_5",
                            "official_public_role": exposures["B"].get(device),
                            "historical_usage": coverage, "batch9_fit_authorized": False,
                            "fresh_holdout": "sealed_not_authorized" if coverage is None else "previously_exposed"})
        if unit["dataset_key"] != "nasa_cmapss" or ".train." not in unit_id:
            continue
        attrs = unit["attributes"]
        subset, number = attrs["subset"], attrs["unit_number"]
        key = f"{subset.lower()}_train_u{number:04}"
        coverage = machines.get(key)
        event = next((record["event_id"] for record in cd["streams"]["dev"]["events"]
                     if record["unit_range"]["subset"] == subset and
                     record["unit_range"]["start"] <= number <= record["unit_range"]["end"]), None)
        roles = sorted(set(coverage["roles"])) if coverage else []
        pool_key = "init_fit" if "init_fit" in roles else event
        pool_points = [point for point, record in engine_coverage["decision_point_coverage"].items()
                       if coverage and pool_key in record["per_event"]]
        engine.append({"id": key, "subset": subset, "unit_number": number, "cycles": unit["rows"],
                       "source": unit["files"][0]["rel_path"], "official_public_role": exposures["C"].get((subset, number)),
                       "r13_fit_pool_points_from_event_ledger": pool_points,
                       "r13_declared_roles": roles,
                       "dev_event": event, "r13_scoring_gate": key in scoring_units,
                       "registered_audit": subset == "FD001" and number >= 81,
                       "registered_candidate_gate": subset == "FD003",
                       "batch9_fit_authorized": False})
    if len(bearing) != 15 or len(engine) != 709:
        raise ValueError("unexpected registered populations")
    for point, record in engine_coverage["decision_point_coverage"].items():
        pool = [row for row in engine if point in row["r13_fit_pool_points_from_event_ledger"]]
        if (len(pool), sum(row["cycles"] for row in pool)) != (record["fit_machines"], record["fit_rows"]):
            raise ValueError(f"engine coverage does not reconcile at {point}")
    engine_files = {}
    for subset in ("FD001", "FD002", "FD003", "FD004"):
        for prefix in ("train", "test", "RUL"):
            relative = f"CMAPSSData/{prefix}_{subset}.txt"
            locked = prefix != "train"
            engine_files[relative] = {**inventory[relative], "locked": locked,
                                      "hash_source": "historical_registry", "raw_opened": False}
    cached = {}
    for relative in ("d5r13/bearing/data/fitpool-s1-775.jsonl", "d5r13/bearing/data/raw/Bearing1_5.npz",
                     "d5r13/bearing/data/raw/Bearing2_5.npz"):
        cached[relative] = {"sha256": sha(EXPERIMENTS / relative)}
    output = EXPERIMENTS / args.run_name
    output.mkdir()
    save(output / "asset-audit.json", {
        "decisions": dict.fromkeys(("B", "C"), "NO_VERIFIABLE_HOLDOUT"),
        "raw_data_root": str(args.data_root), "raw_data_contents_read": False,
        "no_original_bc_batch9_mapping_found": True,
        "sources": evidence, "official_public": public, "bearing_devices": bearing,
        "bearing_processed": cached, "engine_train_trajectories": engine, "engine_files": engine_files,
        "engine_locked_ranges": cd["roles"]["locked_final"]["unit_ranges"],
        "engine_train_counts": dict(Counter(row["subset"] for row in engine)),
        "actual_stream_records": {task: [{key: event[key] for key in ("event_id", "unit_id", "role", "n_samples")}
                                        for event in read(source_paths[name])["per_event"]]
                                  for task, name in (("B", "bearing_events"), ("C", "engine_events"))},
    })


if __name__ == "__main__":
    main()
