"""Check active split identities and published checkpoint membership metadata."""

import json
import os
from collections import defaultdict
from pathlib import Path

from run_round7 import OUT, ROOT, read_json, sha, write_json
from zhixun_engine.tasks import regression_stream_source as source

PACKAGES = {"A": "cpu-a-guide-20261110-v1", "B": source.BEARING_PACKAGE_ID,
            "C": source.ENGINE_PACKAGE_ID}


def membership(package, task):
    training = read_json(package / "training.json")
    results = {}
    for name in ("train", "validation"):
        path = package / "public" / (name + ".jsonl")
        digest = sha(path)
        assert digest == training[name + "_sha256"].removeprefix("sha256:")
        groups = defaultdict(set)
        count = 0
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                metadata = json.loads(line)["meta"]
                count += 1
                if task == "A":
                    assert metadata["source_batch"] in (1, 2)
                    groups[str(metadata["source_batch"])].add(metadata["source_index"])
                elif task == "B":
                    assert metadata["bearing"] != "Bearing3_5"
                    groups[metadata["bearing"]].add(metadata["snapshot"])
                else:
                    assert metadata["source_split"] == "train"
                    groups[metadata["source_subset"]].add(int(metadata["unit"]))
        assert count == training[name + "_rows"]
        results[name] = {"rows": count, "sha256": digest, "groups": {
            key: {"n": len(ids), "first": min(ids), "last": max(ids),
                  "contiguous": len(ids) == max(ids) - min(ids) + 1}
            for key, ids in sorted(groups.items())}}
    return results


def audit():
    root = Path(os.environ["BASELINE_ROOT"])
    package = {key: membership(root / name, key) for key, name in PACKAGES.items()}
    bearing = {"fit": source.BEARING_INIT_FIT, "valid": source.BEARING_INIT_VALID,
               "dev": [row[1] for row in source.BEARING_DEV],
               "gate": [row[1] for row in source.BEARING_GATE], "audit": source.BEARING_AUDIT,
               "locked": source.BEARING_LOCKED}
    assert sum(map(len, bearing.values())) == len(set().union(*bearing.values()))
    groups = defaultdict(set)
    for _, subset, low, high in source.ENGINE_DEV:
        units = set(range(low, high + 1))
        assert not groups[subset] & units
        groups[subset].update(units)
    engine_seen = {}
    for subset, units in groups.items():
        trained = package["C"]["train"]["groups"][subset]
        assert trained["contiguous"]
        seen = units & set(range(trained["first"], trained["last"] + 1))
        engine_seen[subset] = {"dev_units": len(units), "official_train_seen": len(seen)}
    plans = ROOT / "configs/data_splits"
    gas = read_json(plans / "gas_e0e2_mlp_full_r5.json")["roles"]
    assert set(gas["locked_final"]["unit_ids"]) == {"gas.batch9", "gas.batch10"}
    write_json(OUT / "split-audit.json", {"scope": "Checkpoint inputs and active split metadata",
               "official": package, "engine_dev_pretraining_overlap": engine_seen,
               "engine_gate": source.ENGINE_GATE, "engine_locked": source.ENGINE_LOCKED,
               "bearing_active": bearing, "gas_active": gas,
               "historical_bearing_split_sha256": sha(plans / "bearing.json"),
               "read_scope": "Public checkpoint train/validation packages and split metadata"})


if __name__ == "__main__":
    audit()
