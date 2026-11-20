"""Prepare disjoint A-package simulation shards. Acceptance runs separately."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / part) for part in ("platform_sdk", "src")]
from baselines.model import Model
from baselines.data import flatten
import numpy as np
from zhixun_engine.tasks.gas.dataset import load_unit

PROTOCOL = ROOT / "configs/experiments/r19_a_simulated.json"
PACKAGES = dict(A="cpu-a-guide-20261110-v1", B="cpu-b-rul-20261110-v1", C="cpu-c-guide-20261110-v1")
BEARINGS = ("Bearing2_1", "Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing1_3", "Bearing2_2", "Bearing2_3")
SUBSETS = ("FD001", "FD002", "FD003", "FD004")


def shard(path, ids, x, y, groups):
    if not (len(ids) == len(x) == len(y) == len(groups)) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid shard: {path}")
    if len(ids) and not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError(f"nonfinite shard: {path}")
    np.savez(path, ids=np.asarray(ids, dtype=str), x=x, y=y, groups=np.asarray(groups, dtype=str))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public(path, model, task):
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    ordered_keys = tuple(sorted(rows[0]["inputs"]))
    widths = [len(rows[0]["inputs"][key]) for key in ordered_keys]
    paths, _ = flatten(rows[0]["inputs"])
    if paths != model.meta["paths"]:
        raise ValueError("official projection schema differs from checkpoint")
    features, ids, targets, groups, units = [], [], [], [], []
    for row in rows:
        inputs, meta = row["inputs"], row["meta"]
        if set(inputs) != set(ordered_keys) or [len(inputs[key]) for key in ordered_keys] != widths:
            raise ValueError("projection schema changed")
        if task == "B":
            schema, values = flatten(inputs)
            if schema != paths:
                raise ValueError("B public feature schema changed")
        else:
            values = [v for key in ordered_keys for v in inputs[key]]
        features.append(values)
        ids.append(row["id"])
        if task == "A":
            targets.append(model.meta["classes"].index(row["answer"]))
            groups.append(f"batch{meta['source_batch']}")
            units.append(meta["source_index"])
        elif task == "B":
            targets.append(row["answer"])
            groups.append(meta["bearing"])
            units.append(meta["snapshot"])
        else:
            targets.append(row["answer"])
            groups.append(meta["source_subset"])
            units.append(meta["unit"])
    return tuple(map(np.asarray, (ids, features, targets, groups, units)))


def write_mask(folder, index, projection, mask):
    shard(folder / f"{index:02}.npz", *(value[mask] for value in projection[:4]))


def gas(data, batch, lookup):
    unit = load_unit(data, "gas+sensor+array+drift+dataset/Dataset", f"gas.batch{batch}")
    return ([f"gas_b{batch:02}_{i + 1:06}" for i in unit.row_ids],
            np.asarray(unit.features), np.asarray([lookup[v] for v in unit.labels]),
            [f"batch{batch}"] * len(unit.labels))


def development(folder, task, package, data, model):
    projection = public(package / "public/train.jsonl", model, task)
    validation = public(package / "public/validation.jsonl", model, task)
    fit_dir, valid_dir = folder / "fit", folder / "valid"
    fit_dir.mkdir()
    valid_dir.mkdir()
    shard(valid_dir / "01.npz", *validation[:4])
    if task == "A":
        shard(fit_dir / "01.npz", *projection[:4])
        lookup = gas_lookup(data, projection)
        for index, batch in enumerate(range(3, 9), 2):
            rows = tuple(np.asarray(value) for value in gas(data, batch, lookup))
            valid = np.arange(len(rows[0])) % 5 == 4
            write_mask(valid_dir, index, rows, valid)
            write_mask(fit_dir, index, rows, ~valid)
    elif task == "B":
        groups = projection[3]
        masks = [np.isin(groups, ("Bearing1_1", "Bearing1_2"))]
        masks.extend(groups == bearing for bearing in BEARINGS)
        if not np.all(np.sum(masks, axis=0) == 1):
            raise ValueError("B FIT assignment must be exact")
        for index, mask in enumerate(masks, 1):
            write_mask(fit_dir, index, projection, mask)
    else:
        groups, units = projection[3:]
        buckets = np.full(len(units), -1)
        for subset in SUBSETS:
            in_subset = groups == subset
            if np.intersect1d(units[in_subset], validation[4][validation[3] == subset]).size:
                raise ValueError("C training and validation engines overlap")
            for index, block in enumerate(np.array_split(np.unique(units[in_subset]), 10), 1):
                buckets[in_subset & np.isin(units, block)] = index
        if np.any(buckets < 1):
            raise ValueError("C FIT assignment must be exact")
        for index in range(1, 11):
            write_mask(fit_dir, index, projection, buckets == index)


def gas_lookup(data, projection):
    raw = load_unit(data, "gas+sensor+array+drift+dataset/Dataset", "gas.batch1")
    mapping = {}
    for x, target, index in zip(projection[1], projection[2], projection[4]):
        if not np.allclose(raw.features[index - 1], x, rtol=1e-10, atol=1e-10):
            raise ValueError("gas official/raw feature mismatch")
        label = raw.labels[index - 1]
        if label in mapping and mapping[label] != target:
            raise ValueError("gas official/raw label mapping is ambiguous")
        mapping[label] = int(target)
    if set(mapping) != set(range(1, 7)) or len(set(mapping.values())) != 6:
        raise ValueError("gas official/raw label mapping incomplete")
    return mapping


def acceptance(folder, task, package, data, model):
    if task == "A":
        lookup = gas_lookup(data, public(package / "public/train.jsonl", model, task))
        for batch in (9, 10):
            shard(folder / f"batch{batch}.npz", *gas(data, batch, lookup))
    elif task == "B":
        from zhixun_engine.tasks.bearing.training import snapshot_feature_record
        for bearing, condition in (("Bearing1_5", "35Hz12kN"), ("Bearing2_5", "37.5Hz11kN"),
                                   ("Bearing3_5", "40Hz10kN")):
            directory = data / "XJTU-SY_Bearing_Datasets" / condition / bearing
            files = sorted(directory.glob("*.csv"), key=lambda path: int(path.stem))
            if not files or [int(path.stem) for path in files] != list(range(1, len(files) + 1)):
                raise ValueError(f"nonconsecutive bearing snapshots: {directory}")
            features = []
            for path in files:
                schema, values = flatten(snapshot_feature_record(path))
                if schema != model.meta["paths"]:
                    raise ValueError("B raw feature schema differs from checkpoint")
                features.append(values)
            shard(folder / f"{bearing}.npz", [f"{bearing}/{path.stem}" for path in files],
                  np.asarray(features), np.arange(len(files) - 1, -1, -1), [condition] * len(files))
    else:
        order = [int(path[1][1]) + (3 if path[0][1] == "sensors" else 0)
                 for path in map(json.loads, model.meta["paths"])]
        for subset in SUBSETS:
            source = data / "CMAPSSData"
            values = np.loadtxt(source / f"test_{subset}.txt")
            labels = np.loadtxt(source / f"RUL_{subset}.txt")
            units = values[:, 0].astype(int)
            ends = np.flatnonzero(np.r_[units[1:] != units[:-1], True])
            if not np.array_equal(units[ends], np.arange(1, len(labels) + 1)):
                raise ValueError("C acceptance unit IDs do not align with RUL file")
            shard(folder / f"{subset}.npz", [f"{subset}/{unit}" for unit in units[ends]],
                  values[ends, 2:][:, order], labels, [subset] * len(labels))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("development", "acceptance"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.mode == "acceptance":
        if not args.selection or not args.selection.is_file():
            parser.error("acceptance requires a frozen selection")
        selection = json.loads(args.selection.read_bytes())
        if selection["protocol_sha256"] != digest(PROTOCOL) or set(selection["tasks"]) != set(PACKAGES):
            parser.error("selection does not match the frozen protocol")
    args.output.mkdir(parents=True)
    hashes = json.loads(PROTOCOL.read_bytes())["initial_checkpoint_sha256"]
    sources = {}
    for task, package_name in PACKAGES.items():
        folder = args.output / task
        folder.mkdir()
        package = args.baseline / package_name
        checkpoint = package / "checkpoint.npz"
        if digest(checkpoint) != hashes[task]:
            raise ValueError(f"wrong official parent: {task}")
        model = Model.load(checkpoint)
        if args.mode == "development":
            shutil.copyfile(checkpoint, folder / "initial.npz")
            sources[task] = {split: digest(package / "public" / f"{split}.jsonl")
                             for split in ("train", "validation")}
            development(folder, task, package, args.data, model)
        else:
            acceptance(folder, task, package, args.data, model)
    metadata = {"mode": args.mode, "protocol_sha256": digest(PROTOCOL), "public_sources": sources,
                "files": {str(p.relative_to(args.output).as_posix()): digest(p)
                          for p in sorted(args.output.rglob("*.npz"))}}
    if args.mode == "acceptance":
        metadata["selection_sha256"] = digest(args.selection)
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
