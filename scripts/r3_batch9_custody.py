"""Custodian-only projection of the interleaved A-pack source after authorization."""
import argparse
import math
import os
from pathlib import Path

from r3_batch9 import encoded, json_value, load_freeze, read, sha


def project(raw, count, phase):
    source = [line.split() for line in raw.decode("ascii").splitlines() if line.strip()]
    if len(source) != count:
        raise ValueError("source row count differs from freeze")
    for i, tokens in enumerate(source, 1):
        if len(tokens) != 129:
            raise ValueError(f"expected 128 indexed features on source row {i}")
        row = {"id": f"A9-{i:06d}"}
        if phase == "features":
            x = []
            for expected, token in enumerate(tokens[1:], 1):
                index, value = token.split(":", 1)
                if int(index) != expected or not math.isfinite(float(value)):
                    raise ValueError(f"invalid feature index or value on source row {i}")
                x.append(float(value))
            row["features"] = x
        else:
            y = int(tokens[0])
            if y not in range(1, 7):
                raise ValueError(f"invalid target on source row {i}")
            row["label"] = y
        yield encoded(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("features", "labels"))
    parser.add_argument("--freeze-sha", required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--escrowed-prediction", type=Path)
    args = parser.parse_args()
    config = load_freeze(args.freeze_sha)
    approval = json_value(read(args.approval))
    if (approval.get("batch") != "Batch9" or args.source.name != "batch9.dat"
            or approval.get("phase") != args.phase or not approval.get("approval_ref")
            or approval.get("approval_ref") == "PENDING"
            or approval.get("freeze_sha256") != args.freeze_sha
            or approval.get("run_id") != config["run_id"]):
        raise ValueError("matching custodian authorization and exact batch9.dat required")
    if args.phase == "labels":
        if not args.escrowed_prediction:
            raise ValueError("label release requires escrowed predictions")
        seal = read(args.escrowed_prediction)
        if (sha(seal) != approval.get("prediction_sha256")
                or json_value(seal)["freeze_sha256"] != args.freeze_sha
                or json_value(seal)["run_id"] != config["run_id"]):
            raise ValueError("escrowed prediction does not match the label release")
    elif args.escrowed_prediction:
        raise ValueError("feature projection has no prediction input")
    if args.output.exists():
        raise ValueError("projection destination already exists")
    raw = read(args.source)
    if sha(raw) != approval.get("raw_sha256"):
        raise ValueError("source digest differs from the custodian's approved source")
    blob = b"".join(project(raw, config["expected_rows"], args.phase))
    with args.output.open("xb") as out:
        out.write(blob)
        out.flush()
        os.fsync(out.fileno())
    print(sha(blob))


if __name__ == "__main__":
    main()
