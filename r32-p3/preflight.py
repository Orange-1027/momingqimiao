"""Verify the frozen research baseline and a mounted lawful development state."""
import argparse
from pathlib import Path

import ledger as l
from runner import environment, module


def verify(task, event, historical, archive, a2):
    p2 = module()
    p1 = p2.p1
    spec, paths, proof = (p2.authorized_a2(a2) if task == "A" and event == 2
                           else p1.release(task, event, historical))
    l.protocol_identity(task, event, proof)
    root = archive / f"{task}-on"
    initial = root / "initial/checkpoint.npz"
    l.require(l.digest(initial) == spec["R1"]["checkpoint_sha256"], "Initial checkpoint differs")
    if event == 1:
        parent_files = {"checkpoint.npz": "sha256:" + l.digest(initial)}
    else:
        prior = p1.rul.archive_round(root, event - 1)
        parent_files = prior["selected_files"]
        p1.rul.archive_artifact(root, prior["selected"], parent_files)
        l.require((root / f"round-{event - 1:02d}/state").is_dir(), "Missing frozen history directory")
    return {"scope": l.SCOPE, "base_commit": l.git("rev-parse", l.BASE), "checkout": l.git("rev-parse", "HEAD"),
            "frozen_sdk_tree": l.git("rev-parse", l.BASE + ":platform_sdk"),
            "checked_out_sdk_tree": l.git("rev-parse", "HEAD:platform_sdk"),
            "protocol_sha256": l.digest(l.PROTOCOL), "requirements_sha256": l.digest(l.ROOT/"requirements.lock.txt"),
            "environment": environment(), "task": task, "event": event, "parent_files": parent_files,
            "authorized_projection": proof,
            "projection_files_verified": {role: l.digest(path) for role, path in paths.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--task", choices=("A", "B", "C"), required=True)
    ap.add_argument("--event", type=int, required=True)
    ap.add_argument("--historical", type=Path, required=True)
    ap.add_argument("--r30", type=Path, required=True)
    ap.add_argument("--a2-projection", type=Path)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    l.require(1 <= args.event <= 10, "Event outside R20 protocol")
    result = verify(args.task, args.event, args.historical, args.r30, args.a2_projection)
    if args.output:
        l.write_new(args.output, result)
    print(l.canonical(result))


if __name__ == "__main__":
    main()
