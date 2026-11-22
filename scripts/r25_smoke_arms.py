"""One-round smoke test for the registered R25 continuation arms (no selection).

Development tool: builds the frozen R20 R1 projection for one task, continues the
official checkpoint with each registered arm, and prints the validation metric so
a broken mechanism is found before a full ten-round run.  It never writes to an
experiment directory and never scores the locked terminal set.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk/sdk"), str(ROOT / "scripts"),
                str(ROOT / "platform_sdk"), str(ROOT / "src")]

from run_r20_replay import Protocol
from baselines.train import continuation_options, train_run


def main(args):
    protocol = Protocol(args.protocol_dir, "high_utilization", args.task, args.baseline, args.data)
    with tempfile.TemporaryDirectory(prefix="r25-smoke-") as temporary:
        root = Path(temporary)
        paths, evidence = protocol.project(1, root / "projection-01")
        results = {}
        for arm in args.arms:
            options = continuation_options(args.task, arm)
            output = root / f"train-{arm}"
            report = train_run(args.task, paths["train"], paths["validation"], output,
                               resume=protocol.checkpoint, stage_id=f"r25-smoke-{args.task}-{arm}",
                               final_validation_only=True, **options)
            results[arm] = {
                "options": options,
                "before": report["validation_before"],
                "after": report["validation_after"],
                "rows": report["train_rows"],
                "epochs": report["final_epochs"] - report["initial_epochs"],
                "sampling": report.get("sampling"),
                "fit_filter": report.get("fit_filter"),
            }
        print(json.dumps({"task": args.task, "round": 1,
                          "fit_rows": evidence["cumulative_fit_rows"],
                          "validation_rows": evidence["validation_rows"],
                          "results": results}, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("protocol-dir", "baseline", "data"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--arms", nargs="+", required=True)
    main(parser.parse_args())
