"""Export and receive a batch using the sealed R32-P3 evidence interfaces."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r32-p3"))
import catalog
import ledger
import review
import transfer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    send = commands.add_parser("export")
    send.add_argument("archive", type=Path)
    send.add_argument("runs", type=Path)
    receive = commands.add_parser("receive")
    for name in ("archive", "output", "base-kb"):
        receive.add_argument(name.replace("-", "_"), type=Path)
    receive.add_argument("--base-db", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        bundles = sorted(args.runs.glob("*/record.json"))
        ledger.require(bundles, "No sealed runs")
        transfer.pack(args.archive, bundles)
    else:
        root = args.output
        transfer.unpack(args.archive, root / "inbox")
        db = root / "experiments.sqlite"
        summary = ledger.ingest(db, sorted((root / "inbox").glob("*/record.json")), args.base_db)
        isolation = review.isolation(db)
        ledger.require(not isolation["conflicts"], ledger.canonical(isolation))
        result = catalog.derive(catalog.entries(db))
        output = root / "review-queue"
        output.mkdir(exist_ok=True)
        for name, rows in result.items():
            (output / (name + ".jsonl")).write_bytes(
                "".join(ledger.canonical(row) + "\n" for row in rows).encode())
        catalog.write_knowledge(args.base_kb, output / "knowledge.sqlite", result["knowledge"])
        print(ledger.canonical({"import": summary, "isolation": isolation,
                                "review_pending": {k: len(v) for k, v in result.items()}}))


if __name__ == "__main__":
    main()
