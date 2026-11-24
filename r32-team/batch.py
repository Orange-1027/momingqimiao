"""Export and receive a batch using the sealed R32-P3 evidence interfaces."""
import argparse
from pathlib import Path
import json
import zipfile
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
    send.add_argument("--report", type=Path)
    send.add_argument("--swanlab", type=Path)
    send.add_argument("--reproduce", default="Use the registered design and preserved conditions with r32-p3/runner.py")
    receive = commands.add_parser("receive")
    for name in ("archive", "output", "base-kb"):
        receive.add_argument(name.replace("-", "_"), type=Path)
    receive.add_argument("--base-db", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        bundles = sorted(args.runs.glob("*/record.json"))
        ledger.require(bundles, "No sealed runs")
        handoff = {"reproduce": args.reproduce,
                   "report": args.report.read_text(encoding="utf-8-sig") if args.report else None,
                   "swanlab": ledger.load(args.swanlab) if args.swanlab else None}
        transfer.pack(args.archive, bundles, handoff=handoff)
    else:
        root = args.output
        transfer.unpack(args.archive, root / "inbox")
        db = root / "experiments.sqlite"
        def check(connection):
            groups = review.isolation_rows(connection)
            ledger.require(not groups["conflicts"], ledger.canonical(groups))

        by_id = sorted((root / "inbox").glob("*/record.json"))
        summary = ledger.ingest(db, by_id, args.base_db, check=check)
        isolation = review.isolation(db)
        ledger.require(not isolation["conflicts"], ledger.canonical(isolation))
        result = catalog.derive(catalog.entries(db))
        output = root / "review-queue"
        output.mkdir(exist_ok=True)
        for name, rows in result.items():
            (output / (name + ".jsonl")).write_bytes(
                "".join(ledger.canonical(row) + "\n" for row in rows).encode())
        catalog.write_knowledge(args.base_kb, output / "knowledge.sqlite", result["knowledge"])
        with zipfile.ZipFile(args.archive) as archive:
            info = json.loads(archive.read("manifest.json")).get("handoff") or {}
        if info.get("swanlab"):
            links = root / (args.archive.stem + "-swanlab.json")
            links.write_bytes((ledger.canonical(info["swanlab"]) + "\n").encode())
            review.attach_swanlab(db, links)
        if info.get("report"):
            (root / (args.archive.stem + "-report.md")).write_text(info["report"], encoding="utf8")
        print(ledger.canonical({"import": summary, "isolation": isolation,
                                "review_pending": {k: len(v) for k, v in result.items()}}))


if __name__ == "__main__":
    main()
