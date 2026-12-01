"""Prepare the smallest allowlisted local R20 research fixture."""
import argparse
import shutil
import sqlite3
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "r32-p3"))
import ledger
from preflight import verify

STATES = {"A": 6, "B": 8, "C": 7}
MODEL_SUFFIXES = {".npz", ".joblib", ".pkl", ".json", ".py"}
STATE_NAMES = {"decision.json", "history.jsonl", "training.json", "aux_declaration.json"}


def assemble(history, archive, knowledge, output):
    output.mkdir(parents=True)

    def copy(src, relative):
        dst = output / relative
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)

    for task, event in STATES.items():
        checked = verify(task, event, history, archive, None)
        if task == "A":
            folder = Path(f"r31-p3/matched/r{event:02d}/G2")
            manifest = output / "history" / folder / f"round-{event:02d}.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            ledger.write_new(manifest, {"projection": checked["authorized_projection"]})
            folder /= f"projection-{event:02d}"
            names = ("train.jsonl", "validation.jsonl")
        else:
            folder = Path(f"r31-p4/projections/{task}/r{event:02d}")
            manifest = output / "history" / folder / "release.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            ledger.write_new(manifest, {"proof": checked["authorized_projection"]})
            names = ("train.jsonl", "validation.jsonl")
        for name in names:
            copy(history / folder / name, Path("history") / folder / name)
        leaf = f"{task}-on"
        root = archive / leaf
        copy(root / "initial/checkpoint.npz", Path("r30") / leaf / "initial/checkpoint.npz")
        for number in range(1, event):
            prior = root / f"round-{number:02d}"
            copy(prior / "round-summary.json", Path("r30") / leaf / prior.name / "round-summary.json")
            for model in (prior / "candidate").glob("*"):
                if model.is_file() and model.suffix in MODEL_SUFFIXES:
                    copy(model, Path("r30") / leaf / model.relative_to(root))
        for path in (root / f"round-{event-1:02d}/state").rglob("*"):
            if path.is_file() and path.name in STATE_NAMES:
                copy(path, Path("r30") / leaf / path.relative_to(root))
    # Transfer only curated methods; historical raw records and detailed cases stay local.
    from contextlib import closing
    with closing(sqlite3.connect(knowledge.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(output / "knowledge.sqlite")) as db, db:
            db.execute("CREATE TABLE knowledge_items(id TEXT PRIMARY KEY)")
            db.execute(source.execute("SELECT sql FROM sqlite_master WHERE name='runtime_methods'").fetchone()[0])
            db.executemany("INSERT INTO runtime_methods VALUES (?,?,?,?,?,?,?,?,?,?)",
                           source.execute("SELECT * FROM runtime_methods"))
    ledger.write_new(output / "manifest.json", {
        "scope": ledger.SCOPE, "events": STATES,
        "distribution": "verify competition permissions for projections and weights before transferring",
        "files": {p.relative_to(output).as_posix(): ledger.digest(p) for p in sorted(output.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("history", "archive", "knowledge", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    assemble(a.history, a.archive, a.knowledge, a.output)
