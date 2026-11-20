"""Round-thirteen reference table and increment matrix.

Two machine-checked tables:

* ``reference-table.json`` -- the inherited results this round cites (gas S1
  anchors, local M0, engine static / temporal control / R11 candidate gate,
  bearing frozen scale correction, the accepted R11 image), each with the exact
  artefact path, its sha256 and a presence check.
* ``increment-matrix.json`` -- what round thirteen itself produced, one row per
  work package, again with path + sha256 + presence, plus the evidence class and
  the claim the row is allowed to support.

Every row is verified against the file system; a missing path is recorded as
``exists: false`` instead of being silently dropped.

Usage:
    python scripts/round13_tables.py
    python scripts/round13_tables.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/experiments/d5r13/tables"
REFERENCE = OUT / "reference-table.json"
INCREMENT = OUT / "increment-matrix.json"

REFERENCE_ROWS = [
    {
        "id": "gas.s1.control",
        "claim": "frozen S1 control six-batch equal-weight Macro-F1 0.6193005055080643",
        "path": "outputs/experiments/d5r12/gas-perf/result.json",
        "probe": "0.6193005055080643",
    },
    {
        "id": "gas.s1.r6",
        "claim": "frozen R6-boundary-hard 0.6903820357632638 (dev selection from ten arms)",
        "path": "outputs/experiments/d5r12/gas-perf/result.json",
        "probe": "0.6903820357632638",
    },
    {
        "id": "gas.local-m0",
        "claim": "local from-scratch M0 route six-batch 0.754392 (performance reference "
                 "and training-method source; not a formal initial artefact)",
        "path": "outputs/experiments/d5r5-gas/gas-r5-20261112T181651Z/result.json",
        "probe": "0.754",
    },
    {
        "id": "engine.official-static",
        "claim": "official static pooled RMSE 54.449464 on the same development stream",
        "path": "outputs/experiments/d5r11/engine/result.json",
        "probe": "54.4494",
    },
    {
        "id": "engine.temporal-strong-control",
        "claim": "frozen temporal strong control pooled RMSE 50.396472",
        "path": "outputs/experiments/d5r11/engine/result.json",
        "probe": "50.3964",
    },
    {
        "id": "engine.r11-candidate-gate",
        "claim": "R11 original-format continuation candidate 5e2b6517..., industrial "
                 "gate not promoted",
        "path": "outputs/experiments/d5r11/engine/result.json",
        "probe": "5e2b6517",
    },
    {
        "id": "bearing.frozen-scale",
        "claim": "frozen scale correction five-event mean 339.231810 minutes, candidate "
                 "ea3e9928..., binding proof e6d088bc...",
        "path": "outputs/experiments/d5r11/bearing/runs/delivery-bound/evidence/aggregation.json",
        "probe": "339.2318",
    },
    {
        "id": "r11.accepted-image",
        "claim": "R11 accepted delivery image sha256 3628e2d9..., acceptance "
                 "5aa37d2c...",
        "path": "outputs/experiments/d5r11/delivery/runs/20261113T204013Z/acceptance.json",
        "probe": None,
    },
    {
        "id": "r12.protocol",
        "claim": "R12 frozen round protocol body sha256 daed226b...",
        "path": "outputs/experiments/d5r12/protocol/protocol.json",
        "probe": None,
    },
]

INCREMENT_ROWS = [
    {
        "id": "r13.protocol",
        "work_package": "WP0",
        "claim": "round-thirteen protocol frozen before any run (body sha256)",
        "path": "outputs/experiments/d5r13/protocol/protocol.json",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    },
    {
        "id": "r13.frozen-assets",
        "work_package": "WP0",
        "claim": "R11 image + R12 products + frozen configs snapshot (19,662 files) "
                 "and mid-round re-check ok",
        "path": "outputs/experiments/d5r13/registry/frozen-assets.json",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    },
    {
        "id": "r13.lead-recheck.inherited",
        "work_package": "WP0",
        "claim": "Lead independent recomputation of the inherited gas anchors from "
                 "sealed probabilities (|delta| = 0)",
        "path": "outputs/experiments/d5r13/lead-recheck/inherited-anchors.json",
        "evidence_class": "DEV_REPLAY",
    },
    {
        "id": "r13.clean-tests",
        "work_package": "WP0",
        "claim": "full unit suite green (512 tests, skipped=6)",
        "path": "outputs/experiments/d5r13/clean-tests/clean-tests.json",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    },
    {
        "id": "r13.gas.paired",
        "work_package": "gas",
        "claim": "S1 four-arm paired first-round-adaptation x R6 experiment, mechanism "
                 "attribution, budget-dose and sampling ablation",
        "path": "outputs/experiments/d5r13/gas-perf/result.json",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    },
    {
        "id": "r13.gas.sample-index",
        "work_package": "gas",
        "claim": "per-round gas sample index from the 1,349-row first-round pool to the "
                 "batch8 frontier",
        "path": "outputs/experiments/d5r13/gas-perf/sample-index.json",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    },
    {
        "id": "r13.engine",
        "work_package": "engine",
        "claim": "same-parent original-format continuation: diagnosis, four "
                 "pre-registered single-factor arms, causal-window teacher",
        "path": "outputs/experiments/d5r13/engine/result.json",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    },
    {
        "id": "r13.bearing",
        "work_package": "bearing",
        "claim": "same-parent continuation: whole-device balance, partial-layer / "
                 "anchored shrinkage, 40 Hz robustness and applicability domain",
        "path": "outputs/experiments/d5r13/bearing/result.json",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    },
    {
        "id": "r13.qwen-chain",
        "work_package": "qwen",
        "claim": "evidence-pack actionability, token reconciliation, local Mock "
                 "end-to-end, corrected call matrix",
        "path": "outputs/experiments/d5r13/harness-qwen/result.json",
        "evidence_class": "MOCK / SYNTHETIC_ONLY / DEV_REPLAY",
    },
    {
        "id": "r13.qwen-samples",
        "work_package": "qwen",
        "claim": "three-task decision sample library with quality audit and frozen "
                 "splits",
        "path": "outputs/experiments/d5r13/qwen-samples/result.json",
        "evidence_class": "SYNTHETIC_ONLY / DEV_REPLAY / A_SIMULATED",
    },
    {
        "id": "r13.sampling-index",
        "work_package": "samples",
        "claim": "cross-track available / fitted / scoring-only coverage and the "
                 "sample-size/diversity ablation",
        "path": "outputs/experiments/d5r13/sampling-index/sampling-index.json",
        "evidence_class": "A_SIMULATED / DEV_REPLAY",
    },
    {
        "id": "r13.verification",
        "work_package": "verify",
        "claim": "independent adversarial verification of every headline claim",
        "path": "outputs/experiments/d5r13/verification/result.json",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
    },
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_row(row: dict) -> dict:
    path = ROOT / row["path"]
    entry = dict(row)
    entry["exists"] = path.is_file()
    if not path.is_file():
        entry["sha256"] = None
        entry["bytes"] = None
        entry["probe_found"] = None
        return entry
    entry["bytes"] = path.stat().st_size
    entry["sha256"] = sha256_file(path)
    probe = row.get("probe")
    if probe is None:
        entry["probe_found"] = None
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
        entry["probe_found"] = probe in text
    return entry


def build() -> tuple[dict, dict]:
    reference = {
        "schema": "zxe-round13-reference-table/1.0",
        "round": 13,
        "note": ("inherited results this round cites; every row is checked for "
                 "presence and, where a probe string is registered, for the "
                 "number or sha actually appearing in the cited artefact"),
        "rows": [verify_row(row) for row in REFERENCE_ROWS],
    }
    increment = {
        "schema": "zxe-round13-increment-matrix/1.0",
        "round": 13,
        "note": ("what round thirteen itself produced; a row counts as delivered "
                 "only when the artefact exists"),
        "rows": [verify_row(row) for row in INCREMENT_ROWS],
    }
    for table in (reference, increment):
        for row in table["rows"]:
            row.pop("probe", None)
    return reference, increment


def summarise(table: dict) -> dict:
    rows = table["rows"]
    missing = [row["id"] for row in rows if not row["exists"]]
    probe_failed = [row["id"] for row in rows if row.get("probe_found") is False]
    return {"n_rows": len(rows), "missing": missing,
            "probe_failed": probe_failed,
            "ok": not missing and not probe_failed}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    reference, increment = build()
    ref_summary = summarise(reference)
    inc_summary = summarise(increment)
    if args.check:
        ok = True
        problems = []
        for path, table in ((REFERENCE, reference),
                            (INCREMENT, increment)):
            if not path.is_file():
                problems.append({"missing_table": path.name})
                ok = False
                continue
            stored = json.loads(path.read_text(encoding="utf-8"))
            live = {row["id"]: row.get("sha256") for row in table["rows"]}
            for row in stored.get("rows") or []:
                current = live.get(row["id"])
                if row.get("sha256") != current:
                    ok = False
                    problems.append({"id": row["id"],
                                     "stored": row.get("sha256"),
                                     "current": current})
        print(json.dumps({"ok": ok, "problems": problems[:10]},
                         ensure_ascii=False))
        return 0 if ok else 1
    REFERENCE.write_text(json.dumps(reference, ensure_ascii=False, indent=2,
                                    sort_keys=True) + "\n", encoding="utf-8")
    INCREMENT.write_text(json.dumps(increment, ensure_ascii=False, indent=2,
                                    sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "reference": {"path": REFERENCE.relative_to(ROOT).as_posix(),
                      "sha256": sha256_file(REFERENCE),
                      **ref_summary},
        "increment": {"path": INCREMENT.relative_to(ROOT).as_posix(),
                      "sha256": sha256_file(INCREMENT),
                      **inc_summary},
    }, ensure_ascii=False, indent=2))
    return 0 if (ref_summary["ok"] and inc_summary["ok"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
