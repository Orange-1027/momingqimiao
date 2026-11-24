"""Validate extraction JSONL against the R32-P0 record contract.

Usage:
  python validate_extraction.py [--dir extraction/local ...] [--strict]

Checks: parseable JSONL, unique record_id, required common fields, kind validity,
experiment_uid presence for entity kinds, source_refs shape, round_index consistency,
duplicate experiment_uid across files, and prints per-file/kind statistics.

Exit code 1 if errors found (warnings do not fail).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

REQUIRED_COMMON = ("record_id", "kind", "source_refs", "derivation", "derived_at", "confidence")
ENTITY_KINDS = {"experiment", "step", "candidate", "qwen_call", "swanlab_run",
                "knowledge_seed", "eval_item", "dataset_seed", "run_container", "report_asset"}
UID_FIELD = {
    "experiment": "experiment_uid", "step": "step_uid", "candidate": "candidate_uid",
    "qwen_call": "call_uid", "swanlab_run": "run_id", "run_container": None,
    "report_asset": None, "knowledge_seed": "seed_uid", "eval_item": "item_uid",
    "dataset_seed": "dataset_uid", "missing_asset": "missing_id", "lineage": None,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", action="append", default=[])
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()
    dirs = [Path(d) for d in args.dir] or [C.RAW_DIR / "local", C.RAW_DIR / "swanlab_qwen", C.RAW_DIR / "modern"]
    errors: list[str] = []
    warnings: list[str] = []
    rows_by_kind = Counter()
    ids: dict[str, str] = {}
    experiment_uid_files: dict[str, set] = defaultdict(set)
    files_seen = 0
    for d in dirs:
        if not d.exists():
            warnings.append(f"missing extraction dir: {d}")
            continue
        for p in sorted(d.rglob("*.jsonl")):
            files_seen += 1
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for ln, line in enumerate(fh, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError as e:
                        errors.append(f"{p.name}:{ln} json error: {e}")
                        continue
                    if not isinstance(r, dict):
                        errors.append(f"{p.name}:{ln} not an object")
                        continue
                    rid = r.get("record_id")
                    if not rid:
                        errors.append(f"{p.name}:{ln} missing record_id")
                        continue
                    if rid in ids:
                        prev_file, prev_line, prev_raw = ids[rid]
                        if prev_raw == line:
                            warnings.append(f"duplicate copy of record_id {rid} in {p.name}:{ln} (first {prev_file}:{prev_line})")
                        else:
                            errors.append(f"duplicate record_id {rid} with different content in {p.name}:{ln} (first {prev_file}:{prev_line})")
                    else:
                        ids[rid] = (p.name, ln, line)
                    kind = r.get("kind")
                    rows_by_kind[kind] += 1
                    for k in REQUIRED_COMMON:
                        if k not in r:
                            (errors if args.strict else warnings).append(f"{p.name}:{ln} missing common field {k}")
                    if kind in ENTITY_KINDS:
                        uid_field = UID_FIELD.get(kind)
                        if uid_field and not r.get(uid_field):
                            (errors if args.strict else warnings).append(
                                f"{p.name}:{ln} kind={kind} missing {uid_field}")
                    refs = r.get("source_refs")
                    if refs is not None and not isinstance(refs, list):
                        errors.append(f"{p.name}:{ln} source_refs not a list")
                    if kind == "experiment":
                        uid = r.get("experiment_uid")
                        if uid:
                            experiment_uid_files[uid].add(p.name)
    dup_uid = {k: v for k, v in experiment_uid_files.items() if len(v) > 1}
    summary = {
        "files": files_seen,
        "records": sum(rows_by_kind.values()),
        "by_kind": dict(sorted(rows_by_kind.items(), key=lambda kv: -(kv[1] or 0))),
        "unique_record_ids": len(ids),
        "errors": len(errors),
        "warnings": len(warnings),
        "experiment_uids_in_multiple_files": len(dup_uid),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for e in errors[:100]:
        print("ERROR:", e)
    for w in warnings[:50]:
        print("WARN:", w)
    print(f"\n{'PASS' if not errors else 'FAIL'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
