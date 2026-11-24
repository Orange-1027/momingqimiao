"""R32-P0 agent-local extraction self-check.

Validates all local JSONL deliverables: parseability, unique record_id, kind whitelist,
required common/specific fields, source_refs existence, protocol consistency, mock exclusion,
cross references, and sampled re-reads recorded by extract_local_assets.py.

Writes _cache/selfcheck.json and updates summary.json["selfcheck"].
Exit code 0 only if no hard errors (warnings allowed and counted).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import el_common as E  # noqa: E402

OUT = E.OUT
CACHE = E.CACHE

FILES = [
    "run_containers.jsonl", "experiments.jsonl", "steps.jsonl", "candidates.jsonl",
    "report_assets.jsonl", "git_commits.jsonl", "dataset_seeds.jsonl", "missing_assets.jsonl",
]
KINDS = {"run_container", "experiment", "step", "candidate", "report_asset", "missing_asset",
         "dataset_seed", "source_file", "qwen_call", "swanlab_run", "knowledge_seed", "eval_item"}
COMMON = ["record_id", "kind", "source_system", "round", "round_index", "task", "source_refs",
          "derivation", "derived_at", "confidence", "extra"]
SPECIFIC = {
    "run_container": ["container_path", "family", "container_kind", "protocol", "scope",
                      "quality_grade"],
    "experiment": ["experiment_uid", "experiment_kind", "decision_source", "scope", "protocol",
                   "primary_metric", "promotion_result", "recoverability", "quality_grade"],
    "step": ["step_uid", "step_kind", "step_index", "decided_by"],
    "candidate": ["candidate_uid", "artifact_sha256", "metrics"],
    "report_asset": ["report_path", "title", "doc_type"],
    "missing_asset": ["missing_id", "expected_asset", "reason", "impact"],
    "dataset_seed": ["dataset_uid", "path", "format", "sample_kind"],
}
PROTOCOL_BY_INDEX = {True: "pre_R20_legacy", False: "R20_high_utilization"}


def check():
    result = {
        "generated_at": E.now_iso(),
        "files": {},
        "hard_errors": [],
        "warnings": [],
        "checks": {},
    }
    rows_by_file = {}
    all_ids = Counter()
    all_kinds = Counter()
    for fn in FILES:
        p = OUT / fn
        rows = []
        if not p.exists():
            result["hard_errors"].append(f"missing output file {fn}")
            result["files"][fn] = {"exists": False, "rows": 0}
            rows_by_file[fn] = rows
            continue
        bad_json = 0
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                bad_json += 1
                if bad_json <= 10:
                    result["hard_errors"].append(f"{fn}:{i} bad json: {exc}")
                continue
            rows.append(obj)
            all_ids[obj.get("record_id")] += 1
            all_kinds[obj.get("kind")] += 1
        result["files"][fn] = {
            "exists": True, "rows": len(rows), "bad_json": bad_json,
            "kinds": dict(Counter(r.get("kind") for r in rows)),
        }
        rows_by_file[fn] = rows
    # record_id uniqueness (across all files)
    dup = [(rid, n) for rid, n in all_ids.items() if n > 1]
    result["checks"]["n_records"] = sum(len(v) for v in rows_by_file.values())
    result["checks"]["n_unique_record_ids"] = len(all_ids)
    result["checks"]["n_duplicate_record_ids"] = len(dup)
    if dup:
        result["hard_errors"].append(f"duplicate record_id: {dup[:10]}")
    # kinds
    bad_kinds = {k: v for k, v in all_kinds.items() if k not in KINDS}
    result["checks"]["kinds"] = dict(all_kinds)
    if bad_kinds:
        result["hard_errors"].append(f"invalid kind(s): {bad_kinds}")
    # per-record field checks
    missing_common = Counter()
    missing_specific = Counter()
    invalid_refs = Counter()
    invalid_ref_examples = []
    n_refs_checked = 0
    n_refs_missing = 0
    null_required = Counter()
    protocol_conflicts = []
    mock_mislabeled = []
    bad_conf = 0
    bad_derived_at = 0
    exp_uids = set()
    for fn, rows in rows_by_file.items():
        for r in rows:
            kind = r.get("kind")
            for f in COMMON:
                if f not in r:
                    missing_common[f] += 1
            for f in SPECIFIC.get(kind, []):
                if f not in r:
                    missing_specific[f"{kind}.{f}"] += 1
            conf = r.get("confidence")
            if not isinstance(conf, (int, float)) or not (0 <= conf <= 1):
                bad_conf += 1
            da = r.get("derived_at")
            if not isinstance(da, str) or "T" not in da:
                bad_derived_at += 1
            refs = r.get("source_refs") or []
            if not refs:
                missing_common["source_refs_empty"] += 1
            for ref in refs:
                if not isinstance(ref, dict) or not ref.get("path"):
                    invalid_refs["malformed"] += 1
                    continue
                n_refs_checked += 1
                path = ref["path"]
                if path.startswith("git:") or path.startswith("http"):
                    continue
                if not E.valid_path(path):
                    invalid_refs[fn] += 1
                    n_refs_missing += 1
                    if len(invalid_ref_examples) < 20:
                        invalid_ref_examples.append({"file": fn, "rid": r.get("record_id"),
                                                     "path": path})
            if kind in ("experiment", "run_container"):
                ri = r.get("round_index")
                proto = r.get("protocol")
                if isinstance(ri, int):
                    expect = "pre_R20_legacy" if ri <= 19 else "R20_high_utilization"
                    if proto != expect:
                        protocol_conflicts.append({"record_id": r.get("record_id"),
                                                   "round_index": ri, "protocol": proto})
            if kind == "experiment":
                exp_uids.add(r.get("experiment_uid"))
                flags = (r.get("extra") or {}).get("evidence_flags") or {}
                if flags.get("real_industrial_training") and (
                        flags.get("is_mock_marker") or flags.get("is_smoke_marker")):
                    mock_mislabeled.append({"record_id": r.get("record_id"), "flags": flags})
                for f in ("experiment_uid", "experiment_kind", "protocol", "scope"):
                    if r.get(f) in (None, ""):
                        null_required[f"experiment.{f}"] += 1
            if kind == "step":
                for f in ("step_uid", "experiment_uid", "step_kind"):
                    if r.get(f) in (None, ""):
                        null_required[f"step.{f}"] += 1
    result["checks"]["missing_common_fields"] = dict(missing_common)
    result["checks"]["missing_specific_fields"] = dict(missing_specific)
    result["checks"]["source_refs"] = {
        "checked": n_refs_checked, "missing_paths": n_refs_missing,
        "invalid_by_file": dict(invalid_refs), "examples": invalid_ref_examples,
    }
    result["checks"]["null_required"] = dict(null_required)
    result["checks"]["protocol_conflicts"] = protocol_conflicts[:20]
    result["checks"]["protocol_conflict_count"] = len(protocol_conflicts)
    result["checks"]["mock_mislabeled_as_real"] = mock_mislabeled[:10]
    result["checks"]["n_experiment_uids"] = len(exp_uids)
    result["checks"]["bad_confidence"] = bad_conf
    result["checks"]["bad_derived_at"] = bad_derived_at
    # cross refs: steps/candidates -> experiments
    dangling = defaultdict(int)
    for fn in ("steps.jsonl", "candidates.jsonl"):
        for r in rows_by_file.get(fn, []):
            uid = r.get("experiment_uid")
            if uid and exp_uids and uid not in exp_uids:
                dangling[fn] += 1
    result["checks"]["dangling_experiment_uid"] = dict(dangling)
    # sampling re-read results
    sc_path = CACHE / "sampling_check.json"
    if sc_path.exists():
        sampling = json.loads(sc_path.read_text(encoding="utf-8"))
        result["checks"]["sampling"] = {
            "n": len(sampling),
            "pass": sum(1 for c in sampling if c.get("status") == "PASS"),
            "review": sum(1 for c in sampling if c.get("status") != "PASS"),
        }
    # hard error policy
    if missing_common.get("source_refs_empty"):
        result["hard_errors"].append(f"{missing_common['source_refs_empty']} records without source_refs")
    if n_refs_missing:
        result["hard_errors"].append(f"{n_refs_missing} source_refs paths do not exist")
    if mock_mislabeled:
        result["hard_errors"].append(f"{len(mock_mislabeled)} mock/smoke runs flagged real_industrial_training")
    if len(protocol_conflicts):
        result["hard_errors"].append(f"{len(protocol_conflicts)} protocol/round_index conflicts")
    if bad_json:
        result["hard_errors"].append(f"{bad_json} unparseable JSONL lines")
    result["ok"] = len(result["hard_errors"]) == 0
    return result


def main():
    res = check()
    CACHE.mkdir(parents=True, exist_ok=True)
    E.write_json(CACHE / "selfcheck.json", res)
    summary_path = OUT / "summary.json"
    if summary_path.exists():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
        summary["selfcheck"] = {
            "ok": res["ok"],
            "n_records": res["checks"]["n_records"],
            "n_unique_record_ids": res["checks"]["n_unique_record_ids"],
            "duplicate_record_ids": res["checks"]["n_duplicate_record_ids"],
            "source_refs_checked": res["checks"]["source_refs"]["checked"],
            "source_refs_missing": res["checks"]["source_refs"]["missing_paths"],
            "protocol_conflicts": res["checks"]["protocol_conflict_count"],
            "mock_mislabeled": len(res["checks"]["mock_mislabeled_as_real"]),
            "hard_errors": res["hard_errors"],
            "warnings": res["warnings"][:20],
        }
        E.write_json(summary_path, summary)
    checks_out = {k: v for k, v in res["checks"].items() if k != "missing_specific_fields"}
    print(json.dumps({"ok": res["ok"], "files": res["files"], "checks": checks_out},
                     ensure_ascii=False, indent=2)[:6000])
    if res["hard_errors"]:
        print("\nHARD ERRORS:")
        for e in res["hard_errors"]:
            print(" -", e)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
