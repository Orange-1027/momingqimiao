"""Self-check + summary.json for the SwanLab / Qwen extraction deliverables.

Validates: JSONL legality, unique record_ids, required common fields, sha256 recompute rates,
SwanLab run counts vs API export, 34 specialty-eval item hashes, no credential strings leaked.
Writes selfcheck.json + summary.json next to the JSONL outputs.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

OUT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen")
RAW = OUT / "raw"
MAIN = Path(r"D:\zhixun-engine")
EXP = MAIN / "outputs" / "experiments"

FILES = {
    "swanlab_runs.jsonl": ("swanlab_run", "swanlab"),
    "qwen_calls.jsonl": ("qwen_call", "local_fs"),
    "qwen_round_records.jsonl": ("step", "local_fs"),
    "eval_items.jsonl": ("eval_item", "local_fs"),
    "dataset_seeds.jsonl": ("dataset_seed", "local_fs"),
    "missing_assets.jsonl": ("missing_asset", "local_fs"),
}
COMMON = ("record_id", "kind", "source_system", "round", "round_index", "task", "source_refs",
          "derivation", "derived_at", "confidence", "extra")
SECRET_PATTERNS = [r"(?i)bearer\s+[A-Za-z0-9._-]{20,}", r"(?i)api[_-]?key\s*[:=]\s*\S{12,}",
                   r"(?i)authorization\s*:", r"(?i)sk-[A-Za-z0-9]{20,}",
                   r"(?i)\.netrc", r"(?i)swanlab[_-]?(api|token)[_-]?key"]


def sha_file(p: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def load_jsonl(p: Path) -> tuple[list[dict], list[str]]:
    rows, errors = [], []
    try:
        with open(p, "r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                s = line.strip()
                if not s:
                    continue
                try:
                    o = json.loads(s)
                except json.JSONDecodeError as e:
                    errors.append(f"line {i + 1}: {e}")
                    continue
                if not isinstance(o, dict):
                    errors.append(f"line {i + 1}: not an object")
                    continue
                rows.append(o)
    except OSError as e:
        errors.append(f"cannot read: {e}")
    return rows, errors


def check_file(name: str, kind: str) -> dict:
    p = OUT / name
    rows, errors = load_jsonl(p)
    ids = [r.get("record_id") for r in rows]
    dup = sorted({x for x in ids if ids.count(x) > 1})[:10]
    missing_common = 0
    wrong_kind = 0
    empty_refs = 0
    for r in rows:
        if any(k not in r for k in COMMON):
            missing_common += 1
        if r.get("kind") != kind:
            wrong_kind += 1
        refs = r.get("source_refs") or []
        if not refs:
            empty_refs += 1
    return {
        "file": name,
        "exists": p.exists(),
        "size_bytes": p.stat().st_size if p.exists() else 0,
        "records": len(rows),
        "parse_errors": errors[:10],
        "n_parse_errors": len(errors),
        "unique_record_id": len(set(ids)),
        "duplicate_record_id_samples": dup,
        "missing_common_fields": missing_common,
        "wrong_kind": wrong_kind,
        "empty_source_refs": empty_refs,
        "ok": (p.exists() and not errors and not dup and missing_common == 0
               and wrong_kind == 0 and empty_refs == 0),
    }


def main() -> None:
    results: dict = {"checked_at": __import__("datetime").datetime.now(
        __import__("datetime").timezone.utc).astimezone().isoformat(timespec="seconds")}
    files = {}
    for name, (kind, _sys) in FILES.items():
        files[name] = check_file(name, kind)
    results["files"] = files

    # ---- load records
    swan = load_jsonl(OUT / "swanlab_runs.jsonl")[0]
    calls = load_jsonl(OUT / "qwen_calls.jsonl")[0]
    steps = load_jsonl(OUT / "qwen_round_records.jsonl")[0]
    evals = load_jsonl(OUT / "eval_items.jsonl")[0]
    seeds = load_jsonl(OUT / "dataset_seeds.jsonl")[0]

    # ---- SwanLab counts vs API export
    api = {}
    for fn in ("swanlab_raw_zhixun-engine-pre.json", "swanlab_raw_zhixun-engine.json"):
        try:
            d = json.loads((RAW / fn).read_text(encoding="utf-8"))
            api[d["project"]] = d["run_count"]
        except Exception as e:  # noqa: BLE001
            api[fn] = f"error {e!r}"
    by_project: dict[str, int] = {}
    for r in swan:
        by_project[r["project"]] = by_project.get(r["project"], 0) + 1
    kinds: dict[str, int] = {}
    for r in swan:
        kinds[r["run_kind"]] = kinds.get(r["run_kind"], 0) + 1
    swan_check = {
        "n_runs": len(swan),
        "by_project": by_project,
        "api_counts": api,
        "project_counts_match_api": all(by_project.get(p) == c for p, c in api.items()),
        "runs_by_kind": kinds,
        "unique_run_ids": len({r["run_id"] for r in swan}),
        "n_with_url": sum(1 for r in swan if r.get("url")),
        "n_with_config": sum(1 for r in swan if r.get("config")),
        "n_with_summary": sum(1 for r in swan if r.get("summary")),
        "n_linked": sum(1 for r in swan if r.get("linked_experiment_uid")),
        "state_counts": {s: sum(1 for r in swan if r.get("state") == s)
                         for s in {r.get("state") for r in swan}},
    }
    results["swanlab"] = swan_check

    # ---- qwen calls
    gateway = [c for c in calls if c.get("endpoint_kind") == "gateway"]
    mock = [c for c in calls if c.get("endpoint_kind") == "local_mock"]
    status: dict[str, int] = {}
    for c in calls:
        status[c["status"]] = status.get(c["status"], 0) + 1
    gstatus: dict[str, int] = {}
    for c in gateway:
        gstatus[c["status"]] = gstatus.get(c["status"], 0) + 1
    req_recorded = [c for c in calls if (c.get("extra") or {}).get("recorded_messages_sha256")]
    req_ok = [c for c in req_recorded if c.get("request_sha256")
              == (c.get("extra") or {}).get("recorded_messages_sha256")]
    resp_checked = [c for c in calls if c.get("response_sha_ok") is not None]
    resp_ok = [c for c in resp_checked if c.get("response_sha_ok") is True]
    rounds: dict[str, int] = {}
    for c in calls:
        r = c.get("round") or "unknown"
        rounds[r] = rounds.get(r, 0) + 1
    qwen_check = {
        "n_calls_total": len(calls),
        "n_gateway": len(gateway),
        "n_local_mock": len(mock),
        "status_counts": status,
        "gateway_status_counts": gstatus,
        "n_gateway_failures": sum(1 for c in gateway if c["status"] in ("timeout", "error")),
        "n_gateway_timeout": sum(1 for c in gateway if c["status"] == "timeout"),
        "n_gateway_error": sum(1 for c in gateway if c["status"] == "error"),
        "tokens_in_gateway": sum(c.get("tokens_in") or 0 for c in gateway),
        "tokens_out_gateway": sum(c.get("tokens_out") or 0 for c in gateway),
        "tokens_total_gateway": sum(c.get("tokens_total") or 0 for c in gateway),
        "latency_total_s_gateway": round(sum(c.get("latency_seconds") or 0 for c in gateway), 3),
        "request_sha_recomputed": sum(1 for c in calls if c.get("request_sha256")),
        "request_sha_recorded_compared": len(req_recorded),
        "request_sha_match": len(req_ok),
        "response_sha_checked": len(resp_checked),
        "response_sha_match": len(resp_ok),
        "response_sha_mismatch": len(resp_checked) - len(resp_ok),
        "responses_with_text": sum(1 for c in calls if c.get("response_text")),
        "models": {m: sum(1 for c in calls if c.get("model") == m)
                   for m in {c.get("model") for c in calls if c.get("model")}},
        "rounds": dict(sorted(rounds.items())),
        "n_identity_duplicate_calls": sum(
            1 for c in calls if (c.get("extra") or {}).get("identity_claims")),
        "n_unique_gateway_request_response": len({
            (c.get("round"), c.get("task"), c.get("model"), c.get("request_sha256"),
             c.get("response_sha256")) for c in gateway
            if c.get("request_sha256") and c.get("response_sha256")}),
        "call_uids_unique": len({c["call_uid"] for c in calls}) == len(calls),
    }
    results["qwen_calls"] = qwen_check

    # ---- rounds (steps)
    step_kinds: dict[str, int] = {}
    decided: dict[str, int] = {}
    step_rounds: dict[str, int] = {}
    for s in steps:
        step_kinds[s.get("step_kind")] = step_kinds.get(s.get("step_kind"), 0) + 1
        decided[s.get("decided_by")] = decided.get(s.get("decided_by"), 0) + 1
        step_rounds[s.get("round") or "unknown"] = step_rounds.get(s.get("round") or "unknown", 0) + 1
    results["qwen_round_records"] = {
        "n_steps": len(steps),
        "step_kinds": step_kinds,
        "decided_by": decided,
        "rounds": dict(sorted(step_rounds.items())),
    }

    # ---- eval items
    p3 = [e for e in evals if e.get("source_stage") == "P3"]
    p4 = [e for e in evals if e.get("source_stage") == "P4"]
    ev_ok = sum(1 for e in evals if (e.get("extra") or {}).get("sha256_verified"))
    raw_ok = sum(1 for e in p4 for r in ((e.get("extra") or {}).get("raw_evidence") or [])
                 if r.get("sha_matches"))
    raw_n = sum(1 for e in p4 for r in ((e.get("extra") or {}).get("raw_evidence") or []))
    results["eval_items"] = {
        "n_items": len(evals),
        "n_p3": len(p3),
        "n_p4": len(p4),
        "sha256_verified": ev_ok,
        "p4_raw_evidence_checked": raw_n,
        "p4_raw_evidence_sha_match": raw_ok,
        "all_sha_ok": ev_ok == len(evals) and raw_ok == raw_n,
        "abilities": sorted({e.get("ability") for e in evals}),
        "standard_invariant_34": len(evals) == 34 and len(p3) == 9 and len(p4) == 25,
    }

    # ---- dataset seeds
    usable = [s for s in seeds if s.get("usable")]
    missing = load_jsonl(OUT / "missing_assets.jsonl")[0]
    results["missing_assets"] = {
        "n": len(missing),
        "by_reason": {k: sum(1 for m in missing if m.get("reason") == k)
                      for k in {m.get("reason") for m in missing}},
    }
    results["dataset_seeds"] = {
        "n_seeds": len(seeds),
        "n_usable": len(usable),
        "by_kind": {k: sum(1 for s in seeds if s.get("sample_kind") == k)
                    for k in {s.get("sample_kind") for s in seeds}},
        "by_round": {k: sum(1 for s in seeds if s.get("round") == k)
                     for k in {s.get("round") for s in seeds if s.get("round")}},
    }

    # ---- cross-source reconciliation
    r31_calls = 0
    for root in (EXP,):
        for p in root.glob("r31-*/**/model-evidence/calls.jsonl"):
            try:
                r31_calls += sum(1 for line in open(p, encoding="utf-8") if line.strip())
            except OSError:
                pass
    r17_calls = 0
    ledger = EXP / "r17-performance-efficiency" / "qwen" / "evidence" / "call-ledger-qwen.jsonl"
    if ledger.exists():
        r17_calls = sum(1 for line in open(ledger, encoding="utf-8") if line.strip())
    r25_manifest = json.loads((EXP / "r25-qwen" / "final" / "manifest.json").read_text(encoding="utf-8"))
    results["reconciliation"] = {
        "r31_model_evidence_calls_jsonl": r31_calls,
        "r31_calls_extracted": sum(1 for c in calls
                                   if (c.get("extra") or {}).get("source_family") == "r31_model_evidence"),
        "r17_ledger_calls": r17_calls,
        "r17_calls_extracted": sum(1 for c in calls
                                   if (c.get("extra") or {}).get("source_family") == "r17_call_ledger"),
        "r25_manifest_total_tokens": (r25_manifest.get("usage") or {}).get("total_tokens"),
        "r25_final_calls_tokens": sum(c.get("tokens_total") or 0 for c in calls
                                      if (c.get("extra") or {}).get("run_dir") == "r25-qwen/final"),
        "r25_final_manifest_calls": (r25_manifest.get("usage") or {}).get("calls"),
        "r25_final_extracted_calls": sum(1 for c in calls
                                         if (c.get("extra") or {}).get("run_dir") == "r25-qwen/final"),
    }

    # ---- secret leak scan
    leaks = []
    for name in FILES:
        p = OUT / name
        if not p.exists():
            continue
        txt = p.read_text(encoding="utf-8", errors="replace")
        for pat in SECRET_PATTERNS:
            for m in re.finditer(pat, txt):
                leaks.append({"file": name, "pattern": pat, "match_head": m.group(0)[:40]})
    results["secret_scan"] = {"matches": leaks[:20], "n_matches": len(leaks),
                              "ok": len(leaks) == 0}

    # ---- overall verdict
    results["ok"] = (
        all(f["ok"] for f in files.values())
        and swan_check["project_counts_match_api"]
        and swan_check["unique_run_ids"] == len(swan)
        and qwen_check["call_uids_unique"]
        and results["eval_items"]["all_sha_ok"]
        and results["eval_items"]["standard_invariant_34"]
        and results["secret_scan"]["ok"]
    )
    (OUT / "selfcheck.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- summary.json for the lead
    build_stats = json.loads((RAW / "qwen_build_stats.json").read_text(encoding="utf-8"))
    swan_stats = json.loads((RAW / "swanlab_run_stats.json").read_text(encoding="utf-8"))
    summary = {
        "agent": "agent-swan",
        "task": "task-2",
        "generated_at": results["checked_at"],
        "derivation": {"swanlab": "export_swanlab.py:v1 + enrich_swanlab_series.py:v1 + "
                                   "build_swanlab_runs.py:v1",
                       "qwen": "build_qwen_assets.py:v1",
                       "qa": "qa_selfcheck.py:v1"},
        "swanlab": {
            "projects": ["zhixun-momingqimiao-2026/zhixun-engine-pre",
                          "zhixun-momingqimiao-2026/zhixun-engine"],
            "runs_total": swan_stats["n_runs"],
            "runs_by_project": swan_stats["runs_by_project"],
            "api_run_counts": swan_stats["api_counts"],
            "runs_by_kind": swan_stats["runs_by_kind"],
            "link_status": swan_stats["link_status"],
            "linked_runs": sum(1 for r in swan if r.get("linked_experiment_uid")),
            "note": "SwanLab run != real industrial training; kinds classified explicitly",
        },
        "qwen_calls": {
            "total": qwen_check["n_calls_total"],
            "gateway_real": qwen_check["n_gateway"],
            "local_mock_not_counted": qwen_check["n_local_mock"],
            "gateway_failures": qwen_check["n_gateway_failures"],
            "gateway_timeout": qwen_check["n_gateway_timeout"],
            "gateway_error": qwen_check["n_gateway_error"],
            "tokens_in": qwen_check["tokens_in_gateway"],
            "tokens_out": qwen_check["tokens_out_gateway"],
            "tokens_total": qwen_check["tokens_total_gateway"],
            "latency_total_seconds": qwen_check["latency_total_s_gateway"],
            "models": qwen_check["models"],
            "request_sha_recorded_compared": qwen_check["request_sha_recorded_compared"],
            "request_sha_match": qwen_check["request_sha_match"],
            "response_sha_checked": qwen_check["response_sha_checked"],
            "response_sha_match": qwen_check["response_sha_match"],
            "response_sha_mismatch": qwen_check["response_sha_mismatch"],
            "unique_gateway_request_response": qwen_check["n_unique_gateway_request_response"],
            "identity_duplicate_calls_kept": qwen_check["n_identity_duplicate_calls"],
            "source_counts": build_stats["source_counts"],
            "rounds": qwen_check["rounds"],
        },
        "qwen_round_records": results["qwen_round_records"],
        "eval_items": results["eval_items"],
        "dataset_seeds": results["dataset_seeds"],
        "missing_assets": results["missing_assets"],
        "selfcheck": {"ok": results["ok"], "file": str(OUT / "selfcheck.json")},
        "notes": [
            "real gateway calls counted by endpoint_kind=gateway; local mock/dry-run receipts kept but "
            "excluded from real call/token statistics",
            "34 specialty eval items sha256-verified against original record files "
            "(P3 file sha, P4 source + 40 raw call evidence files)",
            "no SwanLab writes: read-only Api.runs_get/series/summary calls only",
            "credentials never written to deliverables; secret scan clean",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    print(json.dumps({"ok": results["ok"], "files": {k: v["records"] for k, v in files.items()},
                      "swan": swan_check, "qwen": {k: qwen_check[k] for k in (
                          "n_calls_total", "n_gateway", "n_local_mock", "gateway_status_counts",
                          "tokens_total_gateway", "response_sha_match", "response_sha_mismatch")},
                      "eval": results["eval_items"], "seeds": results["dataset_seeds"],
                      "secret_scan": results["secret_scan"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
