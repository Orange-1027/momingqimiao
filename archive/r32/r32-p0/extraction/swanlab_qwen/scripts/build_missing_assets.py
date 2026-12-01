"""Build missing_assets.jsonl: assets that cannot be recovered (never_saved / overwritten / unknown).

Per r32-p0/schema/records.md kind=missing_asset. No fabricated data.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

MAIN = Path(r"D:\zhixun-engine")
OUT = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0\extraction\swanlab_qwen")
DERIVATION = "build_missing_assets.py:v1"
NOW = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def load_jsonl(p: Path) -> list[dict]:
    rows = []
    try:
        with open(p, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    rows.append(json.loads(s))
    except OSError:
        pass
    return rows


def rec(mid: str, expected: str, reason: str, refs: list[dict], impact: str,
        round_label: str | None, extra: dict | None = None) -> dict:
    return {
        "record_id": f"local_fs:missing_asset:{mid}",
        "kind": "missing_asset",
        "source_system": "local_fs",
        "round": round_label,
        "round_index": None,
        "task": None,
        "source_refs": refs,
        "derivation": DERIVATION,
        "derived_at": NOW,
        "confidence": 0.9,
        "missing_id": mid,
        "expected_asset": expected,
        "reason": reason,
        "evidence_refs": refs,
        "impact": impact,
        "extra": extra or {},
    }


def main() -> None:
    swan = load_jsonl(OUT / "swanlab_runs.jsonl")
    calls = load_jsonl(OUT / "qwen_calls.jsonl")
    rows: list[dict] = []

    # 1) SwanLab runs with local artifacts missing / unmatched
    for r in swan:
        st = (r.get("extra") or {}).get("link_status")
        if st == "run_dir_recorded_missing":
            rows.append(rec(
                "swanlab_run_dir_" + str(r["run_id"]),
                f"local swanlab run dir recorded in run metadata: {r['extra'].get('linked_local_path')}",
                "overwritten",
                [{"url": r.get("url"), "note": f"cloud run {r['project']}/{r['name']}"}],
                "local swanlog artifacts gone after archive pruning; cloud summary/config/labels still "
                "available (log_metrics via API series). Training artifacts themselves must be traced "
                "through the experiment archive, not this run dir.",
                "D0" if r["project"].endswith("-pre") else None,
                {"swanlab_run": r["name"], "project": r["project"]},
            ))
        elif st == "unmatched":
            rows.append(rec(
                "swanlab_run_unmatched_" + str(r["run_id"]),
                f"local source artifact for cloud run {r['name']}",
                "unknown",
                [{"url": r.get("url"), "note": f"cloud run {r['project']}/{r['name']}"}],
                "cloud run exists but no matching local run dir/report was found; its numbers are "
                "report-derived. Do not treat as locally reproducible without further tracing.",
                "R17" if "r17" in str(r["name"]).lower() else None,
                {"swanlab_run": r["name"], "project": r["project"]},
            ))

    # 2) early Qwen rounds: docs/scripts exist, per-call receipts never saved
    early = [
        ("R6", ["D:/zhixun-engine/docs/qwen-round5.md", "D:/zhixun-engine/scripts/round6_qwen.py"]),
        ("R7", ["D:/zhixun-engine/docs/qwen-decision-stream.md", "D:/zhixun-engine/scripts/round7_qwen.py"]),
        ("R8", ["D:/zhixun-engine/docs/qwen-native-sdk.md", "D:/zhixun-engine/scripts/round8_qwen.py"]),
        ("R9", ["D:/zhixun-engine/docs/qwen-checklist-20261113.md", "D:/zhixun-engine/scripts/round9_qwen_diagnosis.py"]),
        ("R10", ["D:/zhixun-engine/scripts/round10_qwen_diagnostics.py"]),
        ("R11", ["D:/zhixun-engine/scripts/round11_harness_qwen.py"]),
        ("R12", ["D:/zhixun-engine/scripts/round12_harness_qwen.py"]),
        ("R13", ["D:/zhixun-engine/scripts/round13_harness_qwen.py",
                 "D:/zhixun-engine/scripts/round13_qwen_samples.py"]),
    ]
    for rnd, refs in early:
        existing = [p for p in refs if Path(p).exists()]
        rows.append(rec(
            f"qwen_percall_receipts_{rnd.lower()}",
            f"per-call Qwen request/response receipts for {rnd}",
            "never_saved",
            [{"path": p} for p in existing] or [{"path": "D:/zhixun-engine/docs", "note": "docs only"}],
            "round-level design/decisions documented, but raw model receipts (prompt/response sha256, "
            "tokens, latency per call) were not persisted -> cannot build SFT pairs or exact call counts "
            "for this round; docs/useful only as knowledge evidence.",
            rnd,
            {"rounds": rnd, "evidence_level": "doc_only", "note": "no per-call dumps found in outputs tree"},
        ))

    # 3) audit-only calls: response text not retained
    audit_rounds: dict[str, int] = {}
    for c in calls:
        if (c.get("extra") or {}).get("source_family") == "native_provider_audit":
            r = c.get("round") or "unknown"
            audit_rounds[r] = audit_rounds.get(r, 0) + 1
    for rnd, n in sorted(audit_rounds.items()):
        rows.append(rec(
            "qwen_response_text_audit_only_" + rnd.lower(),
            f"raw Qwen response text for {n} provider-audit-only calls in {rnd}",
            "never_saved",
            [{"path": "D:/zhixun-engine/outputs/experiments", "locator": "**/native_provider_audit.jsonl",
              "note": "audit logs only carry tokens/latency/status, not response text"}],
            "token/latency/status recorded, but no response text and no prompt text -> these calls can only "
            "be counted as evidence of gateway usage, not used as SFT/DPO samples without re-running.",
            rnd,
            {"n_calls": n},
        ))

    # 4) d4 mock-chain receipts are mock by design; note the absence of real call evidence
    rows.append(rec(
        "d4_qwen_mock_chain_no_real_receipts",
        "real Gateway receipts for the d4-qwen mock-chain experiment",
        "external_only",
        [{"path": "D:/zhixun-engine/outputs/experiments/d4-qwen/mock-chain-20261112T143000Z",
          "note": "mock decision chain, no model endpoint contacted"}],
        "the mock chain validates wiring only; it cannot support Qwen quality/token claims.",
        "D4",
        {"mock_by_design": True},
    ))

    # 5) r25-qwen dry-run directories are structure-only (kept, not missing) - explicit note record
    rows.append(rec(
        "qwen_dryrun_records_structure_only",
        "model outputs for r25/r26/r28 dry-run record folders",
        "never_saved",
        [{"path": "D:/zhixun-engine/outputs/experiments/r25-qwen/smoke/dryrun-final-e2",
          "note": "manifest complete=false, usage.calls=0"},
         {"path": "D:/zhixun-engine/outputs/experiments/r26-qwen/preflight/replay-full"},
         {"path": "D:/zhixun-engine/outputs/experiments/r28-qwen/dryrun-check"}],
        "these 150 records are schema-validation dry runs with qwen=null/attempts=null; they were never "
        "meant to contain model output (kept as local_mock records, excluded from real-call statistics).",
        "R25",
        {"mock_by_design": True, "n_records": 150},
    ))

    with open(OUT / "missing_assets.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    print(f"wrote missing_assets.jsonl: {len(rows)} records")
    for r in rows:
        print(f"  {r['reason']:12} {r['missing_id']}")


if __name__ == "__main__":
    main()
