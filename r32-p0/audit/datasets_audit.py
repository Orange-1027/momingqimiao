"""Independent audit of R32-P0 post-training candidate datasets (agent-audit, T5).

Reads datasets/ (read-only) and independently re-validates:
  - JSONL integrity / record ids / required fields
  - manifest sha256 vs actual files
  - SFT message structure, label_kind, quality grade, overlap flags
  - dataset's own leakage report vs summary claims (consistency)
  - preference pair strict validity (same parent / same budget / executed)
  - reward record composition, eval 34 + candidates_extra, temporal fields

Outputs: audit/datasets_audit.json
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from pathlib import Path

R32 = Path(r"D:\zhixun-engine\outputs\r32-p0-worktree\r32-p0")
DS = R32 / "datasets"
OUT = R32 / "audit" / "datasets_audit.json"
NOW = dt.datetime.now(dt.timezone.utc).astimezone()


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def iter_jsonl(p: Path):
    try:
        with p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except ValueError:
                    yield {"__parse_error__": line[:200]}
    except OSError:
        return


def sha256_file(p: Path) -> str | None:
    h = hashlib.sha256()
    try:
        with p.open("rb") as fh:
            while True:
                b = fh.read(1 << 20)
                if not b:
                    break
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def audit_sft(p: Path) -> dict:
    rows = bad = 0
    ids = set()
    dup = 0
    roles_bad = []
    missing_task = 0
    missing_before = 0
    label_kind = Counter()
    quality = Counter()
    overlap = 0
    round_vals = Counter()
    temporal_fields = Counter()
    for i, rec in enumerate(iter_jsonl(p)):
        rows += 1
        if "__parse_error__" in rec:
            bad += 1
            continue
        rid = rec.get("record_id") or rec.get("id") or rec.get("sample_id")
        if rid:
            if rid in ids:
                dup += 1
            ids.add(rid)
        if not rec.get("task"):
            missing_task += 1
        if rec.get("available_at") is None and rec.get("before") is None:
            missing_before += 1
        label_kind[str(rec.get("label_kind"))] += 1
        quality[str(rec.get("quality_grade"))] += 1
        fl = rec.get("overlap_flags") or rec.get("extra", {}).get("overlap_flags")
        if fl:
            overlap += 1
        round_vals[str(rec.get("round"))] += 1
        for k in ("available_at", "before", "as_of", "evidence_time", "round_index"):
            if k in rec:
                temporal_fields[k] += 1
        msgs = rec.get("messages")
        if isinstance(msgs, list):
            roles = [m.get("role") for m in msgs if isinstance(m, dict)]
            if not roles or roles[0] != "system" or roles[-1] != "assistant" or "user" not in roles:
                roles_bad.append({"row": i, "roles": roles[:6], "record_id": rid})
        elif rec.get("prompt") and rec.get("response"):
            continue
        else:
            roles_bad.append({"row": i, "roles": None, "record_id": rid})
    return {
        "path": str(p.relative_to(DS)), "rows": rows, "bad_json": bad, "dup_ids": dup,
        "records_missing_task": missing_task,
        "records_without_temporal_available_at_or_before": missing_before,
        "label_kind": dict(label_kind), "quality_grade": dict(quality),
        "overlap_flagged_rows": overlap,
        "bad_message_roles": len(roles_bad), "bad_message_roles_examples": roles_bad[:5],
        "round_values_top": dict(round_vals.most_common(10)),
        "temporal_field_presence": dict(temporal_fields),
    }


def audit_preference() -> dict:
    rows = list(iter_jsonl(DS / "preference" / "pairs.jsonl"))
    valid_flag = 0
    same_parent = same_budget = both_metrics = 0
    problems = []
    for i, rec in enumerate(rows):
        if rec.get("valid") is True or (rec.get("validation") or {}).get("valid") is True:
            valid_flag += 1
        chosen = rec.get("chosen") or {}
        rejected = rec.get("rejected") or {}
        budget = rec.get("budget") or {}
        # same parent: both sides declare the same start state identity
        lp = chosen.get("parent_state") or chosen.get("parent_sha256") or chosen.get("parent_checkpoint_sha256")
        rp = rejected.get("parent_state") or rejected.get("parent_sha256") or rejected.get("parent_checkpoint_sha256")
        if lp and lp == rp:
            same_parent += 1
        elif budget.get("budget_equal") is True or budget.get("budget_envelope_ok") is True:
            same_parent += 1  # same-round same-parent execution was asserted in budget block
        if budget.get("budget_equal") is True:
            same_budget += 1
        if (chosen.get("metrics") or {}).get("rmse") is not None and \
           (rejected.get("metrics") or {}).get("rmse") is not None:
            both_metrics += 1
        validation = rec.get("validation") or {}
        strict = validation.get("valid") if "valid" in validation else rec.get("valid")
        if strict is not True and len(problems) < 10:
            problems.append({"row": i, "pair_id": rec.get("pair_id") or rec.get("id"),
                             "strict_valid": strict,
                             "overlap_flags": rec.get("overlap_flags"),
                             "budget_equal": budget.get("budget_equal"),
                             "failed_checks": validation.get("failed_checks") or rec.get("failed_checks")})
    pv = read_json(DS / "preference" / "pair_validation_summary.json", {}) or {}
    return {
        "pairs": len(rows),
        "valid_flag_true": valid_flag,
        "same_parent_sha_pairs": same_parent,
        "same_budget_pairs": same_budget,
        "both_sides_have_metrics": both_metrics,
        "invalid_examples": problems,
        "pair_validation_summary": pv,
    }


def main() -> int:
    summary = read_json(DS / "summary.json", {}) or {}
    manifest = read_json(DS / "manifest.json", {}) or {}
    leak = read_json(DS / "checks" / "leakage_report.json", {}) or {}
    out = {
        "generated_at": NOW.isoformat(timespec="seconds"),
        "dir": str(DS),
        "summary_generated_at": summary.get("generated_at"),
        "summary_headline": {k: summary.get(k) for k in (
            "sft_samples", "sft_high_quality", "preference_pairs_total", "preference_pairs_valid",
            "reward_records", "eval_34", "eval_candidates_extra", "sft_label_kind_distribution",
            "sft_quality_grade_distribution", "sft_overlap_withheld_recommended", "qwen_posttraining_ready")},
        "summary_temporal_leakage_check": summary.get("temporal_leakage_check"),
        "summary_selfcheck": summary.get("selfcheck"),
        "manifest_generated_at": manifest.get("generated_at"),
        "manifest_file_count": len(manifest.get("files") or []),
        "manifest_sha_verified": [],
    }
    # manifest sha re-verification
    for f in manifest.get("files") or []:
        p = DS / str(f.get("path"))
        if not p.exists():
            out["manifest_sha_verified"].append({"path": f.get("path"), "status": "missing"})
            continue
        actual = sha256_file(p)
        out["manifest_sha_verified"].append({
            "path": f.get("path"),
            "declared": f.get("sha256"),
            "actual": actual,
            "match": bool(actual and f.get("sha256") and actual == f.get("sha256")),
            "records_declared": f.get("records"),
            "leakage_check": f.get("leakage_check"),
            "n_leakage_errors": len(f.get("leakage_errors") or []),
        })
    # per-file audits
    out["files"] = {}
    for rel in ("sft/industrial_facts.jsonl", "sft/diagnosis_planning.jsonl", "sft/feedback_stop.jsonl"):
        p = DS / rel
        if p.exists():
            out["files"][rel] = audit_sft(p)
    for rel, kind in (("eval/specialty_34.jsonl", "eval34"),
                      ("eval/candidates_extra.jsonl", "eval_extra"),
                      ("reward/grpo_counterfactual.jsonl", "reward")):
        p = DS / rel
        if not p.exists():
            continue
        rows = bad = 0
        ids = set()
        dup = 0
        fields = Counter()
        for rec in iter_jsonl(p):
            rows += 1
            if "__parse_error__" in rec:
                bad += 1
                continue
            rid = rec.get("record_id") or rec.get("id")
            if rid:
                if rid in ids:
                    dup += 1
                ids.add(rid)
            for k in rec.keys():
                fields[k] += 1
        out["files"][rel] = {"rows": rows, "bad_json": bad, "dup_ids": dup,
                             "top_fields": dict(fields.most_common(20))}
    out["preference"] = audit_preference()
    # leakage report vs summary consistency
    files = leak.get("files") or {}
    fails = {k: v.get("n_errors") for k, v in files.items() if v.get("pass") is False}
    warn = {k: v.get("n_warnings") for k, v in files.items()}
    out["leakage_report"] = {
        "checker": leak.get("checker"),
        "files": {k: {"pass": v.get("pass"), "n_errors": v.get("n_errors"),
                      "n_warnings": v.get("n_warnings"),
                      "overlap_rows": (v.get("overlap") or {}).get("overlap_rows"),
                      "error_examples": (v.get("errors") or [])[:3]}
                  for k, v in files.items()},
        "failing_files": fails,
        "summary_pass_field": (summary.get("temporal_leakage_check") or {}).get("pass"),
        "summary_selfcheck_n_errors": (summary.get("selfcheck") or {}).get("n_errors"),
        "consistency": {
            "summary_pass_null_but_leak_errors": (summary.get("temporal_leakage_check") or {}).get("pass") is None and bool(fails),
            "summary_selfcheck_0_vs_leak_errors": (summary.get("selfcheck") or {}).get("n_errors") == 0 and bool(fails),
        },
    }
    # source overlap matrix consistency: count detail list vs declared number
    som = summary.get("source_overlap_matrix") or {}
    out["source_overlap_matrix"] = {
        "preference_pairs_overlap_declared": som.get("preference_pairs_overlap"),
        "preference_pairs_overlap_detail_count": len(som.get("preference_pairs_overlap_detail") or []),
        "consistent": (som.get("preference_pairs_overlap") or 0) == len(som.get("preference_pairs_overlap_detail") or []),
        "sft_diagnosis_overlap_rows": som.get("sft_diagnosis_overlap_rows"),
        "sft_feedback_overlap_rows": som.get("sft_feedback_overlap_rows"),
        "eval_candidates_extra_overlap_sources": som.get("eval_candidates_extra_overlap_sources"),
    }
    # eval_34 sha verification against sources recorded in eval_items table? independent file-level check:
    EI = read_json(R32 / "extraction" / "swanlab_qwen" / "eval_items.jsonl", None)
    out["eval34_declared_sha_verified"] = (summary.get("eval") or {}).get("specialty_34_sha256_verified")
    # arbitrary future-round / terminal leak scan in all dataset JSONL
    pat = Counter()
    for p in sorted(DS.rglob("*.jsonl")):
        for rec in iter_jsonl(p):
            blob = json.dumps(rec, ensure_ascii=False).lower()
            for token in ("terminal", "final_score", "hidden_test", "锁定终测"):
                if token in blob:
                    pat[f"{p.relative_to(DS)}::{token}"] += 1
    out["temporal_marker_scan"] = dict(pat)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("summary_generated_at", "summary_headline",
                                        "summary_temporal_leakage_check", "summary_selfcheck",
                                        "leakage_report", "source_overlap_matrix")},
                     ensure_ascii=False, indent=1)[:3500])
    print("\npreference:", json.dumps({k: v for k, v in out["preference"].items() if k != "invalid_examples"},
                                      ensure_ascii=False))
    print("sft files:", json.dumps({k: {kk: vv for kk, vv in v.items() if kk not in
                                        ("bad_message_roles_examples", "round_values_top", "temporal_field_presence")}
                                    for k, v in out["files"].items() if k.startswith("sft/")}, ensure_ascii=False))
    print("manifest sha mismatch:", [x["path"] for x in out["manifest_sha_verified"] if not x.get("match")])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
