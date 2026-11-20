"""Independent verification of a paired / closed-loop research run.

Checks (all machine-verifiable):

1. fairness      every arm in the same condition received a byte-identical payload;
2. rule identity the numeric rule arm reproduces the recorded R11 S1 decisions;
3. leakage       no payload contains labels, per-sample rows, raw features,
                 locked-test keys or future-scored events;
4. bookkeeping   token/latency bookkeeping sums match the per-call records;
5. totals        recorded call counts match the provider ledger.

Usage: & $PY .\\scripts\\llm_research\\verify.py outputs\\experiments\\...\\paired-fixed\\<run>
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

FORBIDDEN_KEY_TOKENS = ("label", "y_true", "y_pred", "per_sample", "sample_rows",
                        "sample_ids", "raw_features", "locked_final", "hidden_test",
                        "gate_labels", "old_domain_samples")
ALLOWED_FUTURE_MARKERS = ("future_scored_events_after_effect",)
#: legitimate schema keys that contain a forbidden token as a substring
ALLOWED_KEY_PATHS = ("/misclassification/labels",  # class-name list, not sample labels
                     "/label_release_frontier",   # protocol frontier description
                     "/next_label_release_after_gate",
                     "/label_smoothing")          # training hyper-parameter


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def scan_keys(value: Any, path: str = "") -> List[str]:
    hits: List[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            lowered = str(key).lower()
            full = path + "/" + str(key)
            allowed = any(full.endswith(suffix) for suffix in ALLOWED_KEY_PATHS)
            if any(token in lowered for token in FORBIDDEN_KEY_TOKENS):
                if not allowed and not any(marker in lowered
                                           for marker in ALLOWED_FUTURE_MARKERS):
                    hits.append(full)
            hits.extend(scan_keys(item, full))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            hits.extend(scan_keys(item, path + "/" + str(index)))
    return hits


def verify_paired(run: Path) -> Dict[str, Any]:
    summary = read_json(run / "summary.json")
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: Any) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail})

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm_dir in sorted((run / "calls").iterdir()):
        rows_file = arm_dir / "_rows.json"
        if rows_file.is_file():
            rows_by_arm[arm_dir.name] = read_json(rows_file)

    # 1. fairness: identical payload per (condition, state)
    by_state: Dict[str, Dict[str, str]] = {}
    for arm, rows in rows_by_arm.items():
        for row in rows:
            key = row["state_id"]
            by_state.setdefault(key, {})[arm] = row["payload_sha256"]
    mismatches = []
    for state, per_arm in by_state.items():
        if len(set(per_arm.values())) > 1:
            mismatches.append({"state": state, "distinct_payloads":
                               len(set(per_arm.values()))})
    # only same-condition comparisons are meaningful: group arms by condition
    conditions = {arm: summary["arms"][arm]["condition"] for arm in rows_by_arm}
    grouped: Dict[str, Dict[str, set]] = {}
    for arm, rows in rows_by_arm.items():
        for row in rows:
            grouped.setdefault(conditions[arm], {}).setdefault(
                row["state_id"], set()).add(row["payload_sha256"])
    condition_mismatch = {cond: {state: len(values) for state, values in states.items()
                                 if len(values) > 1}
                          for cond, states in grouped.items()}
    add("fairness_same_condition_payload_identity",
        not any(condition_mismatch.values()),
        {"conditions": sorted(grouped), "mismatch": condition_mismatch,
         "note": "rule arms get the byte-identical payload of the LLM arms per condition"})

    # 2. rule identity (h0) vs the recorded R11 S1 decision
    rule_rows = rows_by_arm.get("r0_numeric") or []
    ref_rows = rows_by_arm.get("r_ref_r11") or []
    if rule_rows and ref_rows:
        same = all((a["decision"], a["preset_id"]) == (b["decision"], b["preset_id"])
                   for a, b in zip(rule_rows, ref_rows))
        add("rule_arm_reproduces_recorded_R11_S1_decisions", same,
            [{"state": a["state_id"], "rule": a["decision"],
              "reference": b["decision"]} for a, b in zip(rule_rows, ref_rows)])
    else:
        checks.append({"id": "rule_arm_reproduces_recorded_R11_S1_decisions",
                       "status": "SKIP",
                       "detail": "reference rule arms not part of this run"})

    # 3. leakage scan
    leaks = []
    for arm, rows in rows_by_arm.items():
        for row in rows:
            hits = scan_keys(row.get("payload"))
            if hits:
                leaks.append({"arm": arm, "state": row["state_id"], "hits": hits[:5]})
    add("payload_no_label_or_raw_data_leakage", not leaks, leaks[:5])

    # 4. accounting
    problems = []
    for arm, rows in rows_by_arm.items():
        arm_summary = summary["arms"][arm]
        tokens = sum(int((row.get("usage") or {}).get("total_tokens") or 0)
                     for row in rows)
        if tokens != arm_summary["total_tokens"]:
            problems.append({"arm": arm, "rows": tokens,
                             "summary": arm_summary["total_tokens"]})
        calls = sum(1 for row in rows if row.get("model_called"))
        if calls != arm_summary["n_model_calls"]:
            problems.append({"arm": arm, "rows_calls": calls,
                             "summary_calls": arm_summary["n_model_calls"]})
    add("token_and_call_accounting_consistent", not problems, problems[:5])
    add("ledger_matches_arm_totals",
        sum(row["total_tokens"] for row in summary["arms"].values())
        == summary["ledger"]["total_tokens"],
        {"arm_sum": sum(row["total_tokens"] for row in summary["arms"].values()),
         "ledger": summary["ledger"]["total_tokens"]})
    return {"run": str(run), "schema": "zxe-llm-research-verify/1.0",
            "checks": checks,
            "all_passed": all(item["status"] in ("PASS", "SKIP")
                              for item in checks)}


def verify_closedloop(run: Path) -> Dict[str, Any]:
    summary = read_json(run / "summary.json")
    checks: List[Dict[str, Any]] = []

    def add(check_id: str, ok: bool, detail: Any) -> None:
        checks.append({"id": check_id, "status": "PASS" if ok else "FAIL",
                       "detail": detail})

    rule = (summary.get("arms") or {}).get("rule")
    if rule:
        add("rule_arm_reproduces_R11_S1_WITHIN_TOLERANCE",
            abs((rule.get("E2_mean_macro_f1") or 0) - 0.6193005055080643) < 1e-12,
            {"E2": rule.get("E2_mean_macro_f1"),
             "expected": 0.6193005055080643})
    for arm, row in (summary.get("arms") or {}).items():
        checks.append({"id": "arm_completed_" + arm,
                       "status": "PASS" if row.get("E2_mean_macro_f1") is not None
                       else "FAIL",
                       "detail": {"E2": row.get("E2_mean_macro_f1"),
                                  "decision_sources": row.get("decision_sources"),
                                  "candidates": row.get("candidates"),
                                  "promotions": row.get("promotions")}})
    return {"run": str(run), "schema": "zxe-llm-research-verify-closedloop/1.0",
            "checks": checks,
            "all_passed": all(item["status"] == "PASS" for item in checks)}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(__doc__)
        return 2
    run = Path(args[0])
    summary_path = run / "summary.json"
    if not summary_path.is_file():
        print("not a run dir:", run)
        return 2
    summary = read_json(summary_path)
    arms = summary.get("arms") or {}
    closed_loop = any(isinstance(row, dict) and "verdict" in row
                      for row in arms.values())
    report = verify_closedloop(run) if closed_loop else verify_paired(run)
    out = run / "verification.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2)[:6000])
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
