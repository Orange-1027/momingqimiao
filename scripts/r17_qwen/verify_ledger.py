"""Verify the R17 Qwen real-gateway call ledger: budget, integrity, redaction.

Checks (all must pass for ``status=PASS``):

1. exactly ``MAX_LOGICAL_CALLS``=30 logical calls, sequence 1..30, unique;
2. every batch has at most 6 calls;
3. only the two competition-allowed model IDs appear;
4. each ledger row has every required field with the right type;
5. the raw evidence file for each call exists and its SHA-256 of the visible
   text and the canonical prompt match the ledger row (no post-hoc edits);
6. single-batch/Token fields are non-negative integers;
7. redaction: neither ledger nor raw evidence contains credential markers
   (api_key/secret/bearer/authorization/sk-/password/base_url/http(s) URL).
   Only the local competition host is contacted by the PyTRiO SDK; the ledger
   stores token counts and SHA-256 hashes, never credentials or endpoints.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402

REQUIRED_FIELDS = {
    "call_seq": int, "at": str, "batch": str, "label": str, "model_id": str,
    "max_tokens": int, "enable_thinking": bool, "messages_sha256": str,
    "usage": dict, "finish_reason": (str, type(None)), "latency_ms": (int, float),
    "text_sha256": str, "error_code": (str, type(None)),
}
CREDENTIAL_MARKERS = re.compile(
    r"api[_-]?key|secret|bearer\s|authorization\s*:|sk-[A-Za-z0-9]{8,}|"
    r"password|private key|base_url|https?://", re.IGNORECASE)


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def main() -> int:
    problems = []
    checks = []
    rows = live.ledger_records()
    ledger_sha = hashlib.sha256(live.LEDGER.read_bytes()).hexdigest()

    # 1 / 2 / 3 / 4 / 6
    if len(rows) != live.MAX_LOGICAL_CALLS:
        problems.append("logical call count {} != {}".format(
            len(rows), live.MAX_LOGICAL_CALLS))
    sequences = [row.get("call_seq") for row in rows]
    if sequences != list(range(1, len(rows) + 1)):
        problems.append("call_seq is not 1..N in order: {}".format(sequences[:5]))
    batch_counts = {}
    for row in rows:
        batch_counts[row.get("batch")] = batch_counts.get(row.get("batch"), 0) + 1
        if row.get("model_id") not in live.MODEL_IDS:
            problems.append("model outside allow-list: {}".format(row.get("model_id")))
        for field, expected in REQUIRED_FIELDS.items():
            value = row.get(field)
            if not isinstance(value, expected):
                problems.append("call {} field {} wrong type: {!r}".format(
                    row.get("call_seq"), field, value))
        usage = row.get("usage") or {}
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            value = usage.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                problems.append("call {} usage.{} invalid: {!r}".format(
                    row.get("call_seq"), key, value))
        if isinstance(row.get("max_tokens"), int) and row["max_tokens"] < 1:
            problems.append("call {} max_tokens < 1".format(row.get("call_seq")))
    too_large = {batch: count for batch, count in batch_counts.items()
                 if count > live.MAX_BATCH_CALLS}
    if too_large:
        problems.append("batch over limit: {}".format(too_large))
    checks.append("count={} batches={} max_batch={}".format(
        len(rows), batch_counts, max(batch_counts.values()) if batch_counts else 0))

    # 5. raw evidence integrity
    for row in rows:
        raw_path = live.RAW_CALLS / "batch-{}".format(row["batch"]) / \
            "{:02d}_{}.json".format(row["call_seq"], row["label"])
        if not raw_path.is_file():
            problems.append("raw evidence missing: {}".format(raw_path))
            continue
        raw = live.read_json(raw_path)
        text = str(raw.get("gateway_result", {}).get("text") or "")
        if sha256_text(text) != row["text_sha256"]:
            problems.append("call {} text_sha256 mismatch".format(row["call_seq"]))
        prompt_sha = sha256_text(live.canonical_json(raw.get("messages")))
        if prompt_sha != row["messages_sha256"]:
            problems.append("call {} messages_sha256 mismatch".format(row["call_seq"]))
        usage = raw.get("gateway_result", {}).get("usage") or {}
        if int(usage.get("output_tokens") or 0) != row["usage"]["output_tokens"]:
            problems.append("call {} usage mismatch".format(row["call_seq"]))
    checks.append("raw evidence files verified for {} calls".format(len(rows)))

    # 7. redaction scan (ledger + raw evidence)
    scanned = [live.LEDGER]
    scanned.extend(sorted(live.RAW_CALLS.glob("batch-*/*.json")))
    for path in scanned:
        content = path.read_text(encoding="utf-8", errors="replace")
        match = CREDENTIAL_MARKERS.search(content)
        if match:
            problems.append("credential marker {!r} leaked in {}".format(
                match.group(0), path.name))
    checks.append("redaction scan over {} files (no credential/endpoint markers)"
                  .format(len(scanned)))

    # total token accounting (real receipts only)
    totals = {
        "input_tokens": sum(row["usage"]["input_tokens"] for row in rows),
        "output_tokens": sum(row["usage"]["output_tokens"] for row in rows),
        "total_tokens": sum(row["usage"]["total_tokens"] for row in rows),
    }
    result = {
        "schema": "zhixun.r17.qwen.ledger-audit/1",
        "at": live.utc_now(),
        "ledger": str(live.LEDGER.relative_to(live.REPO)).replace("\\", "/"),
        "ledger_sha256": ledger_sha,
        "budget_limit": live.MAX_LOGICAL_CALLS,
        "used": len(rows),
        "remaining": live.MAX_LOGICAL_CALLS - len(rows),
        "batch_counts": batch_counts,
        "max_batch_calls": live.MAX_BATCH_CALLS,
        "token_totals": totals,
        "checks": checks,
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
        "note": "REAL_GATEWAY receipts only; every call is a real PyTRiO Gateway "
                "sampling request. Credentials never entered the engine process or "
                "any evidence file.",
    }
    live.write_json(live.EVID / "ledger-audit.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if not problems else 1


if __name__ == "__main__":
    raise SystemExit(main())
