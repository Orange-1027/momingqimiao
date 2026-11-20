"""Offline dry-run of the two live batch runners (NO gateway call, NO ledger write).

Monkeypatches ``qwen_live.call_live`` / ``build_provider`` / budget counters so the
whole batch pipeline (record shaping, summary, JSON writing) is exercised before
any of the 30 real logical calls is spent.  Dry-run raw files live under
``evidence/calls/batch-dry*`` and are deleted afterwards; the shared ledger is
never touched.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402
import run_budget_matrix  # noqa: E402
import run_evidence_contract  # noqa: E402

LEGAL = {
    "drift_type": "NO_CLEAR_SHIFT", "evidence_ids": ["comparison"], "action": "WAIT",
    "reason": "公开证据无明确漂移信号",
    "comparisons": {"WAIT": "保留父检查点等待下一轮",
                    "TRAIN": "暂不续训，避免无证据训练"},
}


class FakeProvider:
    def __init__(self, max_tokens: int = 512, thinking: bool = False) -> None:
        self.max_tokens = max_tokens
        self.thinking = thinking

    def readiness(self):
        return {"ready": True, "live_enabled": True, "interpreter_present": True,
                "model_id": "offline-dry", "backend": "offline"}

    def sample(self, messages, overrides=None):
        limit = int((overrides or {}).get("max_tokens") or self.max_tokens)
        if limit >= 4096:
            text = '{"drift_type": "NO_CLEAR'
            finish = "length"
            output = limit
        else:
            text = json.dumps(LEGAL, ensure_ascii=False)
            finish = "stop"
            output = 42
        return {
            "ok": True, "status": "SAMPLED", "http_attempts": 0,
            "model_id": "offline-dry", "text": text, "finish_reason": finish,
            "usage": {"input_tokens": 1200, "output_tokens": output,
                      "total_tokens": 1200 + output},
            "latency_ms": 123.4,
            "sampling_diagnostics": {"stage": "parse_sampling_response"},
        }


def fake_build_provider(model_id, *, max_tokens, thinking, **kwargs):
    return FakeProvider(max_tokens, thinking)


def fake_call_live(provider, messages, *, model_id, max_tokens, thinking,
                   label, batch, payload_id=None, prompt_version=None,
                   evidence_class="REAL_GATEWAY", extra=None):
    assert live.assert_dryrun_accounting(batch), "dry-run must not touch the ledger"
    live._DRYRUN_USED += 1
    seq = live._DRYRUN_USED
    result = provider.sample(messages, overrides={"max_tokens": max_tokens,
                                                  "enable_thinking": thinking})
    record = {
        "call_seq": seq, "at": live.utc_now(), "batch": batch, "label": label,
        "model_id": model_id, "max_tokens": int(max_tokens),
        "enable_thinking": bool(thinking),
        "messages_sha256": live.sha256_text(live.canonical_json(messages)),
        "messages_chars": len(live.canonical_json(messages)),
        "usage": result["usage"], "finish_reason": result["finish_reason"],
        "latency_ms": result["latency_ms"], "text_sha256": live.sha256_text(result["text"]),
        "text_chars": len(result["text"]), "ok": True, "status": "SAMPLED",
        "http_attempts": 0, "error_code": None, "error_stage": None,
        "evidence_class": evidence_class,
    }
    if payload_id:
        record["payload_id"] = payload_id
    if prompt_version:
        record["prompt_version"] = prompt_version
    live.save_raw_call(record, result, messages, extra)
    return {"record": record, "result": result}


def main() -> int:
    live.ensure_dirs()
    live.assert_live_enabled = lambda: None
    live.build_provider = fake_build_provider
    live.call_live = fake_call_live
    live.used_calls = lambda: live.dryrun_seq()
    live.remaining_calls = lambda: live.MAX_LOGICAL_CALLS - live.dryrun_seq()
    live._DRYRUN_USED = 0
    live.dryrun_seq = lambda: live._DRYRUN_USED
    live.assert_dryrun_accounting = lambda batch: str(batch).startswith("dry")
    checks = []
    try:
        rc = run_budget_matrix.main(["--batch", "drybm", "--plan", "4b"])
        if rc != 0:
            raise SystemExit("budget matrix dry-run failed")
        checks.append("run_budget_matrix main() ok")

        rc = run_evidence_contract.main(["--batch", "dryec", "--plan", "b1"])
        if rc != 0:
            raise SystemExit("evidence contract dry-run failed")
        checks.append("run_evidence_contract main() ok")

        rc = run_evidence_contract.main(["--batch", "dryec2", "--plan", "b2"])
        if rc != 0:
            raise SystemExit("evidence contract frozen dry-run failed")
        checks.append("run_evidence_contract frozen plan ok")

        bm = live.read_json(live.QROOT / "runs" / "budget-matrix-drybm.json")
        ec = live.read_json(live.QROOT / "runs" / "evidence-contract-dryec.json")
        if bm["summary"]["4b|4096|thinking_off"]["truncated"] != 1:
            raise SystemExit("truncation bucket not detected in dry-run")
        keys = set(ec["entries"][0])
        for required in ("call_seq", "failure_class", "receipt", "evidence_matches_payload"):
            if required not in keys:
                raise SystemExit("evidence-contract entry missing " + required)
        if ec["entries"][0]["evidence_matches_payload"] is not True:
            raise SystemExit("production-path evidence did not match the saved payload")
        checks.append("truncation bucket + production-path evidence equality verified")
    finally:
        for batch in ("drybm", "dryec", "dryec2"):
            shutil.rmtree(live.RAW_CALLS / ("batch-" + batch), ignore_errors=True)
        for name in ("budget-matrix-drybm.json", "evidence-contract-dryec.json",
                     "evidence-contract-dryec2.json"):
            path = live.QROOT / "runs" / name
            if path.is_file():
                path.unlink()
    result = {"schema": "zhixun.r17.qwen.runner-dryrun/1", "at": live.utc_now(),
              "checks": checks, "status": "PASS", "live_calls_used": 0}
    live.write_json(live.QROOT / "runs" / "runner-dryrun.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
