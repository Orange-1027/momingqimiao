"""Offline self-test for the R17 Qwen harness (NO live gateway call).

Verifies before any budget is spent:
* the payloads are deterministic production outputs and recompute byte-identically
  through ``recommend_training``'s evidence path;
* ``RoundShim`` reproduces the SDK 1.0.4 ``rnd.model`` contract (MAX_TOKENS_INVALID,
  MODEL_OPTION_UNSUPPORTED) so a production run cannot silently over-ask;
* the fixed / frozen prompts and the reply classifier behave as designed;
* the ledger is untouched (budget still full).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402
from build_payloads import reconstruct_allowed  # noqa: E402

PAYLOADS = live.PAYLOAD_DIR


class FakeProvider:
    """Offline stub with the NativePyTrioProvider.sample() return shape."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = []

    def sample(self, messages, overrides=None):
        self.calls.append({"messages": [dict(m) for m in messages],
                           "overrides": dict(overrides or {})})
        return {
            "ok": True, "status": "SAMPLED", "http_attempts": 0,
            "model_id": "offline-stub", "text": self.text,
            "finish_reason": "stop",
            "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
            "latency_ms": 1.0,
        }


def answer_for(allowed):
    drift = allowed[-1]
    required = {"INSUFFICIENT_EVIDENCE": ["support"], "NO_CLEAR_SHIFT": ["comparison"],
                "FEATURE_SHIFT": ["features"], "LABEL_SHIFT": ["labels"],
                "MIXED_SHIFT": ["features", "labels"],
                "PERFORMANCE_DROP": ["performance"]}[drift]
    return json.dumps({
        "drift_type": drift, "evidence_ids": required, "action": "WAIT",
        "reason": "离线自检回执",
        "comparisons": {"WAIT": "保留父产物", "TRAIN": "暂不训练"},
    }, ensure_ascii=False)


def main() -> int:
    ensure = []
    live.ensure_dirs()
    fixed = live.load_fixed_strategy()
    frozen = live.load_frozen_strategy()
    before_calls = live.used_calls()

    # ---- 1. payload determinism through the production recommendation path ----
    record = live.read_json(PAYLOADS / "computed-A-r02.json")
    previous = record["previous_snapshot"]
    parent_path = live.REPO / record["parent_path"]
    validation_path = live.REPO / record["validation_path"]
    provider = FakeProvider(answer_for(record["allowed_drift_types"]))
    rnd = live.RoundShim(
        dataset_key="A", round_index=record["round"],
        model_name=live.MODELS["27b"], max_output_tokens=512,
        validation_path=validation_path,
        checkpoint_sha256=record["checkpoint_sha256"],
        provider=provider, model_id=live.MODELS["27b"], live=False)
    decision, snapshot, seed = fixed.recommend_training(
        rnd, parent_path, previous, record["learning_rate"])
    if decision["evidence"] != record["evidence"]:
        raise SystemExit("payload determinism broke: live path evidence != saved payload")
    if decision.get("origin") != "model":
        raise SystemExit("self-test fallback unexpectedly: " + str(decision["receipt"]))
    if decision["action"] != "WAIT":
        raise SystemExit("self-test decision mismatch")
    ensure.append("public_evidence/recommend_training reproduce computed-A-r02 exactly")
    ensure.append("rnd.model request options = {}".format(rnd.calls))

    # ---- 2. SDK contract enforcement ----
    for bad, code in ((({"max_tokens": 513}), "MAX_TOKENS_INVALID"),
                      (({"reasoning_effort": "high"}), "MODEL_OPTION_UNSUPPORTED")):
        try:
            rnd.model([{"role": "user", "content": "x"}], **bad)
        except live.ShimError as error:
            if error.code != code:
                raise SystemExit("expected {} got {}".format(code, error.code))
        else:
            raise SystemExit("shim failed to enforce " + code)
    ensure.append("rnd.model enforces MAX_TOKENS_INVALID and MODEL_OPTION_UNSUPPORTED")

    # ---- 3. prompt variants + reply classifier ----
    legal = answer_for(record["allowed_drift_types"])
    good = live.classify_reply(legal, "stop", record["evidence"],
                               record["allowed_drift_types"], fixed)
    if good["failure_class"] != "OK":
        raise SystemExit("legal reply misclassified: " + json.dumps(good, ensure_ascii=False))
    bad_ids = json.dumps({"drift_type": "NO_CLEAR_SHIFT",
                          "evidence_ids": ["support", "features", "labels", "performance"],
                          "action": "TRAIN", "reason": "x",
                          "comparisons": {"WAIT": "a", "TRAIN": "b"}}, ensure_ascii=False)
    refs = live.classify_reply(bad_ids, "stop", record["evidence"],
                               record["allowed_drift_types"], fixed)
    if refs["failure_class"] != "INVALID_EVIDENCE_REFERENCES":
        raise SystemExit("invalid-evidence reply misclassified: " + json.dumps(refs, ensure_ascii=False))
    truncated = live.classify_reply(legal[:10], "length", record["evidence"],
                                    record["allowed_drift_types"], fixed)
    if truncated["failure_class"] != "OUTPUT_TRUNCATED":
        raise SystemExit("truncated reply misclassified")
    empty = live.classify_reply("", "stop", record["evidence"],
                                record["allowed_drift_types"], fixed)
    if empty["failure_class"] != "INVALID_JSON":
        raise SystemExit("empty reply misclassified")
    ensure.append("classifier separates OK/INVALID_EVIDENCE_REFERENCES/OUTPUT_TRUNCATED/INVALID_JSON")

    # ---- 4. frozen-prompt comparison is a real prompt difference ----
    for payload_id in ("computed-A-r02", "computed-B-r02", "computed-C-r02"):
        item = live.read_json(PAYLOADS / (payload_id + ".json"))
        if item["prompts"]["fixed"] == item["prompts"]["frozen"]:
            raise SystemExit("fixed and frozen prompts are identical for " + payload_id)
        if "evidence_catalog" not in item["prompts"]["fixed"]:
            raise SystemExit("fixed prompt lacks the evidence catalogue: " + payload_id)
        if "evidence_catalog" in item["prompts"]["frozen"]:
            raise SystemExit("frozen prompt wrongly contains the catalogue: " + payload_id)
        allowed = reconstruct_allowed(item["evidence"])
        if allowed != item["allowed_drift_types"]:
            raise SystemExit("reconstructed allowed types differ for " + payload_id)
    ensure.append("fixed/frozen prompts differ exactly by the evidence catalogue")

    # ---- 5. budget untouched ----
    if live.used_calls() != before_calls:
        raise SystemExit("self-test consumed live budget")
    ensure.append("ledger unchanged; remaining calls = {}/{}".format(
        live.remaining_calls(), live.MAX_LOGICAL_CALLS))

    # ---- 6. shared adaptive budget integration in training_strategy ----
    import r17_budget

    for model_name, cap, expected in (
            ("Qwen/Qwen3.8-27B", 65536, 4096), ("Qwen/Qwen3.5-4B", 65536, 2048),
            ("Qwen/Qwen3.8-27B", 512, 512), ("", 512, 512)):
        budget = r17_budget.analysis_limit(
            SimpleNamespace(max_output_tokens=cap), model_name=model_name)
        if budget["requested"] != expected:
            raise SystemExit("budget integration mismatch: {} {} -> {}".format(
                model_name, cap, budget["requested"]))
    raised = r17_budget.analysis_limit(
        SimpleNamespace(max_output_tokens=65536), model_name="Qwen/Qwen3.8-27B",
        previous=[{"requested": 1024, "output_tokens": 1024, "finish_reason": "length"}])
    if raised["requested"] != 8192:
        raise SystemExit("adaptive raise not applied: " + str(raised))
    rnd_budget = live.RoundShim(
        dataset_key="A", round_index=record["round"],
        model_name=live.MODELS["27b"], max_output_tokens=512,
        validation_path=validation_path,
        checkpoint_sha256=record["checkpoint_sha256"],
        provider=FakeProvider(answer_for(record["allowed_drift_types"])),
        model_id=live.MODELS["27b"], live=False)
    decision_budget, _, _ = fixed.recommend_training(
        rnd_budget, parent_path, previous, record["learning_rate"])
    if decision_budget["token_budget"]["requested"] != 512:
        raise SystemExit("recommend_training did not use r17_budget: "
                         + json.dumps(decision_budget["token_budget"], ensure_ascii=False))
    if rnd_budget.calls != [{"max_tokens": 512, "temperature": 0,
                             "enable_thinking": False}]:
        raise SystemExit("recommend_training request options changed: "
                         + str(rnd_budget.calls))
    ensure.append("recommend_training uses r17_budget.analysis_limit and keeps "
                  "the request options stable")

    result = {
        "schema": "zhixun.r17.qwen.selftest/1",
        "at": live.utc_now(),
        "live_calls_used": live.used_calls(),
        "remaining_calls": live.remaining_calls(),
        "checks": ensure,
        "status": "PASS",
    }
    live.write_json(live.QROOT / "runs" / "offline-selftest.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
