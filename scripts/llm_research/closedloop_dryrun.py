"""Engineering dry run for the Harness 2.0 closed loop (no LLM gateway call).

Verifies that the enriched evidence pack is constructible, passes the *real*
guard chain (no EVIDENCE_PACK_OVERSIZE / no evidence-id subset violation) and
that the decision is executed through the unmodified harness (training permit ->
candidate -> next-event gate).  The provider is replaced by a deterministic stub,
so this script costs zero model tokens.

Usage:
  $env:ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED = "1"
  & $PY .\\scripts\\llm_research\\closedloop_dryrun.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from closedloop import OUT_ROOT_DEFAULT, build_config, make_engine, utc  # noqa: E402
from research_core import Corpus, write_json  # noqa: E402


class StubProvider:
    """Deterministic provider: TRAIN the first registered preset every event."""

    def __init__(self) -> None:
        self.calls = []
        self.usage = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0,
                      "total_tokens": 0}

    def readiness(self, *, live_enabled: bool = True):
        return {"ready": True, "live_enabled": True, "stub": True,
                "budget": {"max_calls": 16, "max_total_tokens": 0}}

    def propose(self, *, evidence_pack, menu, system_prompt=None):
        presets = [str(item) for item in menu.get("menu_presets") or []]
        evidence = [str(item) for item in evidence_pack.get("evidence_ids") or []]
        self.calls.append({"event_evidence": evidence[:2],
                           "pack_token_estimate": evidence_pack.get("_token_estimate"),
                           "n_presets": len(presets)})
        return {"status": "PROPOSED", "reason_code": "OK",
                "usage": {"input_tokens": 0, "output_tokens": 0,
                          "total_tokens": 0},
                "finish_reason": "stop", "text_sha256": "stub",
                "text_length": 0, "model_id": "STUB",
                "proposal": {"decision": "TRAIN",
                             "preset_id": presets[0] if presets else None,
                             "evidence_ids": evidence[:1],
                             "reason": "dry-run stub proposal",
                             "expected_gain": 0.0, "risk": "low"}}


def main(argv=None) -> int:
    if os.environ.get("ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED") != "1":
        print("set ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED=1 (A_SIMULATED aggregate "
              "evidence authorization required by the real guard chain)",
              file=sys.stderr)
        return 3
    from zhixun_engine.harness.live_runner import run_live_stream

    out_root = OUT_ROOT_DEFAULT / ("dryrun-" + utc().replace(":", "").replace("-", ""))
    arm = "qwen_h1"
    arm_dir = out_root / arm
    arm_dir.mkdir(parents=True, exist_ok=False)
    config = build_config(arm)
    config_path = arm_dir / "config.json"
    write_json(config_path, config)
    corpus = Corpus()
    engine = make_engine(arm, config, arm_dir, corpus)
    stub = StubProvider()
    engine.provider = stub
    result = run_live_stream(
        config_path=config_path, config=config,
        data_root=Path(os.environ["ZHIXUN_DATA_ROOT"])
        if os.environ.get("ZHIXUN_DATA_ROOT") else None,
        baseline_root=Path(os.environ["BASELINE_ROOT"])
        if os.environ.get("BASELINE_ROOT") else None,
        out_root=arm_dir, experiment_id="run", operator="dryrun",
        decision_engine=engine)
    verdict = (result.get("verdict") or {}).get("detail") or {}
    per_event = result.get("per_event") or []
    decisions = [{"event_id": row.get("event_id"),
                  "decision": row.get("decision"),
                  "source": row.get("decision_source"),
                  "reason": row.get("reason_code")} for row in per_event]
    payload = {
        "schema": "zxe-harness2-closedloop-dryrun/1.0",
        "at": utc(),
        "arm": arm,
        "network_used": False,
        "stub_calls": stub.calls,
        "E2_mean_macro_f1": verdict.get("E2_mean_macro_f1"),
        "E0_mean_macro_f1": verdict.get("E0_mean_macro_f1"),
        "decisions": decisions,
        "candidates": len(result.get("candidates") or []),
        "promotions": len(result.get("promotions") or []),
        "checks_summary": result.get("checks_summary"),
        "pack_oversize_blocks": [
            item for item in engine.guard_blocks
            if str(item.get("reason_code")) == "EVIDENCE_PACK_OVERSIZE"],
        "guard_block_codes": sorted({str(item.get("reason_code"))
                                     for item in engine.guard_blocks}),
        "result": str(arm_dir / "run" / "result.json"),
    }
    write_json(out_root / "dryrun_summary.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2)[:4000])
    ok = (payload["pack_oversize_blocks"] == []
          and len(stub.calls) == 6
          and payload["E2_mean_macro_f1"] is not None)
    print("\nDRYRUN_OK" if ok else "\nDRYRUN_FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
