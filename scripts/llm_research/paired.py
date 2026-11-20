"""Phase B/C paired multi-model decision experiment (real model outputs).

Runs every arm against the **same six frozen real gas decision states** with the
**same serialised payload**, validates the output with the same five-level
validator, attaches the **actually observed** one-step industrial outcome, and
writes an auditable ledger.

Usage (from D:\\zhixun-engine):

  . .\\scripts\\round13_env.ps1
  $env:ZHIXUN_LLM_ENABLE_LIVE = "1"
  $env:ZHIXUN_PYTRIO_PYTHON  = "C:\\Users\\17138\\AppData\\Local\\Python\\bin\\python.exe"
  & $PY .\\scripts\\llm_research\\paired.py --run-id phase-bc-001 --arms q27_h0 q4_h0

  # payload-only preflight, no network:
  & $PY .\\scripts\\llm_research\\paired.py --run-id preflight --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from zhixun_engine.adapters.llm.live_decision import estimate_tokens

from research_core import (Corpus, EVENTS, OUT_ROOT, RULE_E2_MEAN, aggregate,
                           build_payload, canonical, read_json, score_decision,
                           sha256_text, write_json)
from research_adapters import (DEEPSEEK_KEY_ENV, LORA_ADAPTER_ENV, QWEN_MODELS,
                               DeepSeekAdapter, QwenDecisionAdapter,
                               UnavailableAdapter, UnifiedLedger, rule_numeric,
                               rule_text, resolve_decision)

ARMS: Dict[str, Dict[str, Any]] = {
    # ---- deterministic baselines (no network) ----
    "r_ref_r11": {"kind": "reference", "condition": "h0",
                  "note": "R11 S1 frozen rule decision recorded by R12 (anchor)"},
    "r0_numeric": {"kind": "rule", "condition": "h0", "enhanced": False,
                   "note": "strongest deployable numeric rule, current info"},
    "r4_text": {"kind": "rule_text", "condition": "h0",
                "note": "text-only lexical rule, current info"},
    "r0h1_numeric": {"kind": "rule", "condition": "h1", "enhanced": True,
                     "note": "H6 control: numeric rule with the SAME enhanced info"},
    "r0h2_numeric": {"kind": "rule", "condition": "h2", "enhanced": True,
                     "note": "H6 control: numeric rule with same info + retrieval"},
    "r0h3_numeric": {"kind": "rule", "condition": "h3", "enhanced": True,
                     "note": "H6 control: numeric rule with extended menu"},
    # ---- Qwen 3.8-27B ----
    "q27_h0": {"kind": "qwen", "condition": "h0", "model": QWEN_MODELS[1]},
    "q27_h0_compact": {"kind": "qwen", "condition": "h0_compact",
                       "model": QWEN_MODELS[1],
                       "note": "only viable path under the frozen 900-token cap"},
    "q27_h1": {"kind": "qwen", "condition": "h1", "model": QWEN_MODELS[1]},
    "q27_h2": {"kind": "qwen", "condition": "h2", "model": QWEN_MODELS[1]},
    "q27_h3": {"kind": "qwen", "condition": "h3", "model": QWEN_MODELS[1]},
    "q27sft_h0": {"kind": "qwen_lora", "condition": "h0", "model": QWEN_MODELS[1],
                  "note": "historical 27B SFT-LoRA sampler adapter"},
    # ---- Qwen 3.5-4B ----
    "q4_h0": {"kind": "qwen", "condition": "h0", "model": QWEN_MODELS[0]},
    "q4_h1": {"kind": "qwen", "condition": "h1", "model": QWEN_MODELS[0]},
    "q4_h2": {"kind": "qwen", "condition": "h2", "model": QWEN_MODELS[0]},
    "q4_h3": {"kind": "qwen", "condition": "h3", "model": QWEN_MODELS[0]},
    # ---- offline research controls ----
    "d0_deepseek": {"kind": "deepseek", "condition": "h0",
                    "note": "offline cross-model control; not deployable"},
    "q5b": {"kind": "unavailable", "condition": "h0",
            "note": "Qwen 5B identity not confirmed in the official gateway"},
}

DEFAULT_ORDER = ["r_ref_r11", "r0_numeric", "r4_text",
                 "q27_h0", "q27_h0_compact", "q4_h0",
                 "r0h1_numeric", "q27_h1", "q4_h1",
                 "r0h2_numeric", "q27_h2", "q4_h2",
                 "r0h3_numeric", "q27_h3", "q4_h3",
                 "q27sft_h0", "d0_deepseek", "q5b"]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_adapter(arm: str, spec: Mapping[str, Any]):
    kind = spec["kind"]
    if kind in ("qwen", "qwen_lora"):
        return QwenDecisionAdapter(
            name=arm, model_id=spec["model"],
            adapter_env=(LORA_ADAPTER_ENV if kind == "qwen_lora" else None),
            max_tokens=384)
    if kind == "deepseek":
        return DeepSeekAdapter()
    if kind == "unavailable":
        return UnavailableAdapter(
            name="q5b",
            reason_code="MODEL_IDENTITY_UNCONFIRMED",
            detail=("official gateway supports only Qwen/Qwen3.5-4B and "
                    "Qwen/Qwen3.8-27B; no independent Qwen 5B model id was "
                    "confirmed, so no substitute is used"))
    return None


def run_arm(arm: str, spec: Mapping[str, Any], corpus: Corpus,
            *, dry_run: bool, states=None) -> List[Dict[str, Any]]:
    condition = spec["condition"]
    kind = spec["kind"]
    adapter = make_adapter(arm, spec)
    rows: List[Dict[str, Any]] = []
    selected = corpus.states if not states else [
        state for state in corpus.states if state["event_id"] in states]
    for state in selected:
        built = build_payload(state, corpus, condition)
        payload = built["payload"]
        prompt_sha = sha256_text(canonical(payload))
        row: Dict[str, Any] = {
            "arm": arm, "condition": condition, "kind": kind,
            "state_id": state["event_id"],
            "event_index": state["event_index"],
            "payload_sha256": prompt_sha,
            "payload_token_estimate": estimate_tokens(
                json.dumps(payload, ensure_ascii=False)),
            "payload": payload,
            "rule_action_of_record": state["rule_action"],
            "started_at": utc(),
        }
        if kind == "reference":
            applied = state["rule_action"]
            record = {
                "arm": arm, "kind": kind, "state_id": state["event_id"],
                "called": False, "network_used": False, "status": "REFERENCE",
                "reason_code": applied.get("reason_code"),
                "fallback": False, "decision": applied.get("decision"),
                "preset_id": applied.get("preset_id"), "usage": None,
                "latency_s": None, "validation": {"valid": True},
                "fallback_reason": None, "model_id": "RULE_R11_S1",
            }
            row["call"] = record
        elif kind in ("rule", "rule_text"):
            if kind == "rule":
                applied = rule_numeric(payload, enhanced=bool(spec.get("enhanced")))
            else:
                applied = rule_text(payload)
            record = {
                "arm": arm, "kind": kind, "state_id": state["event_id"],
                "called": False, "network_used": False, "status": "DETERMINISTIC",
                "reason_code": applied.get("reason_code"), "fallback": False,
                "decision": applied.get("decision"),
                "preset_id": applied.get("preset_id"),
                "usage": None, "latency_s": 0.0, "validation": {"valid": True},
                "model_id": None,
            }
            row["call"] = record
        elif dry_run:
            row["call"] = {"arm": arm, "kind": kind, "state_id": state["event_id"],
                           "called": False, "status": "DRY_RUN"}
            row["decision"] = None
        else:
            adapter_result = adapter.decide(payload, state["event_id"])
            record = resolve_decision(
                adapter_result, payload, state=state,
                fallback_rule=("numeric_enhanced" if condition in ("h1", "h2", "h3")
                               else "numeric"))
            row["call"] = record
        decision = row["call"].get("decision")
        preset_id = row["call"].get("preset_id")
        row["decision"] = decision
        row["preset_id"] = preset_id
        row["json_valid"] = bool((row["call"].get("validation") or {}).get("json_valid"))
        row["action_legal"] = bool((row["call"].get("validation") or {}).get("valid"))
        row["fallback"] = bool(row["call"].get("fallback"))
        row["fallback_reason"] = row["call"].get("fallback_reason")
        row["latency_s"] = row["call"].get("latency_s")
        row["usage"] = row["call"].get("usage")
        row["model_called"] = bool(row["call"].get("called"))
        row["provider_attempts"] = row["call"].get("attempts")
        row["reason_code"] = row["call"].get("reason_code")
        row["finish_reason"] = row["call"].get("finish_reason")
        deterministic = kind in ("reference", "rule", "rule_text")
        if dry_run and not deterministic:
            row["score"] = {"no_counterfactual_evidence": True}
        else:
            row["score"] = score_decision(corpus, state, decision, preset_id)
            row.update({
                "E2_mean_macro_f1": row["score"]["E2_mean_macro_f1"],
                "delta_vs_rule": row["score"]["delta_vs_rule"],
                "regret_vs_best": row["score"]["regret_vs_best"],
                "chose_best": row["score"]["chose_best"],
                "undecidable": row["score"]["no_counterfactual_evidence"],
            })
        rows.append(row)
    return rows


def summarise(arm: str, spec: Mapping[str, Any], rows: List[Mapping[str, Any]],
              ledger: UnifiedLedger) -> Dict[str, Any]:
    payload = aggregate(rows)
    payload.update({
        "arm": arm, "condition": spec["condition"], "kind": spec["kind"],
        "note": spec.get("note"),
        "model_id": spec.get("model"),
    })
    per_state = []
    for row in rows:
        score = row.get("score") or {}
        per_state.append({
            "state_id": row["state_id"],
            "decision": row.get("decision"),
            "preset_id": row.get("preset_id"),
            "action_key": score.get("action_key"),
            "E2_mean_macro_f1": score.get("E2_mean_macro_f1"),
            "delta_vs_rule": score.get("delta_vs_rule"),
            "regret_vs_best": score.get("regret_vs_best"),
            "best_action": score.get("best_action"),
            "undecidable": score.get("no_counterfactual_evidence"),
            "fallback": row.get("fallback"),
            "fallback_reason": row.get("fallback_reason"),
            "latency_s": row.get("latency_s"),
            "tokens": (row.get("usage") or {}).get("total_tokens"),
        })
    payload["per_state"] = per_state
    payload["ledger"] = ledger.summary()
    return payload


def markdown(summary: Mapping[str, Any]) -> str:
    lines = ["# Phase B/C paired decision matrix (real outputs)", "",
             "- states: gas A `gas-mlp-dev-01..06` (frozen decision-time packs, R12)",
             "- outcome: actually executed one-step counterfactual (28 arms / 38 trainings)",
             "- rule reference E2 mean = {:.6f}".format(RULE_E2_MEAN), "",
             "| arm | cond | kind | model | json ok | legal | TRAIN | mean Δ vs rule | mean regret | best picks |"
             " tokens | latency s |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in summary["arms"]:
        row = summary["arms"][arm]
        lines.append("| {arm} | {cond} | {kind} | {model} | {json:.2f} | {legal:.2f} | {train} | "
                     "{delta} | {regret} | {best} | {tokens} | {lat} |".format(
                         arm=arm, cond=row["condition"], kind=row["kind"],
                         model=(row.get("model_id") or "-").split("/")[-1],
                         json=row["json_valid_rate"] or 0.0,
                         legal=row["action_legal_rate"] or 0.0,
                         train=row["n_train"],
                         delta=(row["mean_delta_vs_rule"] if row["mean_delta_vs_rule"]
                                is not None else "-"),
                         regret=(row["mean_regret_vs_best"]
                                 if row["mean_regret_vs_best"] is not None else "-"),
                         best=row["n_best_choice"],
                         tokens=row["total_tokens"], lat=row["mean_latency_s"]))
    lines.append("")
    lines.append("## per-state decisions")
    for arm in summary["arms"]:
        row = summary["arms"][arm]
        cells = ", ".join("{}:{}".format(
            item["state_id"].split("-")[-1],
            (str(item["decision"]) if item["decision"] else "-")
            + (":" + str(item["preset_id"]).split("-")[0]
               if item["decision"] == "TRAIN" else ""))
            for item in row["per_state"])
        lines.append("- **{}**: {}".format(arm, cells))
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--states", nargs="*", default=None,
                        help="optional state filter (full event ids)")
    parser.add_argument("--out-root", type=Path, default=OUT_ROOT / "paired-fixed")
    args = parser.parse_args(argv)

    arms = args.arms or DEFAULT_ORDER
    unknown = [arm for arm in arms if arm not in ARMS]
    if unknown:
        print("unknown arms: {}".format(unknown), file=sys.stderr)
        return 2
    corpus = Corpus()
    run_dir = args.out_root / args.run_id
    if run_dir.exists() and not args.dry_run:
        print("run dir exists: {}".format(run_dir), file=sys.stderr)
        return 2
    run_dir.mkdir(parents=True, exist_ok=True)

    protocol = {
        "run_id": args.run_id, "schema": "zxe-llm-research-paired/1.0",
        "started_at": utc(), "dry_run": bool(args.dry_run),
        "code_sha256": {name: sha256_text(
            (Path(__file__).parent / name).read_text(encoding="utf-8"))
            for name in ("research_core.py", "research_adapters.py", "paired.py")},
        "states": [{"event_id": state["event_id"],
                    "event_index": state["event_index"],
                    "rule_action": state["rule_action"],
                    "pack_token_estimate": state["pack_token_estimate"],
                    "compact_token_estimate": state["compact_token_estimate"],
                    "pack_sha256": state["pack_sha256"]} for state in corpus.states],
        "arms": {arm: ARMS[arm] for arm in arms},
        "evidence_class": "A_SIMULATED / DEV_REPLAY (frozen decision states) + SYNTHETIC_ONLY (nothing leaves the host except aggregate evidence for PyTRiO)",
        "lora_adapter_env_set": bool(os.environ.get(LORA_ADAPTER_ENV)),
        "deepseek_key_present": bool(os.environ.get(DEEPSEEK_KEY_ENV)),
        "live_enabled": os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") == "1",
        "interpreter": os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python",
    }
    write_json(run_dir / "protocol.json", protocol)

    ledger = UnifiedLedger()
    summary: Dict[str, Any] = {"run_id": args.run_id, "generated_at": utc(),
                               "dry_run": bool(args.dry_run), "arms": {}}
    results: Dict[str, List[Dict[str, Any]]] = {}

    def work(arm: str):
        rows = run_arm(arm, ARMS[arm], corpus, dry_run=args.dry_run,
                       states=args.states)
        return arm, rows

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for arm, rows in pool.map(work, arms):
            results[arm] = rows
            for row in rows:
                ledger.add(row["call"])
            # persist each call immediately
            for row in rows:
                write_json(run_dir / "calls" / arm / (row["state_id"] + ".json"), row)
            write_json(run_dir / "calls" / arm / "_rows.json", rows)
            print("arm done: {}".format(arm), flush=True)
    summary["wall_seconds"] = round(time.perf_counter() - started, 3)
    for arm in arms:
        summary["arms"][arm] = summarise(arm, ARMS[arm], results[arm], ledger)
    summary["ledger"] = ledger.summary()
    summary["method_notes"] = [
        "all arms receive the identical payload dict (same evidence, menu, ids)",
        "validation mirrors the real five-level chain; invalid output falls back to the numeric rule",
        "one-step outcomes are observed counterfactuals executed in R12, never fabricated",
        "new H3 recipes have no counterfactual: their rows are marked undecidable",
        "DeebSeek/Qwen5B blocks are deterministic, no silent substitution",
    ]
    write_json(run_dir / "summary.json", summary)
    (run_dir / "summary.md").write_text(markdown(summary), encoding="utf-8")
    print(json.dumps({arm: {"legal": summary["arms"][arm]["action_legal_rate"],
                            "json": summary["arms"][arm]["json_valid_rate"],
                            "train": summary["arms"][arm]["n_train"],
                            "mean_delta_vs_rule": summary["arms"][arm]["mean_delta_vs_rule"],
                            "n_calls": summary["arms"][arm]["n_model_calls"]}
                      for arm in arms}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
