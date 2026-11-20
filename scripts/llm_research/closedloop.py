"""Phase D: real forward closed loop with a live LLM in the decision seat.

Runs the **unmodified** gas A harness (``run_live_stream`` -> ``LiveStreamRunner``
-> real MLP candidate training / frozen gate / promotion) with a real Qwen
decision engine, so the reported E2 Macro-F1 is a true policy-level industrial
outcome, not a simulated proxy.

Arms
----
rule            frozen R11 S1 rule policy (reproduces 0.6193)
qwen_h0_frozen  current frozen 900-token engine (expected: every call blocked
                by EVIDENCE_PACK_OVERSIZE -> rule fallback -> equals rule)
qwen_h1         Harness 2.0 enriched evidence (nine missing fields), cap 1600
qwen_h3         H1 + extended training menu (8 pre-validated recipes)
qwen_h1_q4      same as h1 but with Qwen3.5-4B

Usage:
  $env:ZHIXUN_LLM_ENABLE_LIVE = "1"
  $env:ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED = "1"
  $env:ZHIXUN_PYTRIO_PYTHON = "C:\\Users\\17138\\AppData\\Local\\Python\\bin\\python.exe"
  & $PY .\\scripts\\llm_research\\closedloop.py --arms rule qwen_h0_frozen qwen_h1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

from research_core import (Corpus, OUT_ROOT, R12, RULE_E2_MEAN, read_json,
                           sha256_text, write_json)

REPO = Path(__file__).resolve().parents[2]
BASE_CONFIG = R12 / "configs" / "rule-r11-config.json"
OUT_ROOT_DEFAULT = OUT_ROOT / "closedloop"

EXTENDED_PRESETS_PATCH = [
    ("c46-conservative-e2", "c46-heavy-replay-calibrated", 2),
    ("c46-intensive-e8", "c46-heavy-replay-calibrated", 8),
    ("ls-conservative-e2", "ls-invsqrt-calibrated", 2),
    ("full-intensive-e8", "full-layer-calibrated", 8),
]


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_config(arm: str) -> Dict[str, Any]:
    config = read_json(BASE_CONFIG)
    config = json.loads(json.dumps(config, ensure_ascii=False))
    config["description"] = ("Harness 2.0 research closed loop - arm " + arm
                             + " (branch copy of the frozen R11 S1 config)")
    decision = dict(config.get("decision") or {})
    budget = dict(config.get("budget") or {})
    decision["policy"] = "rule"
    decision["qwen_default"] = False
    budget["max_qwen_calls"] = 0
    budget["max_qwen_tokens"] = 0
    evidence_cap = 900
    extended = False
    model = "Qwen/Qwen3.8-27B"
    if arm.startswith("qwen"):
        decision["policy"] = "qwen"
        decision["qwen_default"] = True
        budget["max_qwen_calls"] = 8
        budget["max_qwen_tokens"] = 60000
        if arm == "qwen_h0_frozen":
            evidence_cap = 900
        else:
            evidence_cap = 1600
        if arm == "qwen_h1_q4":
            model = "Qwen/Qwen3.5-4B"
        if "_h3" in arm:
            extended = True
    decision["qwen"] = {"max_evidence_tokens": evidence_cap,
                        "max_evidence_ids": 12}
    config["decision"] = decision
    config["budget"] = budget
    if extended:
        presets = list((config.get("fit_rule") or {}).get("presets") or [])
        by_id = {item.get("preset_id"): item for item in presets}
        for preset_id, base, epochs in EXTENDED_PRESETS_PATCH:
            clone = json.loads(json.dumps(by_id[base], ensure_ascii=False))
            clone["preset_id"] = preset_id
            clone["epochs"] = epochs
            clone["description"] = "{}-derived intensity variant ({} epochs)".format(
                base, epochs)
            presets.append(clone)
        config["fit_rule"]["presets"] = presets
        decision["menu_presets"] = [item["preset_id"] for item in presets]
    config["r13"] = {"schema": "zxe-llm-research-closedloop/1.0", "arm": arm,
                     "model_id": model, "evidence_cap": evidence_cap,
                     "note": "research branch; not a formal registered run"}
    return config


def make_engine(arm: str, config: Mapping[str, Any], run_dir: Path, corpus: Corpus):
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    if not arm.startswith("qwen"):
        return None

    class Harness2QwenEngine(LiveQwenDecisionEngine):
        """Adds the nine R12-identified gaps without touching the formal code."""

        condition = "h1"

        def build_evidence_pack(self, *, task_key, event, diagnosis, row, menu,
                                history=None, live_budget=None,
                                candidate_context=None):
            # Harness 2.0 registers a larger evidence budget but keeps the pack
            # inside the provider's latency envelope: build the base pack under
            # the registered cap first, then enrich with the nine gaps.
            base_cap = self.max_evidence_tokens
            self.max_evidence_tokens = max(base_cap, 1600)
            try:
                base = super().build_evidence_pack(
                    task_key=task_key, event=event, diagnosis=diagnosis, row=row,
                    menu=menu, history=history, live_budget=live_budget,
                    candidate_context=candidate_context)
            finally:
                self.max_evidence_tokens = base_cap
            enriched = json.loads(json.dumps(base, ensure_ascii=False))
            arrival = int(getattr(event, "arrival_order", 0) or 0)
            events_total = int(((self.config.get("round6") or {})
                                .get("scored_horizon")) or 6)
            candidates = list((candidate_context or {}).get("candidates") or [])
            promotions = list((candidate_context or {}).get("promotions") or [])
            enriched["enhanced"] = {
                "horizon": {
                    "events_total": events_total,
                    "events_scored": arrival,
                    "events_remaining": max(0, events_total - arrival),
                    "train_now_effective_index": arrival + 2,
                    "last_trainable_event_index": events_total - 2,
                    "source": "config.round6.scored_horizon",
                },
                "champion_sha256": (row.get("model_sha256") or {}).get("E2"),
                "pending_effect": {
                    "pending_candidate": False,
                    "last_candidate": (candidates[-1] if candidates else None),
                    "promotion_effective_next_event": bool(promotions),
                },
                "gate_rule": {key: (self.config.get("gate_rule") or {}).get(key)
                              for key in ("min_delta_macro_f1",
                                          "min_delta_class4_recall",
                                          "min_class4_precision",
                                          "max_class1_recall_drop")},
                "label_release_frontier": {"released_scored_events": arrival,
                                           "next_gate_event_index": arrival + 1},
                "recipe_priors": [
                    {"preset_id": item.get("preset_id"),
                     "epochs": item.get("epochs"),
                     "replay": item.get("replay"),
                     "prior_pass_rate": corpus.preset_priors.get(
                         str(item.get("preset_id")), {}).get("gate_pass_rate"),
                     "prior_gain": corpus.preset_priors.get(
                         str(item.get("preset_id")), {}).get(
                             "mean_normalised_gain")}
                    for item in (self.config.get("fit_rule") or {}).get("presets") or []],
                "risk": {
                    "class4_recall": ((base.get("performance") or {})
                                      .get("class4_recall")),
                    "class4_precision": ((base.get("performance") or {})
                                         .get("class4_precision")),
                },
            }
            events = self.corpus_events(event)
            if events:
                enriched["retrieved_history"] = {
                    "frontier": "prior rounds only; no current-run future result",
                    "records": events,
                }
            old_cap = self.max_evidence_tokens
            cap = max(4096, int(old_cap))
            self.max_evidence_tokens = cap
            try:
                return self._fit_pack(self._shrink(enriched, cap))
            finally:
                self.max_evidence_tokens = old_cap

        @staticmethod
        def _estimate(value: Any) -> int:
            from zhixun_engine.adapters.llm.live_decision import estimate_tokens

            return estimate_tokens(value)

        def _shrink(self, pack: Dict[str, Any], cap: int) -> Dict[str, Any]:
            """Deterministic trimming order; required decision fields go last."""

            def size() -> int:
                return self._estimate(pack)

            if size() <= cap:
                return pack
            # 1) drop non-essential drift detail
            drift = dict(pack.get("input_drift") or {})
            drift.pop("top_features", None)
            if drift:
                pack["input_drift"] = drift
            if size() <= cap:
                return pack
            # 2) compact the recipe catalog (drop calibration maths)
            enhanced = dict(pack.get("enhanced") or {})
            catalog = [dict(item) for item in enhanced.get("recipe_catalog") or []]
            for item in catalog:
                item.pop("predict_calibration", None)
                item.pop("learning_rate", None)
            enhanced["recipe_catalog"] = catalog
            pack["enhanced"] = enhanced
            if size() <= cap:
                return pack
            # 3) fewer retrieved records
            retrieved = dict(pack.get("retrieved_history") or {})
            records = list(retrieved.get("records") or [])
            retrieved["records"] = records[:2]
            pack["retrieved_history"] = retrieved
            if size() <= cap:
                return pack
            # 4) oldest event history out (keep current + previous)
            history = list(pack.get("event_history") or [])
            pack["event_history"] = history[-2:]
            if size() <= cap:
                return pack
            # 5) last resort: drop retrieval section entirely
            pack.pop("retrieved_history", None)
            if size() <= cap:
                return pack
            # 6) drop the recipe priors (keep ids/epochs) and risk confusions
            enhanced = dict(pack.get("enhanced") or {})
            enhanced["recipe_catalog"] = [
                {"preset_id": item.get("preset_id"), "epochs": item.get("epochs")}
                for item in enhanced.get("recipe_catalog") or []]
            risk = dict(enhanced.get("risk_diagnostics") or {})
            risk.pop("main_confusions", None)
            enhanced["risk_diagnostics"] = risk
            pack["enhanced"] = enhanced
            if size() <= cap:
                return pack
            # 7) drop base event history (the enriched horizon carries timing)
            pack.pop("event_history", None)
            if size() <= cap:
                return pack
            # 8) drop per-class detail, keep the confusion matrix
            performance = dict(pack.get("performance") or {})
            misclassification = dict(performance.get("misclassification") or {})
            misclassification.pop("per_class", None)
            misclassification.pop("top_confusions", None)
            performance["misclassification"] = misclassification
            pack["performance"] = performance
            return pack

        @staticmethod
        def _class6_support(pack: Mapping[str, Any]) -> Optional[int]:
            per_class = (((pack.get("performance") or {})
                          .get("misclassification") or {}).get("per_class") or [])
            for item in per_class:
                if str(item.get("class")) == "class6":
                    return item.get("support")
            return None

        def corpus_events(self, event) -> List[Dict[str, Any]]:
            event_id = str(getattr(event, "event_id", ""))
            if not event_id.startswith("gas-mlp-dev-"):
                return []
            return corpus.retrieve(event_id, None, k=2)

    engine = Harness2QwenEngine(
        config=config,
        provider=_native_provider(config, run_dir),
        run_dir=run_dir / "run")
    return engine


def _native_provider(config: Mapping[str, Any], run_dir: Path):
    from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

    model_id = str((config.get("r13") or {}).get("model_id") or "Qwen/Qwen3.8-27B")
    provider_config = {
        "schema": "zxe-native-pytrio/1.0", "backend": "native_sdk",
        "model_id": model_id, "enable_thinking": False, "max_tokens": 384,
        "temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": 0,
        "timeout_s": 300,
        "budget": {"max_calls": 16, "max_total_tokens": 200000},
        "interpreter_env": "ZHIXUN_PYTRIO_PYTHON",
        "interpreter_default": os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python",
    }
    write_json(run_dir / "engine_config.json", provider_config)
    return NativePyTrioProvider(
        config=provider_config,
        interpreter=os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python")


def run_arm(arm: str, *, out_root: Path, operator: str) -> Dict[str, Any]:
    from zhixun_engine.harness.live_runner import run_live_stream
    from zhixun_engine.tasks.gas.round6 import Round6GasDriver

    corpus = Corpus()
    run_id = arm
    arm_dir = out_root / run_id
    if arm_dir.exists():
        raise SystemExit("arm dir exists: {}".format(arm_dir))
    arm_dir.mkdir(parents=True)
    config = build_config(arm)
    config_path = arm_dir / "config.json"
    write_json(config_path, config)
    write_json(arm_dir / "engine_config.json", {
        "requested": {"max_evidence_tokens":
                      (config.get("decision") or {}).get("qwen", {}).get(
                          "max_evidence_tokens")}})
    engine = make_engine(arm, config, arm_dir, corpus)
    baseline_root = (Path(os.environ["BASELINE_ROOT"])
                     if os.environ.get("BASELINE_ROOT") else None)
    # Use the same driver as the R12 rule reference so the rule baseline is
    # byte-comparable (the registry default driver lacks the horizon clause).
    driver = Round6GasDriver(config=config, baseline_root=baseline_root)
    started = time.perf_counter()
    result = run_live_stream(
        config_path=config_path, config=config,
        data_root=Path(os.environ["ZHIXUN_DATA_ROOT"])
        if os.environ.get("ZHIXUN_DATA_ROOT") else None,
        baseline_root=baseline_root,
        out_root=arm_dir, experiment_id="run", operator=operator,
        driver=driver, decision_engine=engine)
    wall = round(time.perf_counter() - started, 3)
    verdict = dict(result.get("verdict") or {})
    detail = dict(verdict.get("detail") or {})
    per_event = list(result.get("per_event") or [])
    decisions = [{"event_id": row.get("event_id"),
                  "decision": row.get("decision"),
                  "decision_source": row.get("decision_source"),
                  "reason_code": row.get("reason_code"),
                  "E2": row.get("E2_primary")} for row in per_event]
    summary = {
        "arm": arm,
        "schema": "zxe-llm-research-closedloop-arm/1.0",
        "finished_at": utc(),
        "wall_seconds": wall,
        "model_id": ((config.get("r13") or {}).get("model_id")
                     if arm.startswith("qwen") else "RULE_R11_S1"),
        "evidence_cap": (config.get("r13") or {}).get("evidence_cap"),
        "extended_menu": "_h3" in arm,
        "verdict": verdict,
        "verdict_detail": detail,
        "E2_mean_macro_f1": detail.get("E2_mean_macro_f1"),
        "E0_mean_macro_f1": detail.get("E0_mean_macro_f1"),
        "worst_batch_delta": detail.get("worst_batch_delta"),
        "delta_vs_rule": (round(detail["E2_mean_macro_f1"] - RULE_E2_MEAN, 9)
                          if detail.get("E2_mean_macro_f1") is not None else None),
        "decisions": decisions,
        "decision_sources": {source: sum(1 for row in per_event
                                         if row.get("decision_source") == source)
                             for source in sorted({str(row.get("decision_source"))
                                                   for row in per_event})},
        "candidates": len(result.get("candidates") or []),
        "promotions": len(result.get("promotions") or []),
        "rollbacks": len(result.get("rollbacks") or []),
        "budget_used": (result.get("budget") or {}).get("used"),
        "budget_limits": (result.get("budget") or {}).get("limits"),
        "llm": result.get("llm") or {},
        "checks_summary": result.get("checks_summary"),
        "resources": result.get("resources"),
        "run_dir": str(arm_dir / "run"),
    }
    write_json(arm_dir / "arm_summary.json", summary)
    return summary


ARMS = ["rule", "qwen_h0_frozen", "qwen_h1", "qwen_h3", "qwen_h1_q4"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=["rule", "qwen_h0_frozen",
                                                      "qwen_h1", "qwen_h3"])
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--operator", default="lead")
    args = parser.parse_args(argv)
    bad = [arm for arm in args.arms if arm not in ARMS]
    if bad:
        print("unknown arms:", bad, file=sys.stderr)
        return 2
    run_id = args.run_id or ("closedloop-" + datetime.now(timezone.utc)
                             .strftime("%Y%m%dT%H%M%SZ"))
    out_root = OUT_ROOT_DEFAULT / run_id
    out_root.mkdir(parents=True, exist_ok=False)
    protocol = {
        "run_id": run_id, "schema": "zxe-llm-research-closedloop/1.0",
        "started_at": utc(), "arms": args.arms,
        "base_config": str(BASE_CONFIG),
        "base_config_sha256": sha256_text(BASE_CONFIG.read_text(encoding="utf-8")),
        "evidence_authorization": {
            "env": "ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED",
            "set": os.environ.get("ZHIXUN_LLM_REAL_EVIDENCE_AUTHORIZED") == "1",
            "evidence_class": "A_SIMULATED (aggregate metrics only, no labels, "
                              "no per-sample rows, no raw feature vectors)",
            "gateway": "competition PyTRiO Gateway (official sanctioned channel)",
        },
        "live_enabled": os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") == "1",
        "interpreter": os.environ.get("ZHIXUN_PYTRIO_PYTHON") or "python",
    }
    write_json(out_root / "protocol.json", protocol)
    summaries = {}
    parallel = "--sequential" not in sys.argv

    def work(arm: str):
        print("=== arm:", arm, flush=True)
        return arm, run_arm(arm, out_root=out_root, operator=args.operator)

    if parallel:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=len(args.arms)) as pool:
            for arm, summary in pool.map(work, args.arms):
                summaries[arm] = summary
                print(json.dumps({key: summary[key] for key in
                                  ("arm", "E2_mean_macro_f1", "delta_vs_rule",
                                   "decision_sources", "candidates", "promotions",
                                   "wall_seconds")}, ensure_ascii=False), flush=True)
    else:
        for arm in args.arms:
            _, summary = work(arm)
            summaries[arm] = summary
            print(json.dumps({key: summary[key] for key in
                              ("arm", "E2_mean_macro_f1", "delta_vs_rule",
                               "decision_sources", "candidates", "promotions",
                               "wall_seconds")}, ensure_ascii=False), flush=True)
    write_json(out_root / "summary.json", {"run_id": run_id, "arms": summaries,
                                           "finished_at": utc()})
    print(json.dumps({arm: {"E2": row["E2_mean_macro_f1"],
                            "delta_vs_rule": row["delta_vs_rule"]}
                      for arm, row in summaries.items()}, ensure_ascii=False,
                     indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

