#!/usr/bin/env python
"""r4 轨迹仿真：在冻结触发/门控/预算规则下，对（训练变体 × 逐类校准）做完整
round1..6 因果仿真，输出与 stream 运行同口径的逐批 E2 指标与晋升轨迹。

仿真与 ``harness/live_stages.py`` 的流程对齐：
- round k：先应用上一轮已决定、`effective_from_index<=k` 的晋升；再用当前 E2 冠军
  预测当前批并评分；若有 pending 候选，用候选预测同批做前向门控（决策批），
  PASS 且存在下一事件且 promotions<max_promotions → 下一轮生效；
- 决策：按冻结触发规则在 E2 本批指标上判定 TRAIN/KEEP；TRAIN 且还有候选预算且
  存在下一事件 → 用 init_fit + 事件1..k 训练候选（parent=E2 冠军）；
- 监测/回滚：按 driver.rollback_reference 与监测规则复算，出现回滚则如实记录
  （用于确认 r4 预设不会触发回滚）。

本脚本只写 ``outputs/experiments/d5-gas/<run>/``，不写正式运行证据。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import run_gas_round4_offline as off  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402

OUT_ROOT = REPO / "outputs" / "experiments" / "d5-gas"
LABELS = (1, 2, 3, 4, 5, 6)
GATE_RULE = off.GATE_RULE


# ---------------------------------------------------------------------------
# 校准
# ---------------------------------------------------------------------------
def prior_boost_vector(prior: Sequence[float], calibration: Mapping[str, Any]
                       ) -> np.ndarray:
    tau = float(calibration.get("tau", 1.0))
    boost = np.power(np.maximum(np.asarray(prior, dtype=np.float64), 1e-12),
                     -tau)
    for key, value in (calibration.get("per_class_tau") or {}).items():
        index = int(key) - 1
        boost[index] = float(np.power(
            max(float(prior[index]), 1e-12), -float(value)))
    for key, value in (calibration.get("extra_boost") or {}).items():
        boost[int(key) - 1] *= float(value)
    if calibration.get("renormalize_boost"):
        boost = boost / float(np.mean(boost))
    return boost


def calibrated_predict(model: Any, x_raw: np.ndarray,
                       calibration: Optional[Mapping[str, Any]],
                       prior: Optional[np.ndarray]) -> np.ndarray:
    p = np.asarray(model.predict(x_raw), dtype=np.float64)
    if not calibration or calibration.get("kind") != "prior_boost":
        return p
    boost = prior_boost_vector(prior, calibration)
    logp = np.log(np.maximum(p, 1e-300)) + np.log(
        np.maximum(boost, 1e-12))[None, :]
    logp -= logp.max(axis=1, keepdims=True)
    q = np.exp(logp)
    return q / q.sum(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 规则实现（与 stream_driver 对齐）
# ---------------------------------------------------------------------------
TRIGGER_RULE = {
    "rule_id": "gas-trigger-r2-compatible",
    "min_scored_events_before_train": 1,
    "clauses": [
        {"id": "class4_recall_low", "metric": "recall_c4", "op": "<=",
         "value": 0.50, "min_support": 20},
        {"id": "macro_f1_low", "metric": "macro_f1_fixed6", "op": "<=",
         "value": 0.62},
        {"id": "class1_precision_low", "metric": "precision_c1", "op": "<=",
         "value": 0.60},
    ],
}


def decide_trigger(metrics: Mapping[str, Any],
                   scored_events: int) -> Dict[str, Any]:
    display = dict(metrics.get("display") or {})
    classes = metrics.get("classes") or {}
    clauses = []
    flat = {
        "macro_f1_fixed6": float(metrics.get("macro_f1_fixed6")
                                 or display.get("primary") or 0.0),
        "recall_c4": (classes.get("4") or {}).get("recall"),
        "precision_c1": (classes.get("1") or {}).get("precision"),
        "class4_support": int((classes.get("4") or {}).get("support") or 0),
        "class1_support": int((classes.get("1") or {}).get("support") or 0),
    }
    for spec in TRIGGER_RULE["clauses"]:
        metric = spec["metric"]
        value = flat.get(metric)
        threshold = float(spec["value"])
        min_support = int(spec.get("min_support") or 0)
        support = (flat["class4_support"] if metric == "recall_c4"
                   else flat["class1_support"])
        if metric not in ("recall_c4", "precision_c1"):
            support = int(display.get("support") or 0)
        satisfied = value is not None and (
            float(value) <= threshold + 1e-9
            if str(spec.get("op") or "<=") == "<="
            else float(value) >= threshold - 1e-9)
        if min_support and int(support or 0) < min_support:
            satisfied = False
        clauses.append({"id": spec["id"], "actual": (None if value is None
                                                     else float(value)),
                        "satisfied": bool(satisfied), "support": int(support or 0)})
    hits = [item for item in clauses if item["satisfied"]]
    if scored_events < int(TRIGGER_RULE["min_scored_events_before_train"]):
        return {"decision": "KEEP", "reason_code": "NOT_ENOUGH_EVENTS",
                "clauses": clauses}
    if not hits:
        return {"decision": "KEEP", "reason_code": "NO_TRIGGER",
                "clauses": clauses}
    return {"decision": "TRAIN", "reason_code": "TRIGGERED",
            "hits": [item["id"] for item in hits], "clauses": clauses}


def decide_gate(candidate: Mapping[str, Any], incumbent: Mapping[str, Any],
                rule: Mapping[str, Any] = GATE_RULE) -> Dict[str, Any]:
    return off.gate_check(candidate, incumbent, rule)


def monitor_alerts(metrics: Mapping[str, Any], static: Mapping[str, Any]
                   ) -> List[Dict[str, Any]]:
    display = dict(metrics.get("display") or {})
    static_display = dict(static.get("display") or {})
    n = int(display.get("support") or 0)
    if n < 100:
        return []
    alerts = []
    precision4 = display.get("class4_precision")
    fpr4 = display.get("class4_false_alarm_rate")
    class1 = display.get("class1_recall")
    static_class1 = static_display.get("class1_recall")
    macro = display.get("primary")
    static_macro = static_display.get("primary")
    if precision4 is not None and precision4 < 0.25:
        alerts.append({"metric": "precision_c4"})
    if fpr4 is not None and fpr4 > 0.10:
        alerts.append({"metric": "false_alarm_rate_c4"})
    if class1 is not None and static_class1 is not None and \
            float(static_class1) - float(class1) > 0.10:
        alerts.append({"metric": "class1_recall_drop"})
    if macro is not None and static_macro is not None and \
            float(static_macro) - float(macro) > 0.02:
        alerts.append({"metric": "macro_f1_below_static"})
    return alerts


def rollback_trigger(metrics: Mapping[str, Any], static: Mapping[str, Any],
                     pre_promotion: Mapping[str, Any]) -> Dict[str, Any]:
    display = dict(metrics.get("display") or {})
    static_display = dict(static.get("display") or {})
    pre_display = dict(pre_promotion.get("display") or {})
    macro = display.get("primary")
    baselines = [float(v) for v in (static_display.get("primary"),
                                    pre_display.get("primary")) if v is not None]
    if macro is None or not baselines:
        return {"trigger": False, "reason": "macro_f1 不可判"}
    baseline = max(baselines)
    return {"trigger": float(macro) < baseline - 0.02,
            "macro_f1": float(macro), "baseline": baseline}


# ---------------------------------------------------------------------------
# 仿真
# ---------------------------------------------------------------------------
class BatchCache:
    def __init__(self, pool: "off.CausalPool") -> None:
        self.pool = pool
        self.events = {index: pool.event(index) for index in range(1, 7)}
        self.arrays = {index: off._arrays(self.events[index]["samples"])
                       for index in range(1, 7)}
        self.metrics: Dict[Tuple[int, str, str], Dict[str, Any]] = {}

    def predict_metrics(self, round_index: int, model: Any,
                        calibration: Optional[Mapping[str, Any]],
                        prior: Optional[np.ndarray], tag: str
                        ) -> Dict[str, Any]:
        model_tag = getattr(model, "_r4_cache_tag", None) or str(id(model))
        key = (round_index, model_tag, tag, "nocal" if not calibration
               else json.dumps(calibration, sort_keys=True))
        if key not in self.metrics:
            x, y = self.arrays[round_index]
            pred = calibrated_predict(model, x, calibration, prior)
            metrics = off._metrics(pred, y, tag)
            cm = metrics["confusion_matrix"]
            classes_map: Dict[str, Dict[str, Any]] = {}
            for class_index, label in enumerate(LABELS):
                support = int(metrics["support_by_class"][str(label)])
                true_positive = int(cm[class_index][class_index])
                predicted_support = int(sum(cm[row][class_index]
                                            for row in range(6)))
                classes_map[str(label)] = {
                    "support": support,
                    "true_positive": true_positive,
                    "predicted_support": predicted_support,
                    "recall": (true_positive / support if support else None),
                    "precision": (true_positive / predicted_support
                                  if predicted_support else 0.0),
                }
            metrics["classes"] = classes_map
            metrics["display"] = {
                "primary": metrics["macro_f1_fixed6"],
                "support": metrics["n"],
                "class4_precision": metrics["class4_precision"],
                "class4_recall": metrics["class4_recall"],
                "class4_false_alarm_rate": metrics["false_alarm_rate_c4"],
                "class1_recall": metrics["class1_recall"],
                "class1_precision": metrics["class1_precision"],
                "class6_to_class4_rate": metrics["class6_to_class4_rate"],
            }
            self.metrics[key] = metrics
        return self.metrics[key]


def simulate(config: Mapping[str, Any], pool: "off.CausalPool",
             package: Any, initial_path: Path,
             events: Mapping[int, Dict[str, Any]],
             cache: BatchCache, run_tag: str = "") -> Dict[str, Any]:
    training = dict(config["training"])
    calibration = config.get("calibration")
    max_candidates = int(config.get("max_total_candidates", 3))
    max_promotions = int(config.get("max_promotions", 2))
    training_variant = {key: value for key, value in training.items()
                        if key != "name"}

    init_model = package.load_model(initial_path)
    init_model._r4_cache_tag = "init"
    e0_metrics: Dict[int, Dict[str, Any]] = {
        index: cache.predict_metrics(index, init_model, None, None, "E0")
        for index in range(1, 7)}
    e2: Dict[str, Any] = {
        "model": init_model, "calibration": None, "prior": None,
        "sha": "fd1e08b2aad0", "arm": "E0_INITIAL"}
    pending: Optional[Dict[str, Any]] = None
    pending_effect: Optional[Dict[str, Any]] = None
    promotions: List[Dict[str, Any]] = []
    candidates_used = 0
    rollbacks: List[Dict[str, Any]] = []
    previous_stable: Optional[Dict[str, Any]] = None
    consecutive_alerts = 0
    rows: List[Dict[str, Any]] = []
    e2_batches: Dict[int, Dict[str, Any]] = {}

    for round_index in range(1, 7):
        event = events[round_index]
        event_id = str(event["event_id"])
        # 1) 应用上一轮决定的晋升（effective_from_index<=round_index）
        if pending_effect and int(pending_effect["effective_from_index"]) <= round_index:
            previous_stable = {
                "sha": str(e2["sha"]), "calibration": e2["calibration"],
                "prior": (None if e2["prior"] is None else list(e2["prior"])),
                "metrics": dict(pending_effect.get("incumbent_metrics") or {})}
            e2 = {"model": pending_effect["model"],
                  "calibration": pending_effect["calibration"],
                  "prior": pending_effect["prior"],
                  "sha": pending_effect["sha"], "arm": pending_effect["candidate_id"]}
            promotions.append({
                "candidate_id": pending_effect["candidate_id"],
                "decided_event_id": pending_effect["decided_event_id"],
                "effective_event_id": event_id,
                "from_sha": previous_stable["sha"],
                "to_sha": pending_effect["sha"]})
            pending_effect = None
            consecutive_alerts = 0
        # 2) E2 现役预测当前批
        e2_metrics = cache.predict_metrics(round_index, e2["model"],
                                           e2["calibration"], e2["prior"],
                                           "E2:" + str(e2["sha"]))
        e2_batches[round_index] = e2_metrics
        row: Dict[str, Any] = {"event_id": event_id,
                               "E2_metrics": e2_metrics,
                               "E0_metrics": e0_metrics[round_index],
                               "arm": e2["arm"]}
        # 3) 待评候选的前向门控
        gate_record = None
        if pending is not None:
            cand_metrics = cache.predict_metrics(
                round_index, pending["model"], pending["calibration"],
                pending["prior"], "CAND:" + pending["candidate_id"])
            verdict = decide_gate(cand_metrics, e2_metrics)
            gate_record = {"candidate_id": pending["candidate_id"],
                           "verdict": verdict, "cand_metrics": cand_metrics}
            if round_index + 1 <= 6:
                cand_next = cache.predict_metrics(
                    round_index + 1, pending["model"],
                    pending["calibration"], pending["prior"],
                    "CANDNEXT:" + pending["candidate_id"])
                gate_record["candidate_next_batch"] = {
                    "event_id": str(events[round_index + 1]["event_id"]),
                    "macro_f1": cand_next["macro_f1_fixed6"],
                    "class4_recall": cand_next["class4_recall"],
                    "class6_recall": cand_next["class6_recall"]}
            row["gate"] = gate_record
            if verdict["decision"] == "PASS":
                next_index = round_index + 1
                if next_index <= 6:
                    pending_effect = {
                        "candidate_id": pending["candidate_id"],
                        "model": pending["model"],
                        "calibration": pending["calibration"],
                        "prior": pending["prior"],
                        "sha": pending["sha"],
                        "effective_from_index": next_index,
                        "decided_event_id": event_id,
                        "incumbent_metrics": e2_metrics}
                pending = None
            elif verdict["decision"] == "REJECT":
                pending = None
        # 4) 监测/回滚（晋升后）
        if len(promotions) > 0 and pending_effect is None:
            alerts = monitor_alerts(e2_metrics, e0_metrics[round_index])
            consecutive_alerts = consecutive_alerts + 1 if alerts else 0
            rb = rollback_trigger(e2_metrics, e0_metrics[round_index],
                                  (previous_stable or {}).get("metrics") or {})
            row["monitor"] = {"n_alerts": len(alerts),
                              "consecutive_alerts": consecutive_alerts}
            if rb["trigger"] and previous_stable is not None:
                rollbacks.append({"event_id": event_id, **rb})
        # 5) 触发/决策
        decision = decide_trigger(e2_metrics, scored_events=round_index)
        row["decision"] = decision
        if (decision["decision"] == "TRAIN" and candidates_used < max_candidates
                and round_index < 6 and pending is None):
            rows_fit, pool_meta = pool.pool(round_index)
            parent = e2["model"]
            candidate_model = package.load_model(initial_path)
            candidate_model.params = {key: np.array(value, copy=True)
                                      for key, value in parent.params.items()}
            candidate_model.first = {key: np.array(value, copy=True)
                                     for key, value in parent.first.items()}
            candidate_model.second = {key: np.array(value, copy=True)
                                      for key, value in parent.second.items()}
            candidate_model.meta = dict(parent.meta)
            x_fit, y_fit = off._arrays(rows_fit)
            off.fit_variant(candidate_model, x_fit, y_fit, training_variant)
            fit_prior = np.bincount(y_fit, minlength=6).astype(np.float64) / len(y_fit)
            candidates_used += 1
            candidate_id = "cand-A-{}-{}".format(round_index, candidates_used)
            candidate_model._r4_cache_tag = "{}:{}".format(run_tag, candidate_id)
            pending = {
                "candidate_id": candidate_id, "model": candidate_model,
                "calibration": dict(calibration) if calibration else None,
                "prior": fit_prior, "sha": "cand{}".format(candidates_used),
                "fit_pool": pool_meta, "parent_sha": e2["sha"],
                "steps": int(candidate_model.meta["steps"])}
            row["candidate_trained"] = {
                "candidate_id": candidate_id,
                "n_fit": len(rows_fit), "steps_after": int(
                    candidate_model.meta["steps"]),
                "fit_events": pool_meta["events"]}
        rows.append(row)

    promoted_batches: Dict[str, List[str]] = {}
    for promo in promotions:
        promoted_batches.setdefault(promo["candidate_id"], []).append(
            promo["effective_event_id"])
    e2_scores = [e2_batches[index]["macro_f1_fixed6"] for index in range(1, 7)]
    return {
        "config": {"training_name": training.get("name"),
                   "training": training_variant,
                   "calibration": calibration,
                   "max_total_candidates": max_candidates,
                   "max_promotions": max_promotions},
        "E2_macro_f1_per_batch": [round(v, 9) for v in e2_scores],
        "E2_mean_macro_f1": round(float(np.mean(e2_scores)), 9),
        "worst_batch": round(float(np.min(e2_scores)), 9),
        "promotions": promotions,
        "n_candidates": candidates_used,
        "n_promotions": len(promotions),
        "rollbacks": rollbacks,
        "budget_ok": (candidates_used <= max_candidates
                      and len(promotions) <= max_promotions),
        "rows": rows,
        "key_batches": {
            str(events[index]["event_id"]): {
                "macro_f1": e2_batches[index]["macro_f1_fixed6"],
                "class4_recall": e2_batches[index]["class4_recall"],
                "class4_precision": e2_batches[index]["class4_precision"],
                "class6_recall": e2_batches[index]["class6_recall"],
                "class6_to_class4_rate": e2_batches[index]["class6_to_class4_rate"],
                "class1_recall": e2_batches[index]["class1_recall"],
                "class1_precision": e2_batches[index]["class1_precision"],
            } for index in range(1, 7)},
    }


# ---------------------------------------------------------------------------
# 配置网格
# ---------------------------------------------------------------------------
def training_variants() -> List[Dict[str, Any]]:
    invsqrt = {"formula": "inverse_sqrt"}
    return [
        {"name": "ctrl-full-layer-r2", "kind": "ce"},
        {"name": "wce-invsqrt", "kind": "ce", "class_weights": invsqrt},
        {"name": "ls-invsqrt", "kind": "ls", "label_smoothing": 0.05,
         "class_weights": invsqrt},
        {"name": "wce-invsqrt-c4x1.5", "kind": "ce",
         "class_weights": {"formula": "inverse_sqrt",
                           "multipliers": {"4": 1.5}}},
        {"name": "wce-invsqrt-ep8", "kind": "ce", "class_weights": invsqrt,
         "epochs": 8},
        {"name": "replay-c6-heavy-invsqrt", "kind": "ce",
         "replay": "class6_heavy", "class_weights": invsqrt},
    ]


def calibration_specs() -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = [None]
    for tau in (0.0, 0.4, 0.5):
        for tau4 in (0.0, 0.1, 0.2, 0.3):
            for k6 in (2.0, 4.0, 8.0):
                specs.append({"kind": "prior_boost", "tau": tau,
                              "per_class_tau": {"4": tau4},
                              "extra_boost": {"6": k6}})
    for k6 in (16.0, 32.0):
        specs.append({"kind": "prior_boost", "tau": 0.0,
                      "per_class_tau": {"4": 0.0},
                      "extra_boost": {"6": k6}})
    return specs


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--tag", default="trajectory")
    parser.add_argument("--max-trainings", type=int, default=0,
                        help="仅仿真前 N 个训练变体（0=全部）")
    args = parser.parse_args(argv)
    started = time.time()

    import os
    plan_path = off.PLAN_PATH.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    context = mlp_head_strategy.build_official_context(
        REPO, plan, REPO / ".venv-d01" / "Scripts" / "python.exe",
        use_worker=False)
    package = context["package"]
    initial_path = Path(context["initial_path"])
    source = mlp_head_strategy.OfflineGasFileSource(plan, data_root)
    pool = off.CausalPool(source.load())
    events = {index: pool.event(index) for index in range(1, 7)}
    cache = BatchCache(pool)

    variants = training_variants()
    if args.max_trainings:
        variants = variants[:args.max_trainings]
    specs = calibration_specs()
    results: List[Dict[str, Any]] = []
    config_index = 0
    for variant in variants:
        for spec in specs:
            config = {"training": dict(variant), "calibration": spec,
                      "max_total_candidates": 3, "max_promotions": 2}
            sim_config = dict(config)
            sim_config["training"] = dict(variant)
            config_index += 1
            results.append(simulate(sim_config, pool, package, initial_path,
                                    events, cache,
                                    run_tag="cfg{}".format(config_index)))
    results.sort(key=lambda item: -item["E2_mean_macro_f1"])
    run_id = off._run_id(args.tag)
    out_dir = OUT_ROOT / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    off._write_json(out_dir / "trajectory_sweep.json", {
        "run_id": run_id,
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "n_configs": len(results),
        "results": results,
        "wall_seconds": round(time.time() - started, 3)})
    lines = ["# r4 轨迹仿真（冻结触发/门控/预算）", "",
             "| # | training | calibration | b5 | b6 | b7 | b8 | mean | prom | cand |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for rank, item in enumerate(results[:30], start=1):
        calib = item["config"]["calibration"]
        label = ("none" if not calib else
                 "tau={} tau4={} k6={}".format(
                     calib.get("tau"),
                     (calib.get("per_class_tau") or {}).get("4"),
                     (calib.get("extra_boost") or {}).get("6")))
        batches = item["E2_macro_f1_per_batch"]
        lines.append("| {} | {} | {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {} | {} |".format(
            rank, item["config"]["training_name"], label,
            batches[2], batches[3], batches[4], batches[5],
            item["E2_mean_macro_f1"], item["n_promotions"],
            item["n_candidates"]))
    (out_dir / "trajectory_summary.md").write_text("\n".join(lines) + "\n",
                                                   encoding="utf-8")
    print("RUN_DIR=" + str(out_dir))
    print("\n".join(lines[:31]))
    print("WALL={}s".format(round(time.time() - started, 3)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
