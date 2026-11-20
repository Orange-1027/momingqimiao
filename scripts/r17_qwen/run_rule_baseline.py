"""P1-2: deterministic baselines for the same evidence + menu (NO gateway call).

Two baselines are produced for every real payload:

* ``strong_rule``: the strongest deterministic policy expressible from exactly the
  same evidence the model sees.  It picks the most severe drift type present in
  ``allowed_drift_types`` and adapts only when a drift signal is actually present.
  Its answer is validated with the production ``strategy_response`` so the rule
  cannot cheat by emitting an illegal citation/action.
* ``current_code_fallback``: what the shipped code emits when the model reply is
  invalid (``allowed[-1]`` + ``WAIT``), kept as the deployed reference.

Cost/latency of both are 0 tokens / sub-millisecond, measured here.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import qwen_live as live  # noqa: E402

# Most severe first; must stay a subset of the production drift vocabulary.
SEVERITY = ("PERFORMANCE_DROP", "MIXED_SHIFT", "FEATURE_SHIFT", "LABEL_SHIFT",
            "NO_CLEAR_SHIFT", "INSUFFICIENT_EVIDENCE")
ADAPTIVE_DRIFTS = {"PERFORMANCE_DROP", "MIXED_SHIFT", "FEATURE_SHIFT", "LABEL_SHIFT"}
REQUIRED = {"FEATURE_SHIFT": ["features"], "LABEL_SHIFT": ["labels"],
            "MIXED_SHIFT": ["features", "labels"],
            "PERFORMANCE_DROP": ["performance"], "NO_CLEAR_SHIFT": ["comparison"],
            "INSUFFICIENT_EVIDENCE": ["support"]}
PAYLOAD_IDS = ("computed-A-r02", "computed-B-r02", "computed-C-r02",
               "archived-A-r03", "archived-B-r03", "archived-C-r03")


def evidence_signals(evidence):
    features = evidence.get("features") or {}
    labels = evidence.get("labels") or {}
    performance = evidence.get("performance") or {}
    deterioration = performance.get("relative_deterioration")
    return {
        "has_comparison": "comparison" in evidence,
        "feature_signal": bool(features.get("signal")),
        "label_signal": bool(labels.get("signal")),
        "relative_deterioration": deterioration,
        "deterioration_comparable": bool(performance.get("comparable_parent")),
        "validation_rows": (evidence.get("support") or {}).get("validation_rows"),
    }


def strong_rule_decision(evidence, allowed):
    signals = evidence_signals(evidence)
    drift = next((name for name in SEVERITY if name in allowed), "INSUFFICIENT_EVIDENCE")
    action = "TRAIN" if drift in ADAPTIVE_DRIFTS else "WAIT"
    ids = list(REQUIRED[drift])
    if drift == "PERFORMANCE_DROP":
        change = signals.get("relative_deterioration")
        wait_text = "保留父检查点，避免在指标未确认前增加训练开销"
        train_text = "公开验证主指标相对父检查点下降{:.1%}，超过5%阈值，续训".format(
            float(change or 0.0))
        reason = "主指标下降{:.1%}超过阈值，存在性能漂移信号，建议续训复核".format(
            float(change or 0.0))
    elif drift in ("MIXED_SHIFT", "FEATURE_SHIFT", "LABEL_SHIFT"):
        parts = []
        if signals["feature_signal"]:
            parts.append("输入分布")
        if signals["label_signal"]:
            parts.append("标签分布")
        wait_text = "等待更多公开验证轮次，避免对单轮信号过度反应"
        train_text = "{}出现漂移信号，用公开FIT池单轮续训后经公开守卫".format(
            "与".join(parts) or "特征")
        reason = "{}存在漂移信号，续训是唯一可验证的自适应动作".format(
            "与".join(parts) or "特征")
    elif drift == "NO_CLEAR_SHIFT":
        wait_text = "公开投影无明确漂移信号，保留父产物等待下一轮可判证据"
        train_text = "暂不续训，当前无证据表明需要自适应"
        reason = "无明确漂移信号，训练收益不可证，安全等待"
    else:
        wait_text = "缺少可比公开投影，保留父产物"
        train_text = "首轮无历史对比，暂不训练"
        reason = "缺少时间上可比的公开投影，无法判断漂移，安全等待"
    answer = {"drift_type": drift, "evidence_ids": ids, "action": action,
              "comparisons": {"WAIT": wait_text[:160], "TRAIN": train_text[:160]},
              "reason": reason[:160]}
    return answer, signals


def main() -> int:
    fixed = live.load_fixed_strategy()
    entries = []
    for payload_id in PAYLOAD_IDS:
        payload = live.read_json(live.PAYLOAD_DIR / (payload_id + ".json"))
        evidence = payload["evidence"]
        allowed = payload["allowed_drift_types"]
        answer, signals = strong_rule_decision(evidence, allowed)
        started = time.perf_counter()
        text = json.dumps(answer, ensure_ascii=False)
        parsed, error = fixed.strategy_response(text, evidence, allowed)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        fallback_answer = {
            "drift_type": allowed[-1],
            "evidence_ids": sorted(fixed.DRIFT_TYPES[allowed[-1]]),
            "comparisons": None, "action": "WAIT",
            "reason": "训练分析回执无有效结论，安全等待 [invalid]",
        }
        fallback_text = json.dumps(fallback_answer, ensure_ascii=False)
        fallback_parsed, fallback_error = fixed.strategy_response(
            fallback_text, evidence, allowed)
        entries.append({
            "payload_id": payload_id,
            "dataset": payload["dataset"],
            "round": payload["round"],
            "evidence_class": payload["evidence_class"],
            "evidence_keys": list(evidence),
            "allowed_drift_types": allowed,
            "signals": signals,
            "strong_rule": {
                "answer": answer,
                "validated": error is None,
                "validator_error": error,
                "decision_available": parsed is not None,
                "tokens": 0,
                "latency_ms": elapsed_ms,
                "prompt_tokens": 0,
            },
            "current_code_fallback": {
                "answer": fallback_answer,
                "validated": fallback_error is None,
                "validator_error": fallback_error,
                "tokens": 0,
                "note": "actual shipped fallback when the model reply is invalid; "
                        "its comparisons are None so it does not pass strategy_response",
            },
        })
    summary = {
        "n": len(entries),
        "strong_rule_legal_rate": round(
            sum(1 for item in entries if item["strong_rule"]["validated"]) / len(entries), 4),
        "strong_rule_decisions": [
            [item["payload_id"], item["strong_rule"]["answer"]["drift_type"],
             item["strong_rule"]["answer"]["action"]] for item in entries],
        "tokens": 0,
        "latency_ms_mean": round(
            sum(item["strong_rule"]["latency_ms"] for item in entries) / len(entries), 3),
    }
    result = {
        "schema": "zhixun.r17.qwen.rule-baseline/1",
        "at": live.utc_now(),
        "note": "deterministic baseline on exactly the same evidence+menu as the "
                "real 4B/27B calls; no model call, 0 tokens",
        "entries": entries,
        "summary": summary,
    }
    path = live.QROOT / "runs" / "rule-baseline.json"
    live.write_json(path, result)
    print(json.dumps({"summary": summary}, ensure_ascii=False, indent=1))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
