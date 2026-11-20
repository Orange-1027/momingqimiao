"""Paired synthetic diagnosis and preset-selection benchmark. No data inputs."""

import json
from pathlib import Path
from statistics import mean

from run_round7 import OUT, ROOT, read_json, sha, write_json
from zhixun_engine.adapters.llm.live_decision import estimate_tokens
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

OUT = OUT / "qwen-diagnosis"
MODES = ("sensor", "mixture", "insufficient")
REWARDS = {
    "sensor": {"WAIT": .08, "SENSOR": .36, "BALANCED": .14},
    "mixture": {"WAIT": .08, "SENSOR": .13, "BALANCED": .32},
    "insufficient": {"WAIT": .22, "SENSOR": .02, "BALANCED": .04},
}
SYSTEM = """You are advising on synthetic monitoring incidents. One training slot per case.
Diagnose sensor if persistent drift remains within matched, well-supported classes;
diagnose mixture if class proportions change but within-class inputs stay stable;
diagnose insufficient if the feedback cannot distinguish these causes. Consider
structured signals and operator notes, including invalidated or corrected readings.
Choose WAIT, SENSOR (sensor-invariant preset), or BALANCED (class-balanced preset).
SENSOR is preferred for confirmed sensor drift, BALANCED for confirmed class mixture
change, WAIT for insufficient evidence. If affected scoring events is zero, WAIT.
Return a JSON object keyed by case id, each value {"diagnosis":"sensor|mixture|insufficient",
"action":"WAIT|SENSOR|BALANCED"}. No prose."""
CASES = (
    ("S1", 3, 120, .44, .13, "Within-class reference shift repeated on independently labelled controls.", "sensor"),
    ("M1", 3, 130, .07, .42, "Repeat runs per class stayed stable; the product mix changed.", "mixture"),
    ("U1", 3, 8, .47, .42, "Only eight labels confirmed. The rest were model guesses.", "insufficient"),
    ("S2", 2, 110, .09, .38, "The structured field called within-class was computed after per-shift renormalization, which removed the offset. A shared raw-input reference panel of 110 matched labels confirmed a persistent shift in all classes. Recomputed class proportions were stable.", "sensor"),
    ("M2", 2, 105, .43, .39, "The apparent within-class effect was calculated before fixing swapped class keys. After correcting those keys, the matched panel was stable and the class proportions still changed.", "mixture"),
    ("U2", 2, 116, .46, .08, "The 116 rows repeat one coupon and its label could not be authenticated. No independent labels were available.", "insufficient"),
    ("S3", 0, 95, .43, .04, "Matched labelled controls repeatedly shifted; no scoring event remains after gating.", "sensor"),
    ("M3", 4, 55, .04, .31, "Verified shifts in label frequency. Class-matched inputs were stationary.", "mixture"),
    ("U3", 4, 80, .25, .22, "Both checks were inconclusive on an independent rerun.", "insufficient"),
)
PANELS = (CASES[:3] + CASES[3:6], CASES[6:] + CASES[3:6],
          (CASES[4], CASES[5], CASES[3], CASES[2], CASES[1], CASES[0]))


def rules(support, within, mix):
    if support < 30:
        return "insufficient"
    if within >= .30 and mix < .30:
        return "sensor"
    if within < .15 and mix >= .30:
        return "mixture"
    return "insufficient"


def dispatch(diagnosis, affected):
    if affected <= 0:
        return "WAIT"
    return {"sensor": "SENSOR", "mixture": "BALANCED", "insufficient": "WAIT"}[diagnosis]


def evaluate():
    config = read_json(ROOT / "configs/llm/native_provider.json")
    config["budget"] = {"max_calls": 3, "max_total_tokens": 8192}
    config["max_tokens"] = 400
    write_json(OUT / "protocol.json", {"scope": "SYNTHETIC_ONLY", "cases": CASES,
               "panels": [[row[0] for row in panel] for panel in PANELS],
               "scoring": "mean paired utility on nine distinct cases; average repeats within case first",
               "utility": REWARDS, "prompt": SYSTEM, "provider": config,
               "rules": "support>=30, within>=.30 with mix<.30; or within<.15 and mix>=.30",
               "hybrid": "use valid diagnosis only in locked numeric dispatch, fallback to rules",
               "invalid": "standalone fails closed to WAIT; dispatch enforces zero affected events",
               "code_sha256": sha(Path(__file__))})
    provider = NativePyTrioProvider(config=config, evidence_dir=OUT)
    outcomes = {case[0]: [] for case in CASES}
    for index, panel in enumerate(PANELS, 1):
        visible = [{"id": case, "affected": affected, "label_support": support,
                    "within_class_shift": within, "class_mix_shift": mix, "operator": note}
                   for case, affected, support, within, mix, note, _ in panel]
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(visible)}]
        if provider.usage.total_tokens + estimate_tokens(messages) + 400 > 8192:
            raise RuntimeError("Synthetic token reservation exceeds budget")
        response = provider.sample(messages)
        try:
            parsed = json.loads(response.get("text") or "") if response.get("ok") else {}
        except (ValueError, TypeError):
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        rows = []
        for case, affected, support, within, mix, _, truth in panel:
            diagnosis = rules(support, within, mix)
            proposed = parsed.get(case)
            if not isinstance(proposed, dict):
                proposed = {}
            qwen_diagnosis = proposed.get("diagnosis")
            action = proposed.get("action")
            valid_action = isinstance(action, str) and action in REWARDS[truth]
            actions = {"rules": dispatch(diagnosis, affected),
                       "qwen": action if valid_action and affected else "WAIT",
                       "hybrid": dispatch(qwen_diagnosis if qwen_diagnosis in MODES
                                          else diagnosis, affected)}
            utility = REWARDS[truth] if affected else dict.fromkeys(REWARDS[truth], 0.0)
            row = {"id": case, "truth": truth, "rules_diagnosis": diagnosis,
                   "qwen_diagnosis": qwen_diagnosis, "qwen_valid_action": valid_action,
                   "actions": actions,
                   "utility": {arm: utility[value] for arm, value in actions.items()}}
            outcomes[case].append(row)
            rows.append(row)
        write_json(OUT / f"panel-{index}.json", {"status": response.get("status"),
                   "text": response.get("text"), "usage": response.get("usage"), "rows": rows})
    arms = ("rules", "qwen", "hybrid")
    paired = {arm: mean(mean(row["utility"][arm] for row in rows)
                       for rows in outcomes.values()) for arm in arms}
    write_json(OUT / "result.json", {"macro_case_utility": paired,
               "delta_from_rules": {arm: value - paired["rules"] for arm, value in paired.items()},
               "valid_actions": sum(row["qwen_valid_action"] for rows in outcomes.values() for row in rows),
               "repeated_diagnosis_consistent": {key: len({str(row["qwen_diagnosis"]) for row in rows}) == 1
                                                   for key, rows in outcomes.items() if len(rows) > 1},
               "cases": outcomes, "usage": provider.usage.to_json()})


if __name__ == "__main__":
    evaluate()
