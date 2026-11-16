"""Rescore archived synthetic responses with strict and fenced JSON parsing."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

from round8_qwen import ACTIONS, evaluate, rule, write


def parse(text):
    match = re.fullmatch(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
    try:
        result = json.loads(match[1] if match else text)
    except (TypeError, ValueError):
        return {}
    return result if isinstance(result, dict) else {}


def verify(out, suffix):
    def read(name):
        return json.loads((out / f"{name}.json").read_text(encoding="utf-8"))

    protocol = read("protocol")
    assert protocol["code_sha256"] == hashlib.sha256(
        Path(__file__).with_name("round8_qwen.py").read_bytes()).hexdigest()
    splits = protocol["splits"]
    families = [{row["mechanism"] for row in rows} for rows in splits.values()]
    assert sum(map(len, families)) == len(set.union(*families))
    assert read("loss")["metrics"]["token_count"] == read("token-budget")["supervised_tokens"]
    old = read("result")
    test = splits["test"]
    summary = {}
    for name in ("base", "optimized", "sft", "rules", "sft_harness_guard"):
        response = None if name == "rules" else read("sft" if name.startswith("sft") else name)
        guard = name == "sft_harness_guard"
        assert evaluate(test, response["proposals"] if response else None, guard=guard) == old[name]
        parsed = parse(response["text"]) if response else None
        result = evaluate(test, parsed, guard=guard)
        matches = []
        for row in test:
            for slots in (0, 1):
                case = {**row["visible"], "slots": slots}
                expected = rule(case)
                key = f'{case["id"]}-{slots}'
                actual = expected if parsed is None else parsed.get(key, {})
                action = actual.get("action")
                matches.append({"case": key, "diagnosis": actual.get("diagnosis") == expected["diagnosis"],
                                "action": action == expected["action"],
                                "legal": action in ACTIONS and (
                                    action == "WAIT" or (slots > 0 and case["affected"] > 0))})
        result["all_slot_states"] = {metric: mean(row[metric] for row in matches)
                                     for metric in ("diagnosis", "action", "legal")}
        result["all_slot_states"]["rows"] = matches
        summary[name] = result
    write(out, f"verification{suffix}", {"strict_metrics_reproduced": True,
                                        "split_mechanisms": [sorted(family) for family in families],
                                        "posthoc_single_fence_normalization": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    verify(args.out, args.suffix)
