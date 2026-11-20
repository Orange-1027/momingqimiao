"""Paired live Qwen decisions on frozen development branches, outside containers."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--interpreter", default="python")
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    choices = read(args.selection)["tasks"]
    config = read(ROOT / "configs/llm/native_provider.json")
    config.update(model_id="Qwen/Qwen3.8-27B", enable_thinking=False, max_tokens=256,
                  timeout_s=75, budget={"max_calls": 6, "max_total_tokens": 12000})
    provider = NativePyTrioProvider(config=config, interpreter=args.interpreter, evidence_dir=args.output)
    readiness = provider.readiness()
    write(args.output / "readiness.json", readiness)
    if not readiness["ready"]:
        return 2

    results = []
    for task, selected in choices.items():
        arm = selected["arm"]
        key = "macro_f1_fixed6" if task == "A" else "rmse"
        ground = args.matrix / task / arm
        for step in (2, 5):
            row = read(ground / f"round-{step:02}.json")
            previous = [read(ground / f"round-{index:02}.json") for index in range(1, step)]
            context = {"task": task, "round": step, "recipe": arm, "fit_rows": row["fit_rows"],
                       "current_parent_primary": row["parent"][key],
                       "prior_rounds": [{"round": item["round"], "train": item["training"],
                                         "selection": item["action"], "parent": item["parent"][key],
                                         "candidate": item.get("candidate", {}).get(key)}
                                        for item in previous[-3:]],
                       "historical_observation": {
                           "A": "Boundary-hard replay and conservative CE have helped under drift. Guard key recalls.",
                           "B": "Long-life resampling risks 35Hz degradation. Tempering is modest and domain sensitive.",
                           "C": "Check NASA overestimation and FD003. Mild continuation can be safer."}[task]}
            receipt = provider.sample([{"role": "user", "content":
                'Decide whether to spend this round on one parent continuation; a deterministic '
                'risk gate evaluates trained candidates. Return JSON {"action":"TRAIN"} or {"action":"WAIT"}.\n'
                + json.dumps(context, separators=(",", ":"))}], overrides={"max_tokens": 256})
            raw = receipt.get("text") or ""
            try:
                if raw.strip().startswith("```"):
                    raw = raw.strip().split("\n", 1)[1].rsplit("```", 1)[0]
                value = json.loads(raw)["action"]
                action = value if value in ("TRAIN", "WAIT") else None
            except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                action = None
            delta = row["selected"][key] - row["parent"][key]
            improvement = delta if task == "A" else -delta
            result = {"task": task, "round": step, "arm": arm, "actual_reply": action,
                      "receipt_ok": receipt.get("ok"), "receipt_status": receipt.get("status"),
                      "receipt_usage": receipt.get("usage"), "latency_ms": receipt.get("latency_ms"),
                      "strong_rule": row["training"], "rule_selection": row["action"],
                      "public_improvement_rule": improvement,
                      "public_improvement_qwen": improvement if action == "TRAIN" else 0 if action == "WAIT" else None,
                      "public_improvement_combined": improvement if action in ("TRAIN", None) else 0,
                      "delta_qwen_vs_rule": 0 if action == "TRAIN" else -improvement if action == "WAIT" else None}
            results.append(result)
            write(args.output / f"{task}-{step:02}.json", {"result": result, "evidence": context, "receipt": receipt})
    write(args.output / "summary.json", {
        "scope": "Paired same-parent development Gateway comparison, no official trial",
        "valid_gateway_decisions": sum(record["actual_reply"] in ("TRAIN", "WAIT") and record["receipt_ok"]
                                       for record in results),
        "continuation": "Independent one-round counterfactuals on frozen rule trajectory",
        "records": results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
