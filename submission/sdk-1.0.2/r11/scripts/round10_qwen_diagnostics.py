"""Diagnose identical synthetic query states and same-observation price pairs."""

from collections import Counter
from round10_decision import OUT, PRICE, generate, policy, visible
from round9_harness import read_json, write_json


def run(out):
    responses = read_json(OUT / "decision-normalized/responses.json")
    raw = read_json(OUT / "decision/trajectories.json")
    normalized = read_json(OUT / "decision-normalized/trajectories.json")
    arms = {}
    for name, predictions in responses.items():
        choose = policy(name, predictions)
        grouped = {}
        for flow in generate():
            counts = grouped.setdefault(flow["mechanism"], Counter())
            for t, note in enumerate(flow["notes"][:6-flow["delay"]]):
                rows = [visible(flow, t, price) for price in PRICE]
                low, high = [choose(row, note) for row in rows]
                counts["price_pairs"] += 1
                counts["action_changes"] += low[0] != high[0]
                counts["more_expensive_action_at_high_price"] += (
                    rows[0]["cost"].get(high[0], 0) > rows[0]["cost"].get(low[0], 0))
                for row, (action, rejection, diagnostic) in zip(rows, (low, high), strict=True):
                    counts["query_states"] += 1
                    counts["invalid_or_missing"] += rejection is not None
                    counts.update({k: int(v) for k, v in diagnostic.items()})
                    counts[f"executed_{action}"] += 1
        arms[name] = {"mechanisms": grouped, "all": sum(grouped.values(), Counter())}
    assert all(a["all"]["query_states"] == 312 for a in arms.values())
    write_json(out, {"arms": arms,
                     "strict_object_only_trajectories": len(raw["raw"]),
                     "normalized_trajectories": len(normalized["raw"]),
                     "interpretation": "Action changes in price pairs are counterfactual proposal sensitivity, "
                     "not realized cumulative utility. Budget mismatch is an affordability heuristic."})


if __name__ == "__main__":
    run(OUT / "decision-normalized" / "same-observation-diagnostics.json")
