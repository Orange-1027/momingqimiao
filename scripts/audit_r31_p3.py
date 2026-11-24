"""Check P3 paired outcomes and export a provenance-linked review set from P2."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from baselines import r31_experiment as pilot, r31_sequence as sequence
from r17_qwen import qwen_live


def load(path):
    return json.loads(path.read_bytes())


def row_metrics(path):
    row = load(path)
    trial = row.get("r31_experiment") or {}
    record = trial.get("sequence") or {}
    candidates = trial.get("candidates", [])
    attempts = [item for stage in record.get("stages", []) for item in stage["planning"]["attempts"]]
    if not attempts and trial:
        attempts = [{"validation_error": value} for value in trial["validation_errors"]]
    metric = row.get("selected_metrics") or {}
    for call in row["calls"]:
        raw_path = (path.parent / f"case-{row['round']:02d}" / "model-evidence" / "raw" /
                    f"batch-{call['batch']}" / f"{call['call_seq']:02d}_{call['label']}.json")
        response = load(raw_path)
        assert qwen_live.sha256_text(qwen_live.canonical_json(response["messages"])) == call["messages_sha256"]
        assert qwen_live.sha256_text(str(response["gateway_result"].get("text") or "")) == call["text_sha256"]
    assert row["projection"]["terminal_rows_exposed_to_harness"] == 0
    basis = (record["stages"][-1].get("revision") or {}).get("decision_basis") if record.get("stages") else None
    summary = {"round": row["round"], "arm": row["arm"], "completed": row["completed"],
               "active": metric.get("macro_f1_fixed6"), "worst_recall": metric.get("worst_recall"),
               "promoted": row.get("promoted"), "class_recall": metric.get("class_recall"),
               "in_service_gain": (metric["macro_f1_fixed6"] - row["local_public_parent"]["macro_f1_fixed6"]
                                   if metric and row.get("local_public_parent") else None),
               "work": record.get("work_used") if record else
               ((trial.get("plan") or {}).get("estimated_work_units") if trial else None),
               "route": (trial.get("hybrid") or {}).get("route", {}).get("applied_action"),
               "stop_reason": record.get("stop_reason"), "basis": basis,
               "attempts": len(attempts), "invalid": [x["validation_error"] for x in attempts if x.get("validation_error")],
               "qwen_calls": len(row["calls"]), "tokens": sum(c["usage"]["total_tokens"] for c in row["calls"]),
               "gateway_latency_s": sum(c["latency_ms"] or 0 for c in row["calls"]) / 1000,
               "worker_cpu_s": row["cpu_seconds"], "wall_s": row["wall_seconds"],
               "peak_rss_bytes": row["lifetime_peak_rss_bytes"],
               "candidate_cpu_s": sum(c["cpu_seconds"] for c in candidates),
               "candidate_wall_s": sum(c["wall_seconds"] for c in candidates),
               "candidate_count": len(candidates) if trial else int(bool(row.get("candidate_artifact_id"))),
               "eligible_count": sum(c.get("eligible_locally", False) for c in candidates) if trial else
                                 int(bool(row.get("candidate_artifact_id") and row.get("deterministic_guard_passed")))}
    if source := row.get("measurement_source"):
        training = Path(source) / "state" / f"A-r{row['round']:02d}" / "training.json"
        if training.is_file():
            fit = load(training)
            summary["work"] = fit["final_epochs"] - fit["initial_epochs"]
        else:
            summary["work"] = 0
        reference = path.parent / "reference-verification.json"
        if reference.is_file():
            verified = load(reference)["cases"][row["round"] - 1]
            summary["candidate_cpu_s"] = verified["archived_training_cpu_seconds"]
            summary["candidate_wall_s"] = verified["archived_training_wall_seconds"]
            summary["peak_rss_bytes"] = max((r["memory_peak_bytes"] for r in verified["archived_resources"]
                                              if r.get("memory_peak_bytes") is not None), default=None)
            summary["memory_source"] = "archived cgroup peak, not Windows worker RSS"
    if row["arm"] in ("H2", "H3", "H3-old") and len(record.get("stages", [])) == 2 and candidates:
        planning = record["stages"][1]["planning"]
        first = candidates[0]
        if row["arm"] == "H2":
            assert "experiment_feedback" not in record["stages"][1]["evidence_ids"]
            assert planning["requested_at"] <= first["started_at"]
        else:
            assert "experiment_feedback" in record["stages"][1]["evidence_ids"]
            assert first["finished_at"] <= planning["requested_at"]
    return row, summary


def aggregate(rows):
    by_arm = {}
    for row in rows:
        by_arm.setdefault(row["arm"], []).append(row)
    result = {}
    for arm, series in by_arm.items():
        series.sort(key=lambda item: item["round"])
        active = [row["active"] for row in series if row["active"] is not None]
        result[arm] = {
            "rounds": len(series), "complete": sum(row["completed"] for row in series),
            "mean_active": mean(active) if active else None, "worst_active": min(active, default=None),
            "last_active": active[-1] if active else None, "promotions": sum(bool(row["promoted"]) for row in series),
            "realized_work": sum(row["work"] or 0 for row in series),
            "route_counts": dict(Counter(row["route"] for row in series if row["route"])),
            **{key: sum(row[key] or 0 for row in series) for key in
               ("attempts", "candidate_count", "eligible_count", "candidate_cpu_s", "candidate_wall_s",
                "qwen_calls", "tokens", "gateway_latency_s")},
            "schema_rejections": sum(len(row["invalid"]) for row in series),
            "peak_rss_bytes": max((row["peak_rss_bytes"] or 0 for row in series), default=0),
        }
    return result


def counterfactual(arm, rule):
    trial = arm.get("r31_experiment") or {}
    stop = (trial.get("sequence") or {}).get("stop_decision")
    base = trial.get("candidates", [])
    tested = (rule.get("r31_experiment") or {}).get("candidates", [])
    if not stop or not base or len(tested) < 2:
        return None
    first, other = base[0], tested[0]
    if first.get("status") != "validated" or other.get("status") != "validated":
        return None
    keys = ("parent_checkpoint_sha256", "parent_optimizer_sha256", "fit_sha256", "validation_sha256")
    same = all(first[key] == other[key] for key in keys)
    same = (same and sequence.execution_key(first["spec"]) == sequence.execution_key(other["spec"])
            and first["component"]["main"]["sha256"] == other["component"]["main"]["sha256"])
    if not same:
        return None
    challenger = tested[1]
    assert all(first[key] == challenger[key] for key in keys)
    assert challenger["spec"]["epochs"] <= stop["remaining_work"]
    current = arm["selected_metrics"]["macro_f1_fixed6"]
    actual_rule_winner = rule["selected_metrics"]["macro_f1_fixed6"]
    return {"round": arm["round"], "decision": stop, "alternative": challenger["spec"],
            "policy_active": current, "alternative_policy_active": actual_rule_winner,
            "measured_missed_gain": max(0., actual_rule_winner - current),
            "alternate_eligible": challenger.get("eligible_locally", False),
            "alternate_industrial_cpu_s": challenger["cpu_seconds"],
            "alternate_industrial_wall_s": challenger["wall_seconds"],
            "alternate_qwen_tokens": 0, "matched_first_artifact": first["component"]["main"]["sha256"]}


def p2_review_set(root):
    parts = ("trials", "contract", "exploration", "grounded-sdk")
    counts = [load(root / f"r31-p2-{part}" / "trajectory_quality.json") for part in parts]
    replays = ("blind-replays", "exploration-replays", "grounded/contract-full", "grounded/contract-blind",
               "grounded/exploration-full", "grounded/exploration-blind")
    assert sum(x["round_records"] for x in counts) == 52
    assert sum(len(load(root / f"r31-p2-{part}" / "comparisons.json")) for part in replays) == 13
    examples = (
        ("metrics", "r31-p2-exploration/r03/r03/G3/round-03.json",
         "Ethanol recall fell, precision rose. Labelling the loss as precision is wrong."),
        ("attribution", "r31-p2-exploration/r06/r06/G3/round-06.json",
         "Current R6 first candidate was eligible. A claim that the current result was rejected is wrong."),
        ("attribution", "r31-p2-contract/r10/r10/G3/round-10.json",
         "The feedback packet is from the R10 candidate, not an R9 historical attempt."),
        ("schema", "r31-p2-trials/r07/r07/G2/round-07.json",
         "A FIT SHA is evidence, not a legal fit enum. Keep the rejected raw reply and the repair."),
        ("schema", "r31-p2-trials/r08/r08/G3/round-08.json",
         "The action enum is case-sensitive, and TRAIN requires an admissible candidate count and finite legal values."),
        ("revision", "r31-p2-grounded/contract-full/r10/result.json",
         "The target gain was reached, but supported recall risk still blocked the first candidate. Score the subsequent experiment separately."),
        ("experience", "r31-p2-contract/r05/r05/H-similar/round-05.json",
         "Only earlier completed rounds can be retrieved. Historical risk does not establish that every untested mechanism will fail."),
        ("stop_opportunity", "r31-p2-grounded/contract-blind/r02/result.json",
         "With the same first artifact, a separately executed 5-unit natural candidate was eligible and the SDK comparison promoted it."),
        ("stop_cost", "r31-p2-grounded-sdk/r06/G3/round-06.json",
         "The fixed parent and measured first result support stopping. The complete paired SDK arms selected equal scores with 5 versus 10 work units."),
    )
    return [{"ability": ability, "record": path, "sha256": pilot.digest(root / path), "rubric": rubric,
             "question": "Using the linked real request, reply and measured result, justify the correct interpretation from the evidence.",
             "provenance": "P2 real Gateway and industrial evidence", "use": "human-reviewed development evaluation only"}
            for ability, path, rubric in examples]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--p2-experiments", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    matched = [row_metrics(p) for p in sorted(root.glob("matched/r*/*/round-*.json"))]
    chains = [row_metrics(p) for p in sorted(root.glob("chain/*/round-*.json"))]
    reliability = [row_metrics(p) for p in sorted(root.glob("reliability/r*/*/round-*.json"))]
    index = {(row["round"], row["arm"]): row for row, _ in matched}
    for n in sorted({row["round"] for row, _ in matched}):
        state = [row for row, _ in matched if row["round"] == n]
        for key in ("train_file_sha256", "validation_file_sha256"):
            assert len({row["projection"][key] for row in state}) == 1
        assert len({row["parent_checkpoint_sha256"] for row in state}) == 1
    for arm in {r["arm"] for r, _ in chains}:
        state = [r for r, _ in chains if r["arm"] == arm]
        for prev, cur in zip(state, state[1:]):
            assert prev["round"] + 1 == cur["round"]
            assert (prev.get("selected_checkpoint_sha256") or prev["selected_metrics"]["checkpoint_sha256"]) == cur["parent_checkpoint_sha256"]
    counterfactuals = []
    for n in (2, 5, 6):
        if (n, "R2rules") in index:
            for arm in ("H3", "H3-old"):
                if (n, arm) in index and (result := counterfactual(index[n, arm], index[n, "R2rules"])):
                    counterfactuals.append({"stop_arm": arm, **result})
    audit = {"matched": aggregate([m for _, m in matched]), "chains": aggregate([m for _, m in chains]),
             "matched_rounds": [m for _, m in matched], "chain_rounds": [m for _, m in chains],
             "reliability_rounds": [m for _, m in reliability],
             "stop_counterfactuals": counterfactuals, "terminal_rows": 0}
    pilot.json_file(root / "aggregate-audit.json", audit)
    with (root / "specialty-eval.jsonl").open("w", encoding="utf8") as out:
        for case in p2_review_set(args.p2_experiments):
            out.write(pilot.canonical(case) + "\n")


if __name__ == "__main__":
    main()
