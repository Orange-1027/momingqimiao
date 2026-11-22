"""Reconcile completed R24 benchmark records; no training or data loading."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

KEY = {"A": "macro_f1", "B": "rmse", "C": "rmse"}


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main(root):
    entries, scalars, groups, summaries = {}, [], [], {}
    for task in "ABC":
        key = KEY[task]
        for experiment in ("E0", "E1", "E2"):
            folder = root / experiment / task
            assert json.loads((folder / "completed.json").read_bytes())["rounds"] == 10
            rows = [json.loads(line) for line in (folder / "rounds.jsonl").read_bytes().splitlines()]
            assert [row["round"] for row in rows] == list(range(1, 11))
            entries[task, experiment] = rows
            for number, row in enumerate(rows, 1):
                d = row["decision"]
                assert row["evidence"]["terminal_rows_exposed_to_harness"] == 0
                assert len(d["used_history_ids"]) == number - 1
                if number > 1:
                    assert d["lineage"]["inheritance"]["status"] == "MATCH"
                    assert d["lineage"]["parent"]["checkpoint_sha256"].removeprefix("sha256:") == rows[number - 2]["selected_sha256"]
                if experiment == "E0":
                    assert row["candidate_request"] is None
                    assert row["selected_sha256"] == json.loads((folder / "frozen-config.json").read_bytes())["initial_checkpoint_sha256"]
                candidate = row["public"].get("candidate", {})
                scalar = {"task": task, "experiment": experiment, "round": number,
                    "new_fit_rows": row["evidence"]["new_fit_rows"], "fit_rows": row["evidence"]["cumulative_fit_rows"],
                    "validation_rows": row["evidence"]["validation_rows"], "training": d["experiment"]["training_action"],
                    "selection": d["experiment"]["selection_action"], "primary": key,
                    "parent": row["public"]["parent"][key], "candidate": candidate.get(key),
                    "selected": row["public"]["selected"][key], "audit_selected": row["audit"]["selected"][key],
                    "audit_device_equal_rmse": row["audit"]["selected"].get("unit_equal_mean_rmse"),
                    "candidate_guard_reason": d.get("candidate_guard_reason"), "reason": d["reason"],
                    "history_refs": len(d["used_history_ids"]), "selected_sha256": row["selected_sha256"],
                    "round_wall_seconds": row["resources"]["round_wall_seconds"],
                    "harness_wall_seconds": d["experiment"]["resources"].get("wall_seconds"),
                    "harness_cpu_seconds": d["experiment"]["resources"].get("process_cpu_seconds"),
                    "peak_working_set_bytes": row["resources"]["peak_working_set_bytes"]}
                scalars.append(scalar)
                for role, scores in row["audit"].items():
                    for group, metrics in scores["strata"].items():
                        groups.append({"task": task, "experiment": experiment, "round": number,
                                       "role": role, "group": group, "rows": metrics["rows"], key: metrics[key]})
            final = rows[-1]
            train = [r for r in rows if r["candidate_request"]]
            better = [r["round"] for r in train if (r["public"]["candidate"][key] - r["public"]["parent"][key]) * (1 if task == "A" else -1) > 1e-9]
            blocked = [r["round"] for r in train if r["round"] in better and r["decision"]["experiment"]["selection_action"] != "PROMOTE"]
            summaries[f"{task}/{experiment}"] = {
                "public_final": final["public"]["selected"], "audit_final": final["audit"]["selected"],
                "training_rounds": [r["round"] for r in train],
                "promotion_rounds": [r["round"] for r in rows if r["decision"]["experiment"]["selection_action"] == "PROMOTE"],
                "primary_improved_rounds": better, "improved_but_not_promoted": blocked,
                "rejections": dict(Counter(r["decision"].get("candidate_guard_reason") or r["decision"]["reason"] for r in train if r["decision"]["experiment"]["selection_action"] != "PROMOTE")),
                "resources": json.loads((folder / "completed.json").read_bytes()),
                "selected_sha256": final["selected_sha256"]}
            if experiment == "E2":
                with (folder / "pretrain-exchanges.jsonl").open("w", encoding="utf-8") as stream:
                    for row in rows:
                        d = row["decision"]
                        strategy = d["training_decision"]
                        parent = d["lineage"]["parent"]
                        ev = row["evidence"]
                        context = {"schema": "zhixun.r24-pretrain-context/1", "scope": "A_SIMULATED", "task": task,
                            "round": row["round"], "parent": {**parent, "inheritance_status": d["lineage"]["inheritance"]["status"]},
                            "release": {**ev, "train_sha256": ev["train_file_sha256"], "validation_sha256": ev["validation_file_sha256"]},
                            "public_evidence": strategy["evidence"],
                            "own_history": [{"round": p["round"], "training_action": p["decision"]["experiment"]["training_action"],
                                "selection_action": p["decision"]["experiment"]["selection_action"], "reason": p["decision"]["reason"]}
                                for p in rows[:row["round"] - 1]],
                            "budget": {"remaining_wall_seconds": None, "candidate_limit": 1, "model_token_limit": 512},
                            "allowed_actions": ["WAIT", "TRAIN"],
                            "allowed_recipes": [json.loads((folder / "frozen-config.json").read_bytes())["recipe"]]}
                        answer = {k: strategy[k] for k in ("drift_type", "evidence_ids", "comparisons", "action", "reason")}
                        schema = json.loads((Path(__file__).resolve().parents[1] / "configs/schemas/r24_pretrain_decision.json").read_bytes())
                        assert set(schema["properties"]["context"]["required"]) <= context.keys()
                        assert set(schema["properties"]["context"]["properties"]["parent"]["required"]) <= context["parent"].keys()
                        assert set(schema["properties"]["context"]["properties"]["release"]["required"]) <= context["release"].keys()
                        assert set(schema["properties"]["answer"]["required"]) == answer.keys()
                        assert all(p["round"] < row["round"] for p in context["own_history"])
                        assert all(p["round"] < row["round"] for p in context["public_evidence"].get("history", {}).get("observations", []))
                        assert context["release"]["terminal_rows_exposed_to_harness"] == 0
                        stream.write(json.dumps({"context": context, "answer": answer}, ensure_ascii=False) + "\n")
    for task in "ABC":
        initial = []
        for experiment in ("E0", "E1", "E2"):
            initial.append(entries[task, experiment][0]["decision"]["lineage"]["parent"]["checkpoint_sha256"])
        assert len(set(initial)) == 1
        for i in range(10):
            for field in ("train_file_sha256", "validation_file_sha256", "protocol_sha256"):
                assert len({entries[task, exp][i]["evidence"][field] for exp in ("E0", "E1", "E2")}) == 1
            assert len({entries[task, exp][i]["audit"]["selected"]["id_sha256"] for exp in ("E0", "E1", "E2")}) == 1
    with (root / "round-comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=scalars[0].keys()); writer.writeheader(); writer.writerows(scalars)
    with (root / "subgroup-comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=("task", "experiment", "round", "role", "group", "rows", "macro_f1", "rmse"))
        writer.writeheader(); writer.writerows(groups)
    write_json(root / "summary.json", summaries)
    write_json(root / "reconciliation.json", {"rounds": 90, "same_initial_per_task": True,
        "same_projections_all_arms": True, "same_audit_ids_all_arms": True, "parent_inheritance_matches": 81,
        "complete_history_reference_rounds": 90, "terminal_rows_scored": 0,
        "actual_model_calls": 0, "pretrain_exchange_contract_checks": 30, "scope": "A_SIMULATED"})
    print(json.dumps({k: {"primary": v["public_final"][KEY[k[0]]], "train": v["training_rounds"],
          "promote": v["promotion_rounds"]} for k,v in summaries.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    main(parser.parse_args().root)
