"""Verify matched results and produce scoped preference and reward evidence."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import struct
import tarfile

from run import DESIGN, p1
from dataset import digest, load

KEYS = ("parent_files", "projection", "limits", "resources", "seed", "registration_sha256")


def table(root):
    by_state = defaultdict(dict)
    records = {}
    for file in sorted((root / "industrial").glob("*/*/*/round-*.json")):
        row = load(file)
        condition = load(file.parent / "conditions.json")
        state = (row["task"], row["round"])
        arm = row["arm"]
        assert state == (condition["task"], condition["round"]) and arm == condition["arm"]
        assert row["projection"] == condition["projection"] and row["projection"]["terminal_rows_exposed_to_harness"] == 0
        group = by_state[state]
        if group:
            reference = next(iter(group.values()))[1]
            assert all(reference[k] == condition[k] for k in KEYS), (state, arm)
        if arm in ("Q0", "QK", "QL"):
            raw_rows = [load(p) for p in file.parent.glob("case-*/model-evidence/raw/*/*.json")]
            for call in row["calls"]:
                matches = [r for r in raw_rows if (r["at"], r["label"]) == (call["at"], call["label"])]
                for raw in matches:
                    req = hashlib.sha256(p1.pilot.canonical(raw["messages"]).encode()).hexdigest()
                    reply = hashlib.sha256(((raw.get("gateway_result") or {}).get("text") or "").encode()).hexdigest()
                    if req == call.get("messages_sha256") and reply == call.get("text_sha256"):
                        break
                else:
                    if call["ok"]:
                        raise ValueError(f"Missing valid gateway evidence {file}")
        group[arm] = (row, condition, file)
        outcome = row.get("r31_experiment") or {}
        sequence = outcome.get("sequence") or {}
        candidates = outcome.get("candidates") or []
        metric = "macro_f1_fixed6" if row["task"] == "A" else "rmse"
        service = row.get("selected_metrics") or {}
        risk = {k: service[k] for k in ("worst_recall", "worst_group_rmse", "severe_overestimate_rate") if k in service}
        record = {"task": row["task"], "event": row["round"], "role": ("source_holdout_development_state"
                  if row["task"] == "C" else "seen_source_development"), "arm": arm,
                  "record": file.relative_to(root).as_posix(), "record_sha256": digest(file),
                  "completed": row["completed"], "metric": metric, "in_service": service.get(metric),
                  "parent": (row.get("local_public_parent") or {}).get(metric), "risk": risk,
                  "promoted": row.get("promoted"), "work": sequence.get("work_used"), "stop": sequence.get("stop_reason"),
                  "candidates": len(candidates), "industrial_cpu_s": sum(c.get("cpu_seconds") or 0 for c in candidates),
                  "validation_errors": outcome.get("validation_errors") or [],
                  "gateway_attempts": len(row["calls"]), "gateway_success": sum(bool(c["ok"]) for c in row["calls"]),
                  "gateway_tokens": sum((c.get("usage") or {}).get("total_tokens", 0) for c in row["calls"]),
                  "gateway_latency_s": round(sum(c.get("latency_ms") or 0 for c in row["calls"])/1000, 3),
                  "retrieval_ids": row.get("r32_retrieval_ids") or [],
                  "candidate_results": [{"plan": c["spec"], "validated": c.get("status") == "validated",
                                         "eligible": c.get("eligible_locally"), "guard": c.get("guard_reason"),
                                         "cpu_s": c.get("cpu_seconds")} for c in candidates]}
        if record["work"] is not None:
            assert record["work"] <= 10 and record["candidates"] <= 2
        records[state, arm] = record
    return by_state, records


def evidence_snapshot(trial):
    paths = list(trial[2].parent.glob("case-*/work-*/sdk-*/r31-evidence.json"))
    if len(paths) != 1:
        return None
    evidence = load(paths[0])
    # Timed values are standardized to the pre-registered common wall envelope.
    evidence["capability"]["limits"].pop("remaining_wall_seconds", None)
    return p1.pilot.canonical(evidence)


def first_identity(record):
    attempt = (record.get("r31_experiment") or {}).get("candidates", [])
    if not attempt:
        return None
    candidate = attempt[0]
    main = (candidate.get("component") or {}).get("main") or {}
    return {"checkpoint": main.get("sha256"), "spec": candidate.get("spec"),
            "selection_eligible": candidate.get("eligible_locally"), "fit": candidate.get("fit_sha256"),
            "validation": candidate.get("validation_sha256")}


def comparisons(groups, records):
    preferences, rewards = [], []
    for state, arms in groups.items():
        if not {"E", "S", "X"} <= arms.keys():
            continue
        current = {a: records[state, a] for a in ("E", "S", "X")}
        if not all(row["completed"] and row["in_service"] is not None for row in current.values()):
            continue
        s_first, x_first = (first_identity(arms[a][0]) for a in ("S", "X"))
        snapshot_left, snapshot_right = (evidence_snapshot(arms[a]) for a in ("S", "X"))
        same_view = snapshot_left is not None and snapshot_left == snapshot_right
        equal_budget = current["S"]["work"] == current["X"]["work"] == 5
        sign = 1 if state[0] == "A" else -1
        pair_gain = sign * (current["S"]["in_service"] - current["X"]["in_service"])
        winner = ("S" if pair_gain > 0 else "X") if pair_gain else None
        winner_eligible = bool(winner and current[winner]["promoted"])
        if winner and s_first and x_first and same_view and equal_budget and winner_eligible:
            status = "single_execution_candidate"
        else:
            status = "no_strict_label"
        preferences.append({"task": state[0], "event": state[1], "status": status,
                            "data_role": current["S"]["role"], "winner": winner if status != "no_strict_label" else None,
                            "same_legal_view": same_view, "same_realized_work": equal_budget,
                            "same_parent_fit_validation": True, "observed_s_minus_x_gain": pair_gain,
                            "mechanism_first_s": s_first, "mechanism_first_x": x_first,
                            "single_seed": True,
                            "runs": {a: current[a] for a in ("S", "X")}})
        first_e = first_identity(arms["E"][0])
        same_first = bool(first_e and s_first and first_e == s_first and s_first["checkpoint"])
        delta = sign * (current["E"]["in_service"] - current["S"]["in_service"])
        reward = {"task": state[0], "event": state[1], "same_first_executed_candidate": same_first,
                  "stop_continue_identified": bool(same_first and current["E"]["candidates"] >= 2),
                  "incremental_in_service_gain": delta if same_first else None,
                  "incremental_work_units": current["E"]["work"] - current["S"]["work"],
                  "incremental_industrial_cpu_s": current["E"]["industrial_cpu_s"] - current["S"]["industrial_cpu_s"],
                  "runs": {a: current[a] for a in ("E", "S")},
                  "grpo_admitted": False, "same_seed_repetition_only": True}
        rewards.append(reward)
    return preferences, rewards


def adapter_audit(root):
    archive = root / "lora/sampler-adapter.tar"
    download = load(root / "lora/download.json")
    assert digest(archive) == download["sha256"] and archive.stat().st_size == download["bytes"]
    with tarfile.open(archive) as tar:
        assert set(tar.getnames()) == {"adapter_config.json", "adapter_model.safetensors",
                                       "manifest.json", "trio_manifest.json"}
        config = json.load(tar.extractfile("adapter_config.json"))
        assert config["r"] == 8
        with tar.extractfile("adapter_model.safetensors") as weights:
            length, = struct.unpack("<Q", weights.read(8))
            if length > 10 * 1024 * 1024:
                raise ValueError("Invalid safetensors header size")
            header = json.loads(weights.read(length))
            size = tar.getmember("adapter_model.safetensors").size - 8 - length
            tensors = {k: v for k,v in header.items() if k != "__metadata__"}
            ranks = config.get("rank_pattern") or {}
            cursor = 0
            for key, tensor in sorted(tensors.items(), key=lambda pair: pair[1]["data_offsets"][0]):
                prefix, separator, factor = key.rpartition(".lora_")
                matching = [rank for module, rank in ranks.items() if prefix.endswith("." + module)]
                expected = matching[0] if matching else config["r"]
                offset, end = tensor["data_offsets"]
                rank_axis = 0 if factor == "A.weight" else 1
                assert (separator and factor in ("A.weight", "B.weight") and offset == cursor
                        and offset < end <= size and tensor["shape"][rank_axis] == expected)
                cursor = end
            assert tensors and cursor == size
    return {"checkpoint_id": download["checkpoint_id"], "bytes": download["bytes"], "sha256": download["sha256"],
            "rank": 8, "tensor_count": len(tensors), "saved_uri_inference": load(root / "lora/reloaded.json")}


def specialty(root):
    path = root / "specialty"
    by_arm = {}
    for arm in ("Q0", "QK", "QL"):
        row = load(path / f"{arm}.json")
        text = row["response"].strip().removesuffix("<|im_end|>").strip()
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
        answers = json.loads(match.group(1)) if match else {r["id"]: r["observed"] for r in row["details"]}
        correct = Counter(r["ability"] for r in row["details"] if answers.get(r["id"]) == r["expected"])
        by_arm[arm] = {"strict_correct": row["correct"], "content_correct": sum(correct.values()),
                       "content_by_ability": correct, "markdown_fenced": bool(match),
                       "n": row["n"], "input_tokens": row["input_tokens"], "output_tokens": row["output_tokens"],
                       "seconds": row["elapsed_seconds"]}
    return by_arm


def run(root):
    groups, records = table(root)
    preferences, rewards = comparisons(groups, records)
    required = {(task, event, arm) for task, events in DESIGN["stages"].items()
                for event in events for arm in ("E", "X", "S", "R")}
    required |= {(task, event, arm) for task, event in (("C", 4), ("C", 7), ("A", 6))
                 for arm in ("Q0", "QK", "QL")}
    missing = [key for key in sorted(required) if key not in {(s[0], s[1], a) for s,a in records}]
    results = {"scope": "A_SIMULATED", "missing": missing, "records": list(records.values()),
               "live_failures": [r for r in records.values() if r["arm"] in ("Q0","QK","QL")
                                 and (not r["completed"] or not r["gateway_success"])],
               "adapter": adapter_audit(root),
               "specialty": specialty(root), "preference_dispositions": Counter(x["status"] for x in preferences)}
    for name, obj in (("acceptance", results), ("preference-research", preferences), ("reward-research", rewards)):
        (root / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    print(json.dumps({"completed": len(records), "missing": missing, "live_failures": results["live_failures"],
                      "specialty": results["specialty"], "preferences": results["preference_dispositions"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
