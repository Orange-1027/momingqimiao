"""Verify R15 forward ledgers and compare the independent policy arms."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("R0", "Q4", "Q27")


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def artifact(path):
    return ROOT / Path(path)


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def pooled(metric, observations):
    if metric == "rmse":
        count = sum(x["n"] for x in observations)
        return math.sqrt(sum(row["n"] * row["rmse"] ** 2 for row in observations) / count)
    cm = [[sum(row["confusion_matrix"][i][j] for row in observations) for j in range(6)]
          for i in range(6)]
    total = 0.0
    for i in range(6):
        denominator = sum(cm[i]) + sum(line[i] for line in cm)
        total += 2 * cm[i][i] / denominator if denominator else 0.0
    return total / 6


def inspect_arm(root):
    protocol_path, result_path = root / "protocol.json", root / "result.json"
    if not result_path.is_file():
        return {"status": "PENDING", "failure": load(root / "failure.json") if
                (root / "failure.json").is_file() else None}
    protocol, result = load(protocol_path), load(result_path)
    initial = protocol["initial"]["sha256"]
    active, rollback_parent = initial, None
    checks, dependencies, releases, receipts, explored = [], [], {}, [], []
    forward, static = [], []
    count = Counter()
    expected_feedback = []

    def check(name, predicate):
        if not predicate:
            checks.append(name)

    check("protocol_digest", sha(protocol_path) == result["protocol_sha256"])
    check("parent_artifact", sha(artifact(protocol["initial"]["artifact_path"])) == initial)
    audit = load(root / "source-audit.json")
    locked = set(audit["locked_units"])
    check("no_locked_units_opened", all(x["unit_id"] not in locked for phase in ("startup", "load", "recovery")
                                       for x in audit[phase] if x["opened"] or x["parsed_label"]))
    startup_io = [row for row in audit["startup"] if row["opened"]]
    check("no_startup_event_data_opens", all(row["operation"] == "open_init_fit" for row in startup_io))
    for path in sorted((root / "releases").glob("*.json")):
        entry = load(path)
        check(f"seal_before_release:{path.stem}", entry["sealed_ns"] <= entry["monotonic_ns"])
        for key in ("seal", "static_seal"):
            seal = entry[key]
            sealed_file = artifact(seal["path"])
            payload = load(sealed_file)
            check(f"{key}:{path.stem}", sha(sealed_file) == seal["file_sha256"]
                  and entry["event"] == payload["event_id"] and payload["label_available"] is False
                  and payload["model_sha256"] == seal["model_sha256"])
        check(f"static_parent:{path.stem}", entry["static_seal"]["model_sha256"] == initial)
        releases[entry["event"]] = entry

    for index, recorded in enumerate(result["outcomes"], 1):
        directory = root / f"event-{index:02d}"
        paths = {name: directory / f"{name}.json" for name in
                 ("read-history", "diagnosis", "request", "dispatch", "response", "proposal",
                  "permit", "training", "evaluation", "decision", "feedback", "rollback")}
        records = {name: load(path) for name, path in paths.items() if path.is_file()}
        event = recorded["event"]
        release = releases[event]
        entry, diagnosis, decision, feedback = (records[key] for key in
                                                 ("read-history", "diagnosis", "decision", "feedback"))
        check(f"registered_event:{event}", event == protocol["events"][index - 1]["event_id"])
        check(f"history_identity:{event}", entry["prior_outcomes"] == expected_feedback)
        check(f"feedback_links:{event}", feedback["decision_sha256"] == sha(paths["decision"])
              and all(feedback.get(k) == v for k, v in recorded.items()))
        check(f"read_parent:{event}", entry["parent"]["sha256"] == active
              and decision["scored_parent"]["sha256"] == active and release["seal"]["model_sha256"] == active)
        check(f"release_before_history:{event}", release["monotonic_ns"] <= entry["monotonic_ns"]
              and not entry["current_fit_allowed"]
              and all(releases[key]["order"] < index for key in entry["available_releases"]))
        ordered = [records[k]["monotonic_ns"] for k in paths if k != "rollback" and k in records]
        check(f"stage_order:{event}", ordered == sorted(ordered))
        check(f"diagnosis_input:{event}", diagnosis["history_sha256"] == sha(paths["read-history"]))
        forward.append(diagnosis["score"])
        static.append(diagnosis["static"])
        for old in entry["prior_outcomes"]:
            check(f"earlier_commit:{event}:{old['id']}",
                  old["monotonic_ns"] <= entry["monotonic_ns"]
                  and sha(artifact(old["path"])) == old["sha256"])
        if "proposal" in records:
            proposal = records["proposal"]
            check(f"proposal_history:{event}", proposal["history_sha256"] == sha(paths["read-history"])
                  and proposal["valid"])
            referenced_history = set(proposal["evidence_ids"]) - {"current"}
            check(f"proposal_refs:{event}", referenced_history <= {x["id"] for x in expected_feedback})
            for old in sorted(referenced_history):
                dependencies.append({"from": old, "to": recorded["id"], "authority": proposal["authority"]})
            count["proposals"] += 1
            if proposal["fallback"]:
                count[f"fallback:{proposal['fallback']}"] += 1
            if proposal["authority"] in ("Q4", "Q27"):
                count["valid_qwen_proposals"] += 1
                if proposal["proposal"]["decision"] == "WAIT":
                    count["qwen_waits"] += 1
        if "dispatch" in records:
            count["gateway_dispatches"] += 1
            receipt = records.get("response", {})
            usage = receipt.get("usage", {})
            count["gateway_receipts"] += bool(receipt.get("ok"))
            count["gateway_http_attempts"] += receipt.get("http_attempts") or 0
            count["gateway_known_tokens"] += usage.get("total_tokens") or 0
            count["gateway_input_tokens"] += usage.get("input_tokens") or 0
            count["gateway_output_tokens"] += usage.get("output_tokens") or 0
            count["gateway_wall_seconds"] += receipt.get("wall_seconds") or 0
            requested = json.loads(records["request"]["messages"][1]["content"])
            limit = protocol["configuration"]
            check(f"prompt_frontier:{event}", requested["current"]["n"] == release["seal"]["n_samples"]
                  and all(row["id"] in {x["id"] for x in expected_feedback} for row in requested["prior"])
                  and records["request"]["estimate"] <= limit["max_input_estimate"])
            check(f"token_budget_receipt:{event}", (usage.get("input_tokens") or 0) <= limit["max_rendered_input"]
                  and (usage.get("output_tokens") or 0) <= limit["max_output"])
            if "permit" in records:
                check(f"proposal_adoption:{event}", proposal["authority"] == "RULE_FALLBACK"
                      or proposal["proposal"] == receipt.get("proposal"))
            receipts.append({"event": event, "model": receipt.get("model"), "ok": receipt.get("ok"),
                             "usage": usage, "wall_seconds": receipt.get("wall_seconds"),
                             "fallback": records["proposal"]["fallback"],
                             "response_sha256": sha(paths["response"]) if receipt else None})
        if "rollback" in records:
            rollback = records["rollback"]
            check(f"rollback_lineage:{event}", rollback["from_sha"] == active
                  and rollback["to_sha"] == rollback_parent and rollback["effective_from"] == index + 1)
            active, rollback_parent = rollback_parent, None
            count["rollbacks"] += 1
        if recorded["complete"]:
            permit, train, evaluation = (records[key] for key in ("permit", "training", "evaluation"))
            row = train["model"]
            check(f"fit_frontier:{event}", permit["heldout"] == event and bool(permit["fit_event_ids"])
                  and set(permit["fit_event_ids"]) <= set(entry["available_releases"])
                  and all(releases[key]["role"] == "dev_stream" and releases[key]["fit_from"] <= index
                          for key in permit["fit_event_ids"]))
            check(f"training_lineage:{event}", row["digests"]["parent_sha256"] == active
                  and sha(artifact(row["artifact_path"])) == row["sha256"]
                  and permit["parent"]["sha256"] == active and feedback["candidate_sha256"] == row["sha256"])
            check(f"evaluation_digest:{event}", feedback["evaluation_sha256"] == sha(paths["evaluation"])
                  and evaluation["passed"] == all(evaluation["checks"].values()))
            if protocol["task"] != "A":
                fit_ids = set(train["detail"]["fit_ids"])
                forbidden = set(load(artifact(release["seal"]["path"]))["sample_ids"])
                for gate in protocol["historical_gates"]:
                    forbidden.update(load(artifact(releases[gate["event_id"]]["seal"]["path"]))["sample_ids"])
                allowed = set()
                for fit_key in permit["fit_event_ids"]:
                    allowed.update(load(artifact(releases[fit_key]["seal"]["path"]))["sample_ids"])
                if protocol["task"] == "B":
                    good = all(key.startswith(("xjtu_Bearing1_1_", "xjtu_Bearing1_2_"))
                               for key in fit_ids - allowed)
                else:
                    good = all(key.startswith("fd001_train_u") and 1 <= int(key.split("_")[2][1:]) <= 60
                               for key in fit_ids - allowed)
                check(f"fit_rows:{event}", not fit_ids & forbidden and good)
                check(f"fixed_step_cost:{event}", train["detail"]["final_steps"] - train["detail"]["initial_steps"]
                      == protocol["settings"]["steps"] and len(fit_ids) == protocol["settings"]["steps"] * train["detail"]["batch"])
            is_shadow = permit.get("action") == "REQUEST_SHADOW"
            count["shadows" if is_shadow else "candidates"] += 1
            count["iterations"] += 1
            count["qwen_iterations"] += records["proposal"]["authority"] in ("Q4", "Q27")
            check(f"shadow_isolation:{event}", not is_shadow or decision["decision"] in ("REJECT", "RETAIN"))
            if decision["decision"] == "PROMOTE":
                check(f"successful_gate:{event}", evaluation["passed"] and decision["effective_from"] == index + 1)
                rollback_parent, active = active, row["sha256"]
                count["promotions"] += 1
            explored.append({"event": event, "domain": feedback["domain"], "arm": protocol["arm"],
                             "authority": records["proposal"]["authority"], "action": permit.get("action"),
                             "recipe": permit["preset"], "heldout_delta": feedback["delta"],
                             "wall_seconds": train["wall_seconds"], "gate": evaluation["checks"],
                             "slices": {name: [v[result["metric"]] for v in pair]
                                        for name, pair in evaluation["scores"]["gates"].items()},
                             "short": [v.get("stages", {}).get("short") for v in evaluation["scores"]["current"]],
                             "decision": decision["decision"]})
        check(f"next_parent:{event}", decision["selected"]["sha256"] == active)
        expected_feedback.append({"id": feedback["id"], "path": str(paths["feedback"]),
                                  "sha256": sha(paths["feedback"]), "monotonic_ns": feedback["monotonic_ns"]})
        # Runner and verifier may receive different relative/absolute spellings.
        if index < len(result["outcomes"]):
            next_entry = load(root / f"event-{index+1:02d}" / "read-history.json")
            original = next_entry["prior_outcomes"][-1]["path"]
            check(f"feedback_path:{event}", artifact(original).resolve() == paths["feedback"].resolve())
            expected_feedback[-1]["path"] = original

    used, limits = result["budget"]["used"], result["budget"]["limits"]
    check("counted_budgets", count["gateway_dispatches"] == used["qwen_calls"]
          and count["candidates"] == used["candidates"] and count["shadows"] == used["shadows"]
          and all(used[key] <= limits[key] for key in ("qwen_calls", "qwen_tokens", "candidates", "shadows")))
    check("resource_budgets", result["wall_seconds"] <= limits["wall_seconds"]
          and count["promotions"] <= protocol["configuration"]["max_promotions_per_arm"]
          and count["rollbacks"] <= protocol["configuration"]["max_rollbacks_per_arm"])
    check("final_counts", count["iterations"] == result["iterations"]
          and count["promotions"] == result["promotions"] and count["rollbacks"] == result["rollbacks"]
          and len(result["outcomes"]) == result["events"] and active == result["final_checkpoint"]["sha256"])
    metric = result["metric"]
    final, baseline = result["forward"]["overall"][metric], result["static"]["overall"][metric]
    for key, observed, observations in (("forward", final, forward), ("static", baseline, static)):
        check("pooled_" + key, math.isclose(pooled(metric, observations), observed, rel_tol=1e-10, abs_tol=1e-10))
    return {"status": "FAIL" if checks else result["status"], "verification_errors": checks,
            "task": result["task"], "arm": result["arm"], "metric": metric,
            "audit_startup_init_fit_records": len(startup_io),
            "initial": initial, "events": result["events"], "forward": final, "static": baseline,
            "forward_metrics": result["forward"], "static_metrics": result["static"],
            "wall_seconds": result["wall_seconds"], "cpu_seconds": result["cpu_seconds"],
            "counts": dict(count), "receipts": receipts, "experiments": explored,
            "causal_dependencies": dependencies, "data_frontier": list(releases),
            "release_identity": {event: {key: row[key] for key in
                                          ("role", "order", "fit_from", "label_sha256", "source_sha256")}
                                 for event, row in releases.items()},
            "checkpoint": result["final_checkpoint"]["sha256"],
            "swanlab": result["swanlab"], "result_sha256": sha(result_path)}


def inspect_targeted(root):
    result_path = root / "result.json"
    result = load(result_path)
    protocol = load(root / "protocol.json")
    if result["status"] != "COMPLETED_SHADOW":
        return result
    names = ("history-read", "plan/request", "plan/response", "permit", "training", "evaluation",
             "feedback", "follow-up/request", "follow-up/response", "decision")
    records = {name: load(root / f"{name}.json") for name in names}
    history, permit = records["history-read"], records["permit"]
    parent, train = protocol["initial"]["sha256"], records["training"]["model"]
    next_context = json.loads(records["follow-up/request"]["messages"][1]["content"])
    before = load(root / "releases" / f"{history['heldout']}.json")
    used, limits = result["budget"]["used"], result["budget"]["limits"]
    timestamps = [records[key]["monotonic_ns"] for key in names]
    checks = {
        "ordered": timestamps == sorted(timestamps),
        "verified_prior": history["archive_sha256"] == protocol["source_history_sha256"] == sha(
            root.parents[2] / "paired" / protocol["task"] / "R0" / "result.json"),
        "fit_frontier": all(load(root / "releases" / f"{event}.json")["order"] < before["order"]
                            for event in permit["fit_events"]),
        "genuine_gateway": all(records[key]["ok"] and records[key]["http_attempts"] > 0
                               for key in ("plan/response", "follow-up/response")),
        "proposal_executed": records["plan/response"]["proposal"]["preset_id"] == permit["preset_id"],
        "candidate_lineage": train["digests"]["parent_sha256"] == parent == permit["parent"]["sha256"]
        and sha(artifact(train["artifact_path"])) == train["sha256"],
        "shadow_isolation": permit["promotion_allowed"] is False
        and records["evaluation"]["deployment_allowed"] is False
        and records["decision"]["selected_checkpoint"] == parent and result["promotion_count"] == 0,
        "evaluation_digest": records["feedback"]["evaluation_sha256"] == result["evaluation_sha256"]
        == sha(root / "evaluation.json"),
        "later_feedback_consumed": result["feedback_used_in_later_gateway_decision"] and all(
            records["feedback"][key] == value for key, value in next_context["prior"].items())
        and "shadow-result" in records["follow-up/response"]["proposal"]["evidence_ids"],
        "budget": all(used[key] <= limits[key] for key in ("qwen_calls", "qwen_tokens", "shadows", "candidates"))
        and result["wall_seconds"] <= limits["wall_seconds"],
    }
    return {**result, "verified": all(checks.values()), "checks": checks,
            "feedback": records["feedback"], "receipts": [records[key]["usage"] for key in
                                                           ("plan/response", "follow-up/response")]}


def gateway_ledger(root):
    records = []
    configs = load(ROOT / "configs/experiments/r15_multitask.json")["arms"]
    for study in ("forward", "paired", "continuity", "targeted-shadow"):
        base = root / study
        if study == "targeted-shadow":
            attempts = sorted(base.glob("*/*/*/request.json"))
        else:
            attempts = sorted(base.glob("*/*/event-*/dispatch.json"))
        for attempted in attempts:
            arm_root = attempted.parent.parent
            receipt = attempted.with_name("response.json")
            raw = load(receipt) if receipt.is_file() else {}
            usage = raw.get("usage") or {}
            dispatch = load(attempted)
            records.append({"study": study, "task": arm_root.parent.name, "arm": arm_root.name,
                            "at": dispatch["at"], "model": raw.get("model") or configs[arm_root.name],
                            "http_attempts": raw.get("http_attempts"), "ok": raw.get("ok"),
                            "usage": usage, "error": raw.get("error_code"),
                            "missing_billing": not usage.get("total_tokens"),
                            "reserved_bound": dispatch.get("max_charge_tokens") or dispatch.get("token_reservation"),
                            "wall_seconds": raw.get("wall_seconds"),
                            "relative_attempt": attempted.relative_to(root).as_posix(),
                            "response_sha256": sha(receipt) if raw else None})
    return {"dispatches": len(records), "successful": sum(row["ok"] is True for row in records),
            "known_tokens": sum(row["usage"].get("total_tokens") or 0 for row in records),
            "unknown_billing": sum(row["missing_billing"] for row in records),
            "records": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = {task: {arm: inspect_arm(args.root / task / arm) for arm in ARMS} for task in "BCA"}
    for arms in tasks.values():
        rule = arms["R0"]
        for arm in arms.values():
            if arm["status"] == rule["status"] == "COMPLETE":
                direction = 1 if arm["metric"] != "rmse" else -1
                arm["benefit_vs_rule"] = direction * (arm["forward"] - rule["forward"])
                arm["benefit_vs_static"] = direction * (arm["forward"] - arm["static"])
                arm["paired_frontier"] = (arm["initial"] == rule["initial"]
                                          and arm["release_identity"] == rule["release_identity"])
    targeted = {f"{path.parent.parent.name}/{path.parent.name}": inspect_targeted(path.parent)
                for path in sorted((args.root.parent / "targeted-shadow").glob("*/*/result.json"))}
    continuity_root = args.root.parent / "continuity" / "C"
    continuity = {arm: inspect_arm(continuity_root / arm) for arm in ("R0", "Q27")}
    save(args.out, {"evidence": "A_SIMULATED", "official_acceptance": "PENDING",
                    "tasks": tasks, "targeted_shadow": targeted, "continuity": continuity,
                    "gateway_ledger": gateway_ledger(args.root.parent)})
    return int(any(arm["status"] == "FAIL" for arms in tasks.values() for arm in arms.values()))


if __name__ == "__main__":
    raise SystemExit(main())
