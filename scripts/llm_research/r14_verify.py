"""Independently verify archived R14 evidence and fail closed on partial records."""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def clock(record):
    return datetime.fromisoformat(record["at"].replace("Z", "+00:00"))


def ordered(*records):
    return all(clock(a) < clock(b) or
               (clock(a) == clock(b) and "monotonic_ns" in a and "monotonic_ns" in b
                and a["monotonic_ns"] < b["monotonic_ns"])
               for a, b in zip(records, records[1:]))


def verify(root):
    report = {key: 0 for key in (
        "completed_iteration_count", "real_experiment_count", "real_qwen_proposal_count",
        "qwen_proposal_adopted_count", "post_experiment_decision_count",
        "future_data_leak_count", "budget_violations", "promotion_count")}
    protocol = read(root / "protocol.json")
    data = read(root / "data-qualification.json")
    audit = read(root / "source-audit.json")
    expected_releases = ["gas-mlp-dev-{:02d}".format(i) for i in range(1, 5)]
    releases = data.get("releases") or []
    eligible = False
    if releases:
        opened = {unit for unit, row in audit["per_unit"].items() if row["opens_total"]}
        allowed = {row["unit"] for row in releases} | set(data["initial_unit_sha256"])
        report["future_data_leak_count"] = len(opened - allowed | (opened & set(audit["locked_units"])))
        eligible = (
            [row["event_id"] for row in releases] == expected_releases
            and all(row["role"] == "dev_stream" and
                    datetime.fromisoformat(row["sealed_at"].replace("Z", "+00:00")) <= clock(row)
                    and sha(row["seal"]["path"]) == row["seal"]["file_sha256"]
                    for row in releases)
            and set(data["fit_sources"]) == {"init_fit", protocol["fit_event"]}
            and releases[0]["fit_from"] <= releases[-1]["order"]
            and data["overlap_count"] == 0
            and sha(root / "initial-fit.json") == data["initial_file_sha256"]
            and report["future_data_leak_count"] == 0
        )
    prior = []
    rows = []
    for directory in sorted(root.glob("iteration-*")):
        names = ("history-read", "diagnosis", "llm-request", "llm-response",
                 "proposal-validation", "experiment-config", "training-result",
                 "evaluation", "decision", "feedback")
        paths = {name: directory / (name + ".json") for name in names}
        h, d, request, response, permit, config, train, evaluation, decision, feedback = (
            read(paths[name]) for name in names)
        row = {"id": directory.name, "complete": False, "checks": {}}
        rows.append(row)
        proposal = response.get("proposal")
        real_proposal = bool(response.get("ok") and response.get("http_attempts") == 1
                             and response.get("raw_text") and isinstance(proposal, dict)
                             and response.get("model") == request.get("model"))
        report["real_qwen_proposal_count"] += real_proposal
        adopted = real_proposal and permit.get("status") == "ADOPTED"
        report["qwen_proposal_adopted_count"] += adopted
        artifact = train.get("artifact") or {}
        trained = bool(train.get("status") == "TRAINED" and artifact.get("steps", 0) > 0
                       and sha(artifact["artifact_path"]) == artifact["sha256"])
        report["real_experiment_count"] += trained
        same_tick = bool(evaluation and decision and clock(evaluation) == clock(decision)
                         and evaluation.get("monotonic_ns") == decision.get("monotonic_ns"))
        verdict = evaluation.get("verdict") or {}
        matches_gate = (decision.get("reason") == verdict.get("reason_code")
                        and decision.get("research_decision") ==
                        ("RETAIN" if verdict.get("decision") == "PASS" else "REJECT"))
        linked_evaluation = (not decision.get("evaluation_sha256")
                             or decision["evaluation_sha256"] == sha(paths["evaluation"]))
        postdecision = bool(train and evaluation and decision and ordered(train, evaluation)
                            and linked_evaluation and matches_gate
                            and (ordered(evaluation, decision) or same_tick))
        if same_tick and postdecision:
            row["evaluation_decision_order"] = "SAME_CLOCK_TICK_WITH_MATCHING_DETERMINISTIC_GATE"
        report["post_experiment_decision_count"] += postdecision
        report["promotion_count"] += decision.get("deployment_action") == "PROMOTE"
        if not all((h, d, request, response, permit, config, train, evaluation, decision, feedback)):
            continue
        messages = request["messages"]
        pack = json.loads(messages[1]["content"])
        cited = (proposal or {}).get("evidence_ids") or []
        expected = [{"id": item[0]["id"], "sha256": item[1], "record": item[0]} for item in prior]
        prior_ids = [item["id"] for item in expected]
        archive = read(Path(h["archive"]))
        archived_by_id = {item["evidence_id"]: item for item in archive["records"]}
        archived_ids = {item["evidence_id"] for item in h["archived_records"]}
        source_ids_ok = all(
            evidence_id in archived_by_id
            and archived_by_id[evidence_id]["task_key"] == "A"
            and archived_by_id[evidence_id]["gate_target_event_id"] in h["frontier"]
            and archived_by_id[evidence_id]["effective_event_id"] in h["frontier"]
            and sha(Path(archived_by_id[evidence_id]["source_path"]))
            == archived_by_id[evidence_id]["source_result_sha256"]
            for evidence_id in archived_ids
        )
        history_ok = (
            h["visible_feedback"] == expected and
            all(clock(item["record"]) < clock(h) for item in expected) and
            request["history_sha256"] == sha(paths["history-read"]) and
            request["history_read_at"] == h["at"] and
            h["archive_sha256"] == sha(h["archive"]) and
            datetime.fromisoformat(archive["generated_at"].replace("Z", "+00:00")) < clock(h) and
            source_ids_ok and
            {item["evidence_id"] for item in pack["archive"]} <= archived_ids and
            [item["id"] for item in pack["prior_iterations"]] == prior_ids and
            all(item in cited for item in prior_ids) and
            all(item in pack["evidence_ids"] for item in cited) and
            all(all(item[key] == source["record"][key] for key in item)
                for item, source in zip(pack["prior_iterations"], expected)) and
            config["preset"]["preset_id"] not in {item["record"]["preset_id"] for item in expected}
        )
        limits = decision["budget"]["limits"]
        used = decision["budget"]["used"]
        budget_ok = all(0 <= value <= limits[key] for key, value in used.items())
        if request.get("protocol_sha256") and request["protocol_sha256"] != sha(root / "protocol.json"):
            continuation_path = next((path for path in root.glob("continuation-*.json")
                                      if sha(path) == request["protocol_sha256"]), None)
            current_protocol = read(continuation_path) if continuation_path else {}
            history_ok &= (
                bool(current_protocol) and current_protocol["prior_protocol_sha256"] == sha(root / "protocol.json")
                and clock(current_protocol) < clock(h)
            )
        else:
            current_protocol = protocol
        provider = current_protocol.get("providers", {}).get(request["arm"]) or current_protocol.get("provider")
        budget_ok &= (used["candidates"] == 0 and used["shadows"] == len(prior) + 1
                      and used["qwen_calls"] == len(prior) + 1
                      and config["preset"]["epochs"] <= limits["shadow_epochs"]
                      and limits == current_protocol["budget"]["limits"]
                      and request["estimated_tokens"] <= current_protocol["evidence_cap"]
                      and response["usage"]["input_tokens"] <= current_protocol["rendered_prompt_cap"]
                      and response["usage"]["output_tokens"] <= provider["max_tokens"])
        report["budget_violations"] += not budget_ok
        parent = config["parent"]
        fit = artifact["fit_summary"]
        lineage_ok = (parent["sha256"] == data["parent"]["sha256"] == sha(parent["artifact_path"])
                      and parent["sha256"] == pack["model_sha"]
                      and parent["sha256"] == feedback["parent_sha256"]
                      and parent["sha256"] == decision["champion_before"] == decision["champion_after"]
                      and parent["sha256"] == artifact["digests"]["parent_sha256"]
                      and 0 < fit["steps_before"] < fit["steps_after"]
                      and fit["steps_after"] == artifact["digests"]["expected_steps_after"]
                      and Path(artifact["artifact_path"]).resolve().is_relative_to(directory.resolve())
                      and Path(parent["artifact_path"]).resolve() != Path(artifact["artifact_path"]).resolve())
        conditions = evaluation["verdict"]["detail"]["conditions"]
        candidate, incumbent = evaluation["candidate"], evaluation["incumbent"]
        rule = protocol["gate_rule"]
        computed = {
            "min_support": candidate["n_samples"] >= rule["min_support"],
            "class4_support": candidate["classes"]["4"]["support"] >= rule["min_support_c4"],
            "class1_support": candidate["classes"]["1"]["support"] >= rule["min_support_c1"],
            "delta_macro_f1": candidate["macro_f1_fixed6"] - incumbent["macro_f1_fixed6"]
            >= rule["min_delta_macro_f1"] - 1e-9,
            "delta_recall_class4": candidate["recall_c4"] is not None
            and incumbent["recall_c4"] is not None
            and candidate["recall_c4"] - incumbent["recall_c4"] >= rule["min_delta_class4_recall"] - 1e-9,
            "class4_precision": candidate["precision_c4"] >= rule["min_class4_precision"] - 1e-9,
            "class1_recall_drop": candidate["class1_recall"] is None or incumbent["class1_recall"] is None
            or candidate["class1_recall"] - incumbent["class1_recall"]
            >= -rule["max_class1_recall_drop"] - 1e-9,
        }
        gate_pass = all(computed.values())
        expected_calibration = fit.get("predict_calibration") or {}
        applied_calibration = evaluation.get("applied_calibration") or {}
        safety_ok = ({item["id"]: item["satisfied"] for item in conditions} == computed
                     and evaluation["gate_kind"] == "SHADOW_RESEARCH_ONLY"
                     and evaluation["gate_rule"] == protocol["gate_rule"]
                     and evaluation["gate_rule"] == pack["risk_contract"]
                     and evaluation["verdict"]["decision"] == ("PASS" if gate_pass else "REJECT")
                     and decision["authority"] == "HARNESS"
                     and decision["deployment_action"] == "KEEP"
                     and decision["research_decision"] == ("RETAIN" if gate_pass else "REJECT")
                     and applied_calibration.get("boost") == expected_calibration.get("boost")
                     and not permit["permit"]["promotion_allowed"] and not config["chance_to_promote"])
        continuation_inputs_ok = True
        if current_protocol is not protocol and continuation_path:
            inputs = root / (continuation_path.stem + "-input")
            again = read(inputs / "data-qualification.json")
            again_audit = read(inputs / "source-audit.json")
            again_opened = {unit for unit, item in again_audit["per_unit"].items() if item["opens_total"]}
            disallowed = again_opened - allowed | (again_opened & set(again_audit["locked_units"]))
            report["future_data_leak_count"] += len(disallowed)
            identity_keys = ("event_id", "source_sha256", "label_sha256")
            continuation_inputs_ok = (
                not disallowed and again["parent"]["sha256"] == data["parent"]["sha256"]
                and [[row[key] for key in identity_keys] for row in again["releases"]]
                == [[row[key] for key in identity_keys] for row in releases]
                and all(sha(row["seal"]["path"]) == row["seal"]["file_sha256"]
                        for row in again["releases"])
                and again["initial_file_sha256"] == data["initial_file_sha256"]
            )
        data_ok = (eligible and continuation_inputs_ok
                   and h["frontier"] == pack["released"] == expected_releases
                   and clock(releases[-1]) < clock(h)
                   and config["data_qualification_sha256"] == sha(root / "data-qualification.json")
                   and config["fit_event"] == protocol["fit_event"]
                   and config["evaluation_event"] == evaluation["data_frontier"] == protocol["evaluation_event"]
                   and train["fit_rows"] == data["fit_rows"] == artifact["fit_summary"]["n_fit_samples"])
        row["checks"] = {
            # Windows can give the history and its immediate diagnosis the same
            # clock tick. Both records still have to precede the actual request.
            "timeline": (
                clock(h) <= clock(d) and d["earlier_feedback"] == pack["prior_iterations"]
                and (d.get("history_sha256") is None or d["history_sha256"] == sha(paths["history-read"]))
                and ordered(d, request, response, permit, config, train, evaluation)
                and postdecision and ordered(decision, feedback)
                and (not h.get("monotonic_ns") or
                     h["monotonic_ns"] < d["monotonic_ns"] <= request["monotonic_ns"])
            ),
            "history": history_ok, "data": data_ok, "budget": budget_ok,
            "lineage": lineage_ok, "safe_gate": safety_ok,
            "actual_adoption": adopted and proposal.get("preset_id") == config["preset"]["preset_id"],
            "real_training": trained, "post_experiment_decision": postdecision,
            "feedback": feedback["evaluation_sha256"] == sha(paths["evaluation"])
            and feedback["decision_sha256"] == sha(paths["decision"])
            and feedback["id"] == directory.name
            and (directory / "iteration-summary.md").is_file(),
        }
        row["complete"] = all(row["checks"].values())
        report["completed_iteration_count"] += row["complete"]
        prior.append((feedback, sha(paths["feedback"])))
    completed = [row for row in rows if row["complete"]]
    gateway = read(root / "gateway-usage.json")
    if gateway:
        authorized = Counter()
        for grant in gateway["authorization_ledger"]:
            authorized.update(grant["max_calls"])
        called = Counter()
        tokens = 0
        for attempt in gateway["records"]:
            response_file = root / attempt["directory"] / "llm-response.json"
            recorded = read(response_file)
            report["budget_violations"] += sha(response_file) != attempt["response_sha256"]
            if attempt["scope"] == "authorized" and recorded.get("ok"):
                called[recorded["model"]] += 1
                tokens += recorded["usage"]["total_tokens"]
        report["budget_violations"] += sum(
            count > authorized[model] for model, count in called.items())
        report["budget_violations"] += (
            dict(called) != gateway["authorized_calls_by_model"]
            or tokens != gateway["all_reported_tokens"]
        )
        report["known_gateway_tokens_including_unadopted"] = tokens
        report["gateway_attempts_with_unknown_billing"] = gateway["unknown_preflight_billing"]
        report["authorized_gateway_calls_by_model"] = dict(called)
    full_chain = [row["id"] for row in completed[:3]] == ["iteration-01", "iteration-02", "iteration-03"]
    report.update(
        history_causality_verified=full_chain and all(row["checks"]["history"] for row in completed),
        verified_feedback_edges=[
            {"from": previous["id"], "to": row["id"]}
            for index, row in enumerate(completed) for previous in completed[:index]
        ],
        checkpoint_lineage_verified=bool(completed) and all(row["checks"]["lineage"] for row in completed),
        safe_gate_verified=bool(completed) and all(row["checks"]["safe_gate"] for row in completed),
        three_iteration_requirement_status=(
            "PASS" if full_chain and not report["budget_violations"]
            and not report["future_data_leak_count"] else "NOT_MET"),
        llm_incremental_utility_status="NOT_ESTABLISHED",
        official_acceptance_status="NOT_VERIFIED", iterations=rows,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    payload = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(payload, encoding="utf-8")
    print(payload, end="")
    raise SystemExit(result["three_iteration_requirement_status"] != "PASS")
