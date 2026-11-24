"""Review P0 samples and build evidence-bound feedback demonstrations."""
from collections import Counter, defaultdict
import re

from build import METRICS, PROTOCOL, canonical, digest, lines, load, numeric, real_hash, sha, source_ref, write, get_hash
from studies import studies

SYSTEM = "你负责复核本地工业实验。依据所给阶段的实测证据，区分候选、风险门控和已生效模型。"
FIXED_FACTS = {
    12: "固定六类 Macro-F1 使用预注册的六类、宏平均及 zero_division=0。缺类使该类召回不可判，风险门控应保留支持不足状态。",
    14: "回归使用相同投影上的 RMSE，正的签名误差（预测值减真实值）表示高估。高估率和正误差分位数需要明确分母。",
    23: "两版协议的 FIT 和验证成员按各自冻结清单解释。R20 高利用率与官方节奏对照各自固定数据释放，分数随投影口径变化。",
    52: "任务、父检查点和验证投影用于配对实验。原始样本成员、设备或批次和继承链决定独立性，验证散列和父检查点组合数量仅用于去重。",
    58: "R20 由冻结投影决定 FIT 的释放轮次。验证用于评分和选择，变换拟合使用已授权 FIT。",
    71: "对齐父检查点及优化器、合法 FIT 和验证投影、可用机制和预算。候选散列、门控资格和在役产物分别核对。",
}


def example(key, category, disposition, packet, answer, refs, **metadata):
    return {"id": key, "category": category, "disposition": disposition, "refs": refs, **metadata,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": canonical(packet)},
                         {"role": "assistant", "content": answer}]}


def dispositions(row):
    text = row["messages"][-1]["content"]
    category = row["dataset"]
    subtype = row["sample_type"]
    extra = row.get("extra") or {}
    flags = list(extra.get("overlap_flags") or row.get("overlap_flags") or [])
    if extra.get("overlap_hit") or any("overlap" in str(flag) for flag in flags):
        return "quarantined", "P0_declared_eval_overlap"
    if extra.get("known_defect") or subtype == "negative_correction":
        return "eval_only", "known_diagnosis_or_decision_error"
    if category == "industrial_facts":
        return "needs_revision", "verify_protocol_and_factual_scope"
    if "unlinked" in subtype or "unexecuted" in subtype:
        return "needs_revision", "executed_action_unverified"
    if subtype in ("legal_wait", "legal_stop_after_rejection", "legal_stop_with_counterfactual"):
        return "eval_only", "legal_stop_is_not_evidence_of_optimal_stop"
    if subtype in ("revision_gate_rejected", "qualified_below_target"):
        return "eval_only", "outcome_or_risk_requires_corrected_target"
    if not text.strip():
        return "quarantined", "empty_answer"
    return "needs_revision", "raw_answer_needs_fact_by_fact_review"


def released_groups(frozen, task, number):
    rounds = frozen[task]["profiles"]["high_utilization"]["rounds"]
    return sorted({group for prior in rounds[:number] for group in prior["new_fit_groups"]})


def eval_source(item, historical):
    raw = (item.get("provenance") or {}).get("record_path") or item.get("record_ref") or ""
    relative = re.split(r"[/\\]experiments[/\\]", raw, maxsplit=1, flags=re.IGNORECASE)[-1].replace("\\", "/")
    actual = historical / relative
    known_replay = relative.lower().startswith("r31-p2-grounded/") and actual.name == "result.json"
    if (not actual.resolve().is_relative_to(historical.resolve())
            or not (actual.name.startswith("round-") or known_replay)
            or not actual.is_file() or digest(actual) != item.get("sha256")):
        return None
    return actual


def eval_keys(records, rounds, events, frozen, historical):
    held = {"refs": set(), "digests": set(), "parents": set(), "val": set(), "fit": set(), "groups": set()}
    round_by_digest = {record[-1]: record for record in rounds.values()}
    for item in records:
        path = source_ref((item.get("provenance") or {}).get("record_path") or item.get("record_ref"))
        held["refs"].add(path)
        if item.get("sha256"):
            held["digests"].add(item["sha256"])
        supported = rounds.get(path)
        if supported is None:
            source = eval_source(item, historical)
            if source and source.name == "result.json":
                replay = load(source)
                anchor = (replay.get("anchor_source") or {}).get("sha256")
                supported = round_by_digest.get(anchor)
                if anchor:
                    held["digests"].add(anchor)
        if supported is not None:
            _, proof, task, parent, _ = supported
            held["parents"].add((task, parent))
            held["val"].add((task, get_hash(proof.get("validation_file_sha256"))))
            held["fit"].add((task, get_hash(proof.get("train_file_sha256"))))
            held["groups"].update((task, group) for group in proof["validation_groups"])
            held["groups"].update((task, group) for group in released_groups(frozen, task, proof["round"]))
    # Descendant or ancestor with any known checkpoint connection shares the inheritance group.
    adjacency = defaultdict(set)
    for e in events:
        if real_hash(e["parent_sha"]) and real_hash(e["checkpoint_sha"]):
            a, b = (e["task"], e["parent_sha"]), (e["task"], e["checkpoint_sha"])
            adjacency[a].add(b)
            adjacency[b].add(a)
    queue = list(held["parents"])
    while queue:
        for relative in adjacency[queue.pop()] - held["parents"]:
            held["parents"].add(relative)
            queue.append(relative)
    return held


def overlaps(task, parent, fit, val, groups, refs, digests, held):
    checks = [
        ("record", bool(set(refs) & held["refs"] or set(digests) & held["digests"])),
        ("inheritance", (task, parent) in held["parents"]),
        ("validation_projection", (task, get_hash(val)) in held["val"]),
        ("fit_projection", (task, get_hash(fit)) in held["fit"]),
        ("source_groups", any((task, group) in held["groups"] for group in groups)),
    ]
    return [key for key, condition in checks if condition]


def training_receipt_samples(events, held):
    seen = set()
    for e in events:
        task = e["task"]
        metric = METRICS.get(task)
        if (not metric or not e["artifact_verified_ref"] or e["metric_variants"] != 1 or e["config_variants"] != 1
                or not real_hash(e["validation_sha"]) or not real_hash(e["parent_sha"])
                or not real_hash(e["fit_sha"])):
            continue
        before = numeric(e["before"], metric)
        after = numeric(e["candidate"], metric)
        if before is None or after is None or before == after:
            continue
        config = e["configuration"]
        mechanism = config.get("recipe") or config.get("sampling") or config.get("overestimate_weight")
        primary_gain = (after - before) if task == "A" else (before - after)
        secondary = "accuracy" if task == "A" else "mae"
        secondary_before, secondary_after = numeric(e["before"], secondary), numeric(e["candidate"], secondary)
        tradeoff = secondary_before is not None and secondary_after is not None and (
            (secondary_after - secondary_before if task == "A" else secondary_before - secondary_after) * primary_gain < 0)
        if not (mechanism or tradeoff):
            continue
        signature = (task, e["parent_sha"], e["validation_sha"], mechanism, tradeoff, primary_gain > 0)
        if signature in seen:
            continue
        seen.add(signature)
        flags = overlaps(task, e["parent_sha"], e["fit_sha"], e["validation_sha"], [],
                         [e["source"]], [e["source_sha256"]], held)
        packet = {"阶段": "训练已完成，公开验证记录复核", "任务": task, "FIT行数": e["train_rows"],
                  "验证行数": e["validation_rows"], "实际配置": config, "训练前": e["before"],
                  "候选结果": e["candidate"], "问题": "解释主指标变化、指标权衡及对实际部署可下的结论。"}
        direction = "改善" if primary_gain > 0 else "变差"
        answer = f"同一训练器验证记录中 {metric} 从 {before:.6g} 变为 {after:.6g}，主指标{direction}。"
        if tradeoff:
            answer += f" {secondary} 的变化方向与主指标相反，需要核对分层风险。"
        answer += "此记录覆盖候选检查点；完整在役预测器、晋升和训练前推理需其他证据。"
        yield example("demo:" + e["event_id"], "reconstructed_trainer_feedback",
                      "quarantined" if flags else "eval_only", packet, answer,
                      [e["source"], e["artifact_verified_ref"]], task=task, event_ids=[e["event_id"]],
                      state=[task, e["parent_sha"], e["validation_sha"]], flags=flags,
                      analyst="posthoc_reconstruction", protocol="unknown_without_release_receipt")


def round_samples(rounds, events, held, frozen):
    identity = defaultdict(list)
    for e in events:
        identity[(e["task"], e["parent_sha"], e["checkpoint_sha"], e["validation_sha"])].append(e)
    seen = set()
    for ref, (row, proof, task, parent, record_sha) in sorted(rounds.items()):
        experiment = row.get("r31_experiment") or {}
        stages = (experiment.get("sequence") or {}).get("stages", [])
        host_slot = experiment.get("host_scored_slot")
        if not (row.get("completed") and stages and host_slot and row.get("candidate_artifact_id")):
            continue
        selected = row.get("selected_metrics") or {}
        prior, candidate, deployed = (numeric(row.get("local_public_parent") or {}, METRICS[task]),
                                       numeric(row.get("local_public_candidate") or {}, METRICS[task]),
                                       numeric(selected, METRICS[task]))
        if None in (prior, candidate, deployed) or row.get("promoted") is None:
            continue
        choices = [c for c in experiment.get("candidates", []) if c.get("slot") == host_slot]
        if len(choices) != 1:
            continue
        choice = choices[0]
        spec = choice.get("spec") or {}
        sig = (task, parent, proof["valid_id_sha256"], spec.get("family"), spec.get("sampling"),
               spec.get("epochs"), spec.get("learning_rate"), row["promoted"])
        if sig in seen:
            continue
        seen.add(sig)
        flags = overlaps(task, parent, proof.get("train_file_sha256"), proof.get("validation_file_sha256"),
                         proof["validation_groups"] + released_groups(frozen, task, proof["round"]),
                         [ref], [record_sha], held)
        checkpoint = get_hash(((choice.get("component") or {}).get("main") or {}).get("sha256"))
        if not checkpoint and row["promoted"]:
            checkpoint = get_hash(selected.get("checkpoint_sha256"))
        matched = identity.get((task, parent, checkpoint, get_hash(proof.get("validation_file_sha256"))), [])
        ids = [matched[0]["event_id"]] if len(matched) == 1 else []
        staged = next((s for s in stages if s.get("stage") == host_slot), {})
        origin = (staged.get("planning") or {}).get("origin")
        kind = "deterministic_rule_feedback" if str(origin).startswith("deterministic") else "reconstructed_gate_feedback"
        status = "quarantined" if flags else "needs_revision"
        release = {"event": proof["round"], "fit_rows": proof["cumulative_fit_rows"],
                   "validation_rows": proof["validation_rows"], "validation_groups": proof["validation_groups"]}
        packet = {"阶段": "候选和 SDK 选中模型已评估", "任务": task, "授权投影": release,
                  "实际候选": {"family": spec.get("family"), "sampling": spec.get("sampling"),
                          "epochs": (choice.get("configuration") or {}).get("epochs"),
                          "learning_rate": (choice.get("configuration") or {}).get("learning_rate")},
                  "父分数": prior, "候选分数": candidate, "在役分数": deployed, "主指标": METRICS[task],
                  "候选本地合格": choice.get("eligible_locally"), "SDK候选晋升": row["promoted"],
                  "候选风险原因": choice.get("guard_reason"), "首轮反馈": stages[0].get("outcome"),
                  "问题": "说明验收结果及已有证据支撑的下一步。"}
        # The full first-stage review is audit evidence. Keep only bounded, validated fields in the prompt.
        feedback = packet.pop("首轮反馈")
        if isinstance(feedback, dict):
            packet["首轮反馈"] = {k: feedback[k] for k in ("eligible", "failed_checks", "expected_gain_met", "executed")
                                  if k in feedback}
        answer = (f"候选 {METRICS[task]} 为 {candidate:.6g}，父模型为 {prior:.6g}，"
                  f"实际在役为 {deployed:.6g}。")
        if row["promoted"]:
            answer += "本轮候选已晋升。继续监测受支持的风险分层，并在新授权投影复测。"
        else:
            answer += "本轮候选未晋升。复核已记录的门控和成本，再决定是否验证一个机制不同的合法替代。"
        yield example("demo:round:" + record_sha[:24], kind, status, packet, answer, [ref], task=task,
                      event_ids=ids, state=[task, parent, get_hash(proof.get("validation_file_sha256"))], flags=flags,
                      selected_candidate=checkpoint or None, original_origin=origin or "unknown",
                      analyst="posthoc_reconstruction", protocol=PROTOCOL)


def exact_answer_audit(row, linked, rounds):
    answer = row["messages"][-1]["content"]
    fingerprint = sha(answer.encode())
    found = [m for m in linked if m["response_sha"] == fingerprint]
    if len(found) != 1:
        return {"verbatim_gateway_answer": None, "executed_plan": None}
    match = found[0]
    receipt = rounds[match["round_ref"]][0]
    trial = receipt.get("r31_experiment") or {}
    stages = (trial.get("sequence") or {}).get("stages", [])
    traces = []
    for stage in stages:
        planning = stage.get("planning") or {}
        for attempt in planning.get("attempts", []):
            choices = (attempt.get("response") or {}).get("choices") or []
            content = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
            if sha(content.encode()) == fingerprint:
                traces.append({"stage": stage["stage"], "validation_error": attempt.get("validation_error"),
                               "measured": bool(stage.get("outcome"))})
    return {"verbatim_gateway_answer": True, "stage_evidence": traces,
            "executed_plan": any(t["measured"] and t["validation_error"] is None for t in traces),
            "host_scored_slot": trial.get("host_scored_slot"), "candidate_artifact": receipt.get("candidate_artifact_id"),
            "selected_artifact": receipt.get("selected_artifact_id"), "promoted": receipt.get("promoted")}


def audit_pair(row, rounds):
    refs = [source_ref(x.get("path")) for x in row["evidence_refs"][:2]]
    links = [rounds.get(ref) for ref in refs]
    if None in links:
        return {"matching_frozen_rounds": False, "identical_legal_information": None}
    (left, lp, lt, la, ls), (right, rp, rt, ra, rs) = links
    frozen = ("fit_id_sha256", "valid_id_sha256", "protocol_sha256", "round")
    ltrial, rtrial = left.get("r31_experiment") or {}, right.get("r31_experiment") or {}
    lcap, rcap = ltrial.get("capability") or {}, rtrial.get("capability") or {}
    same_state = lt == rt and la == ra and all(lp[key] == rp[key] for key in frozen)
    same_optimizer = (lcap.get("checkpoint") or {}).get("optimizer_sha256") == (
        (rcap.get("checkpoint") or {}).get("optimizer_sha256"))
    menu_keys = ("features", "registry", "unavailable", "planning")
    return {"matching_frozen_rounds": same_state, "optimizer_receipts_match": same_optimizer,
            "available_tools_match": all(lcap.get(key) == rcap.get(key) for key in menu_keys),
            "left_record_sha256": ls, "right_record_sha256": rs,
            "identical_legal_information": None, "identical_candidate_opportunity": None,
            "left_in_service": numeric(left.get("selected_metrics") or {}, METRICS[lt]),
            "right_in_service": numeric(right.get("selected_metrics") or {}, METRICS[rt]),
            "left_work_used": (ltrial.get("sequence") or {}).get("work_used"),
            "right_work_used": (rtrial.get("sequence") or {}).get("work_used")}


def rebuild(p0, output, historical, events, rounds, calls, frozen):
    source = p0 / "datasets"
    evals = lines(source / "eval/specialty_34.jsonl") + lines(source / "eval/candidates_extra.jsonl")
    held = eval_keys(evals, rounds, events, frozen, historical)
    round_call = {c["source"]: c for c in calls}
    reviewed, corrected, original_audits = [], [], []
    for file in sorted((source / "sft").glob("*.jsonl")):
        for index, row in enumerate(lines(file)):
            status, reason = dispositions(row)
            refs = row.get("evidence_refs", [])
            keys = [source_ref(r.get("path")) for r in refs]
            linked = [round_call[ref] for ref in keys if ref in round_call]
            for match in linked:
                _, proof, task, parent, record_sha = rounds[match["round_ref"]]
                grouped = overlaps(task, parent, proof.get("train_file_sha256"), proof.get("validation_file_sha256"),
                                   proof["validation_groups"] + released_groups(frozen, task, proof["round"]),
                                   [match["round_ref"]], [record_sha], held)
                if grouped:
                    status, reason = "quarantined", "eval_group:" + ",".join(grouped)
            if file.stem == "industrial_facts" and index in (1, 2, 3, 6, 10, 15, 20, 56):
                status, reason = "needs_revision", "legacy_protocol_or_target_scope_requires_correction"
            if file.stem == "industrial_facts" and index in FIXED_FACTS:
                corrected.append(example(
                    "corrected:" + row["record_id"], "corrected_method", "trainable",
                    {"阶段": "方法说明", "问题": row["messages"][-2]["content"]}, FIXED_FACTS[index], keys,
                    task=row["task"], event_ids=[], flags=[], state=None, analyst="edited_method"))
                status, reason = "needs_revision", "superseded_by_scoped_method_answer"
            answer_audit = exact_answer_audit(row, linked, rounds)
            original_audits.append(answer_audit)
            reviewed.append({"id": row["record_id"], "dataset": file.stem, "subtype": row["sample_type"],
                             "refs": keys, "disposition": status, "answer_quality": reason,
                             "source_quality": "verified_round_membership" if linked else "source_reference_only",
                             "original_call_links": linked, "answer_trace": answer_audit, "candidate": row})
    evidence = list(training_receipt_samples(events, held)) + list(round_samples(rounds, events, held, frozen))
    evidence.extend(
        example("demo:study:" + key, "historical_controlled_study", "quarantined",
                {"阶段": "归档实验已完成", "任务": task, "协议": scope, "实测证据": packet,
                 "问题": "判断证据支持的结论，设计可复测的下一步。"},
                answer, [ref], task=task, event_ids=[], flags=["independent_source_unproven"],
                state=None, analyst="posthoc_controlled_study", source_sha256=source_sha)
        for key, task, scope, ref, source_sha, packet, answer in studies(historical)
    )
    pairs = lines(source / "preference/pairs.jsonl")
    reward = lines(source / "reward/grpo_counterfactual.jsonl")
    for row in pairs:
        row["p1_disposition"] = "quarantined"
        row["p1_pair_checks"] = audit_pair(row, rounds)
        row["p1_answer_quality"] = "development_eval_overlap; repeats and identical legal input remain unverified"
    for row in reward:
        row["p1_disposition"] = "eval_only"
        row["p1_answer_quality"] = "research definition or counterfactual; no optimization admission"
    for row in evals:
        path = source_ref((row.get("provenance") or {}).get("record_path") or row.get("record_ref"))
        link = rounds.get(path)
        row["p1_use"] = "development_eval"
        row["p1_source_verified"] = bool((link and row.get("sha256") == link[-1])
                                         or eval_source(row, historical))
    for name, rows in (("sft_review", reviewed), ("expert_demonstrations", evidence + corrected),
                       ("preference_review", pairs), ("reward_review", reward), ("specialty_eval", evals)):
        write(output / (name + ".jsonl"), rows)

    # Trainable method explanations are exported separately from evidence with an unresolved split.
    write(output / "method_sft_candidate.jsonl", [{"messages": row["messages"]} for row in corrected])
    return {
        "sft_reviewed": len(reviewed), "sft_dispositions": Counter(row["disposition"] for row in reviewed),
        "sft_reason": Counter(row["answer_quality"] for row in reviewed),
        "expert_demonstrations": len(evidence),
        "expert_training_source_events": len({x for row in evidence for x in row["event_ids"]}),
        "expert_parent_projection_combos": len({tuple(row["state"]) for row in evidence if row["state"]}),
        "expert_by_task": Counter(row["task"] for row in evidence),
        "expert_by_kind": Counter(row["category"] for row in evidence),
        "expert_dispositions": Counter(row["disposition"] for row in evidence),
        "expert_flags": Counter(flag for row in evidence for flag in row["flags"]),
        "potential_sft_method_samples": len(corrected), "admitted_original_qwen": 0,
        "verbatim_gateway_answers_with_verified_round": sum(a["verbatim_gateway_answer"] is True for a in original_audits),
        "verbatim_gateway_answers_with_measured_stage": sum(a["executed_plan"] is True for a in original_audits),
        "admitted_preference_pairs": 0, "resourced_preference_pairs": len(pairs),
        "reward_rows": len(reward), "reward_training_groups": 0, "dev_eval_rows": len(evals),
        "eval_source_verified": sum(row["p1_source_verified"] for row in evals),
        "eval_inheritance_group_members": len(held["parents"]),
        "eval_source_groups": len(held["groups"]),
        "held_out_eval_rows": 0, "independent_generalization_eval_rows": 0,
    }
