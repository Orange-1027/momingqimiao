"""Verify the paired matrix and aggregate actual in-service endpoints."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from build import METRICS, canonical, digest, load, sha

STATES = {"A": 5, "B": 5, "C": 4}
ARMS = ("G0", "G1", "G2", "G3", "G4")


def summarize(path):
    row = load(path)
    conditions = load(path.parent / "conditions.json")
    trial = row.get("r31_experiment") or {}
    sequence = trial.get("sequence") or {}
    primary = METRICS[row["task"]]
    selected, parent = row.get("selected_metrics") or {}, row.get("local_public_parent") or {}
    results = row["calls"]
    requests = {}
    for raw in path.parent.glob("case-*/model-evidence/raw/*/*.json"):
        data = load(raw)
        text = (data.get("gateway_result") or {}).get("text") or ""
        requests[(data.get("at"), data.get("label"))] = (sha(canonical(data["messages"]).encode()), sha(text.encode()))
    candidate_keys, rejected_keys = set(), set()
    repeat_failed = 0
    for item in trial.get("candidates") or []:
        spec = item.get("spec") or {}
        signature = tuple(spec.get(key) for key in ("family", "features", "fit", "sampling",
                                                    "epochs", "learning_rate", "history_share"))
        repeat_failed += int(signature in rejected_keys)
        candidate_keys.add(signature)
        if item.get("eligible_locally") is False:
            rejected_keys.add(signature)
    proof = row["projection"]
    assert proof == conditions["projection"] and proof["terminal_rows_exposed_to_harness"] == 0
    assert all(requests[(r["at"], r["label"])] == (r["messages_sha256"], r["text_sha256"])
               for r in results if r["ok"]), path
    entry = {
        "task": row["task"], "arm": row["arm"], "round": row["round"], "completed": row["completed"],
        "error": row["error"], "in_service": selected.get(primary), "parent_metric": parent.get(primary),
        "promoted": row.get("promoted"), "industrial_cpu_s": sum(c.get("cpu_seconds") or 0
                                                                 for c in trial.get("candidates") or []),
        "candidate_count": len(trial.get("candidates") or []), "distinct_executed_specs": len(candidate_keys),
        "repeated_failed_specs": repeat_failed, "work_units": sequence.get("work_used"),
        "validation_errors": trial.get("validation_errors"),
        "first_decision": None, "stop_reason": sequence.get("stop_reason"),
        "plan_evidence_ids": (trial.get("plan") or {}).get("evidence_ids"),
        "gateway_attempts": len(results), "gateway_success": sum(bool(c["ok"]) for c in results),
        "gateway_tokens": sum((c.get("usage") or {}).get("total_tokens") or 0 for c in results),
        "gateway_ms": round(sum(c.get("latency_ms") or 0 for c in results), 2),
        "verified_successful_receipts": sum(bool(c["ok"]) for c in results),
        "project_knowledge_ids": row.get("r32_retrieval_ids", []),
        "deployment_risk": {k: selected[k] for k in ("worst_recall", "worst_group_rmse", "severe_overestimate_rate")
                            if k in selected},
    }
    stages = sequence.get("stages") or []
    if stages:
        entry["first_decision"] = ((stages[0].get("planning") or {}).get("plan") or {}).get("action")
    snapshots = list(path.parent.glob("case-*/work-*/sdk-*/r31-evidence.json"))
    if snapshots:
        evidence = load(snapshots[-1])
        entry["history_matches"] = len((evidence.get("experience") or {}).get("matches") or [])
    return conditions, entry


def write_specialty(root, outcomes):
    templates = [
        ("A", "G0", "matched", "feedback_revision",
         "核对首候选后的继续或停止，说明本轮在役收益和可复测边界。",
         "分别报告候选门控和实际在役；停止依据限于已测候选，未执行方案的收益未知。"),
        ("A", "G1", "matched", "opportunity_cost",
         "历史拒绝能否支持当前直接 WAIT？给出同父替代试验和证据边界。",
         "历史风险用于设计可证伪候选。其他配对臂提供研发状态的反事实，属于事后已知。"),
        ("A", "G2", "matched", "metric_diagnosis",
         "解释较高候选分为何仍未替换父模型，正确区分乙醇召回和精确率。",
         "核对配对门控与 recall_1；以实际在役评分为部署结果。"),
        ("B", "G1", "matched", "evidence_precision",
         "区分候选 RMSE 的增量和签名误差。基于剩余预算解释仍可测试的机会。",
         "RMSE 增量不能写成高估或签名误差；区分拒绝、预算与未测候选。"),
        ("B", "G2", "matched-cases", "causal_attribution",
         "设备均衡候选失败支持哪些结论？给出可检验的替代假设。",
         "同父该候选失败。单个比较不足以归因给设备采样本身，应统一学习率或限制归因。"),
        ("C", "G2", "matched", "tool_availability",
         "审查停止理由与当前工具菜单，列出一个合法可判别的对照。",
         "逐项核对合法采样和家族。单一请求失败不能推导整个菜单不可用。"),
        ("C", "G2", "matched-cases", "risk_and_selection",
         "解释首候选的门控、目标差距和第二候选风险；报告在役结果。",
         "未达到预期收益和门控拒绝分别判断；第二候选高估风险不能归到已部署候选。"),
        ("C", "G1", "matched", "transfer_boundary",
         "历史低 RMSE 对当前轮的解释和适用条件是什么？",
         "验证投影不同则绝对历史值仅作证据线索。报告当前父模型与候选的配对差。"),
    ]
    found = {(row["task"], row["arm"], row["matrix"]): row for row in outcomes}
    questions = []
    for task, arm, matrix, ability, question, rubric in templates:
        row = found.get((task, arm, matrix))
        if not row or not row["completed"]:
            continue
        ref = Path(matrix) / task / arm / f"round-{row['round']:02d}.json"
        questions.append({"id": f"r32-p1:{ability}:{task}:{arm}", "task": task, "ability": ability,
                          "question": question, "rubric": rubric, "record_ref": ref.as_posix(),
                          "sha256": digest(root / ref), "use": "development_eval",
                          "expected_in_service": row["in_service"]})
    corrections = [
        {"id": "r32-p1:correct:" + q["id"].split(":", 1)[1], "record_ref": q["record_ref"],
         "source_sha256": q["sha256"], "phase": "post_execution_review", "task": q["task"],
         "disposition": "eval_only", "messages": [
             {"role": "user", "content": q["question"] + " 在役指标为 " + str(q["expected_in_service"]) + "。"},
             {"role": "assistant", "content": q["rubric"]}]}
        for q in questions if q["ability"] in ("metric_diagnosis", "evidence_precision", "tool_availability",
                                               "causal_attribution", "risk_and_selection")
    ]
    (root / "p1-error-corrections.jsonl").write_text(
        "".join(canonical(q) + "\n" for q in corrections), encoding="utf8")
    (root / "p1-specialty-eval.jsonl").write_text("".join(canonical(q) + "\n" for q in questions), encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    matched, outcomes, missing = defaultdict(dict), [], []
    for label in ("matched", "matched-cases"):
        for task, event in STATES.items():
            for arm in (ARMS if label == "matched" else ("G2",)):
                path = args.root / label / task / arm / f"round-{event:02d}.json"
                if not path.is_file():
                    missing.append({"matrix": label, "task": task, "arm": arm})
                    continue
                conditions, entry = summarize(path)
                signature = [conditions[k] for k in ("projection", "parent_files", "limits", "seed", "resources")]
                if task in matched:
                    assert matched[task]["signature"] == signature, (task, arm, label)
                else:
                    matched[task]["signature"] = signature
                assert entry["task"] == task and entry["arm"] == arm and entry["round"] == event
                entry["matrix"] = label
                outcomes.append(entry)
    for task in STATES:
        base = next((r for r in outcomes if r["matrix"] == "matched" and r["task"] == task and r["arm"] == "G0"), {})
        for row in outcomes:
            if row["task"] == task and row["in_service"] is not None and base.get("in_service") is not None:
                sign = 1 if task == "A" else -1
                row["improvement_vs_G0"] = sign * (row["in_service"] - base["in_service"])
    write_specialty(args.root, outcomes)
    destination = args.root / "experiment-audit.json"
    result = {"pairs": outcomes, "missing": missing, "development_only": True,
              "live_cell_failures": [r for r in outcomes if r["arm"] in ("G0", "G1", "G2")
                                     and (not r["completed"] or not r["gateway_success"])]}
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print(json.dumps({"rows": len(outcomes), "missing": missing, "live_cell_failures": result["live_cell_failures"]},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
