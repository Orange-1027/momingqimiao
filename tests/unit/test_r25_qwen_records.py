"""R25 Qwen record-pipeline contracts (offline; no pytrio, no network)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import r25_qwen_records as records


def make_run(folder, task, rounds=10):
    folder = Path(folder)
    folder.mkdir(parents=True)
    rows = []
    for number in range(1, rounds + 1):
        primary = "macro_f1" if task == "A" else "rmse"
        row = {"experiment": "E1", "task": task, "round": number, "policy": "fixed",
               "effective_arm": "r25_arm",
               "evidence": {"new_fit_rows": 100 * number, "cumulative_fit_rows": 100 * number,
                            "validation_rows": 50, "validation_union_to_date": 50 * number,
                            "train_file_sha256": "sha256:train%d" % number,
                            "validation_file_sha256": "sha256:valid%d" % number},
               "decision": {"experiment": {"training_action": "TRAIN",
                                           "selection_action": "KEEP",
                                           "hypothesis": "h", "change_summary": "c"},
                            "reason": "public_guard_rejected",
                            "candidate_guard_reason": "public_guard_rejected"},
               "public": {"parent": {primary: 1.0}, "candidate": {primary: 0.5},
                          "selected": {primary: 1.0}},
               "audit_clean": {"parent": {primary: 1.0}, "candidate": {primary: 0.5},
                               "selected": {primary: 1.0}},
               "selected_sha256": "sha256:sel%d" % number}
        rows.append(row)
    (folder / "rounds.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return folder


def plans():
    return {"tasks": {task: {"task_role": "role", "final_arm": "arm",
                             "round_hypotheses": [{"round": number,
                                                   "planned_action": "TRAIN",
                                                   "expected": "improve"}
                                                  for number in range(1, 11)],
                             "frozen_constraints": ["no terminal"], "selection_criteria": ["gates"]}
                       for task in "ABC"}}


def test_contexts_cover_30_task_rounds(tmp_path):
    contexts = []
    for task in "ABC":
        folder = make_run(tmp_path / task, task)
        contexts.extend(records.build_contexts(task, folder, plans()))
    assert len(contexts) == 30
    assert {(item["task"], item["round"]) for item in contexts} == {
        (task, number) for task in "ABC" for number in range(1, 11)}
    first = contexts[0]
    assert first["context"]["action_is_fixed"] is True
    assert first["context"]["pre_registered_plan"]["hypotheses"][0]["round"] == 1
    assert "hypothesis" in first["messages"][1]["content"]
    assert first["real_decision"]["training_action"] == "TRAIN"


def test_invalid_json_is_rejected():
    parsed, error = records.parse_response("not json")
    assert parsed is None and error.startswith("invalid_json")


def test_missing_field_is_rejected():
    parsed, error = records.parse_response(json.dumps({"hypothesis": "h"}))
    assert parsed is None and error.startswith("schema_mismatch")


def test_valid_reply_is_accepted():
    reply = json.dumps({"hypothesis": "基于事前计划与当前可见证据，本轮按冻结配方续训。",
                        "change_summary": "执行 TRAIN，使用冻结配方从父检查点续训，最终 KEEP 保留父模型。",
                        "selection_rationale": "候选 RMSE 未通过门控，因此 KEEP。",
                        "confidence": 0.6}, ensure_ascii=False)
    parsed, error = records.parse_response(reply)
    assert error is None
    assert parsed["confidence"] == 0.6


def test_verification_detects_action_inconsistency():
    record = {"context": {"parent_and_candidate": {}},
              "real_decision": {"training_action": "WAIT", "selection_action": "KEEP"},
              "parsed": {"hypothesis": "本轮等待，基于没有新增授权数据的事前判断。" * 2,
                         "change_summary": "执行 TRAIN 并训练了 3 个 epoch。",
                         "selection_rationale": "依据 RMSE 门控决定保留。",
                         "confidence": 0.5},
              "parse_error": None}
    verification = records.verify_record(record)
    assert verification["passed"] is False
    assert verification["checks"].get("wait_not_described_as_training") is False


def test_verification_accepts_consistent_record():
    record = {"context": {"parent_and_candidate": {}},
              "real_decision": {"training_action": "TRAIN", "selection_action": "PROMOTE"},
              "parsed": {"hypothesis": "事前计划要求在新授权 FIT 释放后从合法父模型续训并接受门控。" * 2,
                         "change_summary": "执行 TRAIN 续训，候选通过门控，最终 PROMOTE 采用候选。",
                         "selection_rationale": "候选公开 RMSE 改善且设备风险门控通过，因此采用。",
                         "confidence": 0.7},
              "parse_error": None}
    verification = records.verify_record(record)
    assert verification["passed"] is True, verification


def test_dry_run_writes_30_records_and_manifest(tmp_path):
    class Args:
        dry_run = True
        timeout = 1
        plans = None
        output = None
        runs = {}

    run_dirs = {}
    for task in "ABC":
        run_dirs[task] = make_run(tmp_path / task, task)
    plans_path = tmp_path / "plans.json"
    plans_path.write_text(json.dumps(plans()), encoding="utf-8")
    args = Args()
    args.plans = plans_path
    args.output = tmp_path / "out"
    args.runs = run_dirs
    records.main(args)
    rows = [json.loads(line) for line in (args.output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 30
    manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["records"] == 30
    assert manifest["isolation"]["qwen_decides_promotion"] is False
    assert manifest["complete"] is False  # dry run never claims real records


def test_verification_accepts_promotion_stated_in_rationale():
    """The final selection may be stated in selection_rationale, not only change_summary."""
    record = {"context": {"parent_and_candidate": {}},
              "real_decision": {"training_action": "TRAIN", "selection_action": "PROMOTE"},
              "parsed": {"hypothesis": "事前计划要求在新授权 FIT 释放后从合法父模型续训并接受门控。" * 2,
                         "change_summary": "执行 TRAIN 续训，候选 Macro-F1 由 0.70 提升至 0.88。",
                         "selection_rationale": "最终选择 PROMOTE 候选模型：公开验证与干净审计均改善且门控通过。",
                         "confidence": 0.9},
              "parse_error": None}
    verification = records.verify_record(record)
    assert verification["passed"] is True, verification
    assert verification["checks"]["promote_described"] is True


def test_retry_failed_records_attempts_and_fields_verification(tmp_path, monkeypatch):
    """A failed parse is retried on the same group; attempts/matrix are recorded."""

    class FakeSampler:
        def __init__(self, *args, **kwargs):
            self.calls = 0

        def sample(self, messages, max_tokens=records.MAX_TOKENS):
            self.calls += 1
            if self.calls % 2:  # every group's first attempt is unparsable
                text = "这不是 JSON"
            else:
                text = json.dumps({"hypothesis": "基于事前计划与当前可见证据，按冻结配方执行续训。" * 2,
                                   "change_summary": "执行 TRAIN 续训；候选未通过门控，最终 KEEP 保留父模型。",
                                   "selection_rationale": "候选 macro_f1 与 RMSE 门控未通过，因此 KEEP。",
                                   "confidence": 0.5}, ensure_ascii=False)
            return {"text": text, "model_id": "fake", "finish_reason": "stop",
                    "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                    "rendered_input_tokens": 10, "latency_ms": 1.0}

    monkeypatch.setattr(records, "PyTrioSampler", FakeSampler)

    class Args:
        dry_run = False
        timeout = 1
        retry_failed = 1
        plans = None
        output = None
        runs = {}

    run_dirs = {}
    for task in "ABC":
        run_dirs[task] = make_run(tmp_path / task, task)
    plans_path = tmp_path / "plans.json"
    plans_path.write_text(json.dumps(plans()), encoding="utf-8")
    args = Args()
    args.plans = plans_path
    args.output = tmp_path / "out"
    args.runs = run_dirs
    records.main(args)
    rows = [json.loads(line) for line in
            (args.output / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 30
    assert all(row["parsed"] is not None for row in rows)
    assert all(len(row["attempts"]) == 2 for row in rows)
    manifest = json.loads((args.output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["complete"] is True
    assert manifest["retry_policy"]["max_attempts_per_call"] == 2
    assert manifest["attempts"]["total_sampling_calls"] == 60
    assert len(manifest["attempts"]["retried_calls"]) == 30
    verification = json.loads((args.output / "fields-verification.json").read_text(encoding="utf-8"))
    assert verification["all_passed"] is True
    assert verification["fields_present_count"] == {
        "hypothesis": 30, "change_summary": 30, "selection_rationale": 30}
    assert verification["action_consistent_count"] == 30
    assert all(row["usage"]["total_tokens"] == 15 for row in verification["rows"])


VALID_REPLY = json.dumps(
    {"hypothesis": "基于事前计划与当前可见证据，本轮按冻结配方执行 TRAIN 续训并接受门控。" * 2,
     "change_summary": "执行 TRAIN 续训；候选未通过门控，最终 KEEP 保留父模型。",
     "selection_rationale": "候选 macro_f1 与 RMSE 门控未通过，因此 KEEP。",
     "confidence": 0.5}, ensure_ascii=False)


class ValidFakeSampler:
    def __init__(self, *args, **kwargs):
        self.calls = 0

    def sample(self, messages, max_tokens=records.MAX_TOKENS):
        self.calls += 1
        return {"text": VALID_REPLY, "model_id": "fake/4b", "finish_reason": "stop",
                "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                "rendered_input_tokens": 10, "latency_ms": 1.0}


def make_replay_records(folder, tmp_path):
    """Write a 30-row records.jsonl shaped like the R25 final artifact."""
    folder = Path(folder)
    folder.mkdir(parents=True)
    plans_obj = plans()
    rows = []
    for task in "ABC":
        run_dir = make_run(tmp_path / ("src-" + task), task)
        for item in records.build_contexts(task, run_dir, plans_obj):
            rows.append({"schema": records.SCHEMA,
                         "call_id": "r25-qwen-%s-r%02d" % (item["task"], item["round"]),
                         "task": item["task"], "round": item["round"],
                         "context": item["context"],
                         "request": {"messages": item["messages"]},
                         "real_decision": item["real_decision"]})
    (folder / "records.jsonl").write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n",
        encoding="utf-8")
    (folder / "manifest.json").write_text(json.dumps({
        "model_id": "Qwen/Qwen3.8-27B", "records": 30, "complete": True,
        "plans_sha256": "sha256:source-plans", "run_dirs": {"A": "src-A"}}), encoding="utf-8")
    return folder


def test_r27_plans_without_selection_criteria_and_aux_record(tmp_path):
    """R27 plans carry selection rules in context.selection_rules and r27_decision rows."""
    plans_r27 = {"context": {"selection_rules": {
        "B": "adopt only if full-length RMSE improves >= 1%",
        "switching": "auto must not score worse than E1f or E1",
        "negative_result_policy": "keep the R26 baseline and report the negative result"}},
        "tasks": {task: {"task_role": "role-%s" % task, "final_arm": "arm-%s" % task,
                         "round_hypotheses": [{"round": number, "expected": "e%d" % number}
                                              for number in range(1, 11)],
                         "frozen_constraints": ["constraint"]}
                  for task in "ABC"}}
    folder = make_run(tmp_path / "runB", "B")
    rows = [json.loads(line) for line in
            (folder / "rounds.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        if row["round"] % 4 == 1:  # rounds 1, 5, 9 carry the machine-written aux record
            attached = row["round"] == 5
            row["decision"]["r27_decision"] = {
                "plan": {"enabled": True, "family": "extra_trees", "switch": "on"},
                "attached": attached, "weight": 0.15 if attached else 0.0,
                "family": "extra_trees",
                "reason": None if attached else "no_feasible_blend_gain"}
    (folder / "rounds.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    contexts = records.build_contexts("B", folder, plans_r27)
    assert len(contexts) == 10
    first = contexts[0]
    criteria = first["context"]["pre_registered_plan"]["selection_criteria"]
    assert len(criteria) == 3
    assert any("switching" in item for item in criteria)
    assert first["context"]["pre_registered_plan"]["hypotheses"][0]["expected"] == "e1"
    assert first["real_decision"]["r27_aux"]["family"] == "extra_trees"
    assert first["real_decision"]["r27_aux"]["attached"] is False
    assert contexts[4]["real_decision"]["r27_aux"] == {
        "plan": {"enabled": True, "family": "extra_trees", "switch": "on"},
        "attached": True, "weight": 0.15, "family": "extra_trees", "reason": None}
    assert contexts[1]["real_decision"]["r27_aux"] is None
    assert "extra_trees" in first["messages"][1]["content"]


def test_replay_mode_reuses_messages_and_records_model(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "PyTrioSampler", ValidFakeSampler)
    source = make_replay_records(tmp_path / "r25-final", tmp_path)
    source_rows = [json.loads(line) for line in
                   (source / "records.jsonl").read_text(encoding="utf-8").splitlines()]

    class Args:
        dry_run = False
        timeout = 1
        retry_failed = 0
        model_id = "Qwen/Qwen3.5-4B"
        replay_records = source / "records.jsonl"
        compact_history = None
        plans = None
        output = tmp_path / "out"
        runs = {}

    records.main(Args())
    out_rows = [json.loads(line) for line in
                (tmp_path / "out" / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(out_rows) == 30
    assert all(row["parsed"] is not None for row in out_rows)
    for source_row, out_row in zip(source_rows, out_rows):
        assert out_row["request"]["messages"] == source_row["request"]["messages"]
        assert out_row["real_decision"] == source_row["real_decision"]
        assert out_row["input_source"]["mode"] == "replay_records"
        assert out_row["input_source"]["source_call_id"] == source_row["call_id"]
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_id"] == "Qwen/Qwen3.5-4B"
    assert manifest["input"]["mode"] == "replay_records"
    assert manifest["input"]["input_variant"] == "full"
    assert manifest["input"]["records_sha256"].startswith("sha256:")
    assert manifest["input"]["source_manifest"]["model_id"] == "Qwen/Qwen3.8-27B"
    assert manifest["plans_sha256"] == "sha256:source-plans"
    verification = json.loads(
        (tmp_path / "out" / "fields-verification.json").read_text(encoding="utf-8"))
    assert verification["model_id"] == "Qwen/Qwen3.5-4B"
    assert verification["replay"] is True
    assert verification["all_passed"] is True


def test_compact_history_rebuilds_messages(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "PyTrioSampler", ValidFakeSampler)
    source = make_replay_records(tmp_path / "r25-final", tmp_path)
    source_rows = [json.loads(line) for line in
                   (source / "records.jsonl").read_text(encoding="utf-8").splitlines()]

    class Args:
        dry_run = False
        timeout = 1
        retry_failed = 0
        model_id = "Qwen/Qwen3.5-4B"
        replay_records = source / "records.jsonl"
        compact_history = 2
        plans = None
        output = tmp_path / "out"
        runs = {}

    records.main(Args())
    out_rows = [json.loads(line) for line in
                (tmp_path / "out" / "records.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(len(row["context"]["own_history"]) <= 2 for row in out_rows)
    compacted = 0
    for source_row, out_row in zip(source_rows, out_rows):
        history = source_row["context"]["own_history"]
        assert out_row["context"]["own_history"] == history[-2:]
        assert out_row["input_source"]["input_variant"] == "compact-history-2"
        if len(history) > 2:
            compacted += 1
            assert len(out_row["request"]["messages"][1]["content"]) < len(
                source_row["request"]["messages"][1]["content"])
            assert out_row["request"]["messages"][0]["content"] == records.SYSTEM
            assert out_row["request"]["messages"][1]["content"] == records._prompt(
                out_row["context"])
    assert compacted == 21  # rounds 3-10 have more than two history entries
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["input"]["input_variant"] == "compact-history-2"
    assert manifest["input"]["compact_history"] == 2
