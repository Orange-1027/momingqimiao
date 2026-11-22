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
