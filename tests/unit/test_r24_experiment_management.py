"""R24 regressions for official references, SDK records, and regression risk."""
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

SDK_ROOT = Path(__file__).resolve().parents[2] / "platform_sdk"
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "sdk")]

import contest_submission as submission
from contest_harness.errors import HarnessError
from contest_harness.round import Round
import trial2_policy


def test_all_ten_rounds_cite_every_completed_previous_round():
    records = [{"id": f"record-{n}", "configuration": {"experiment_round": {"round": n, "dataset": "A"}},
                "accepted": True} for n in range(1, 12)]
    for n in range(1, 11):
        ids, audit = submission.official_history(SimpleNamespace(dataset_key="A", round_index=n), records[::-1])
        assert list(ids.values()) == [f"record-{i}" for i in range(1, n)]
        assert not audit["missing_rounds"]


def test_gaps_duplicates_and_unconfirmed_history_are_auditable():
    rows = [{"id": "r1", "round_index": 1}, {"id": "r3", "round": 3},
            {"id": "repeated-r3", "round": 3}, {"id": "r4", "round": 4, "status": "pending"},
            {"id": "r5", "round": 5, "accepted": False}, {"id": "r6", "round": 6, "dataset": "C"},
            {"id": "r7", "round": 7}, {"id": "no-round"}, {"id": "future", "round": 12}]
    refs, audit = submission.official_history(SimpleNamespace(dataset_key="B", round_index=10), rows)
    assert refs == {1: "r1", 7: "r7"}
    assert audit["conflicting_rounds"] == [3]
    assert audit["missing_rounds"] == [2, 3, 4, 5, 6, 8, 9]


def sdk_round(ack, task="C"):
    digest = "sha256:" + "ab" * 32
    declared = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                "predict_argv": ["python3", "/app/harness.py", "predict"]}
    parent = {"artifact_id": "parent", "artifact_sha256": digest, "artifact": declared,
              "files": [{"path": "checkpoint.npz", "sha256": digest, "size_bytes": 3}]}
    start = {"type": "round_start", "protocol": "contest.harness.workspace.v2", "run_id": str(uuid.uuid4()),
             "dataset_key": task, "round_index": 10, "stage_id": "public",
             "prompt": "local fixture", "prompt_version": "local", "rounds_per_dataset": 10,
             "parent_checkpoint_sha256": digest, "task_contract": {"dataset_key": task, "task": "regression",
             "public_projection": {"train_path": "train.jsonl", "validation_path": "valid.jsonl"}},
             "model_name": "local-fixture", "max_output_tokens": 128, "parent_artifact": parent,
             "artifacts": [parent]}
    history = [{"id": f"r{i}", "round": i} for i in range(9, 0, -1)]
    # SDK 1.0.2 and 1.0.4 both use sequential integer RPC ids.
    responses = [{"type": "history_response", "id": 0, "records": history},
                 {"type": "model_response", "id": 1, "call_id": "fixture-call", "response": {}},
                 {"type": "candidate_response", "id": 2, "artifact_id": "candidate", "summary": {}},
                 {"type": "round_ack", "accepted": ack}]
    writer = io.StringIO()
    reader = io.StringIO("".join(json.dumps(row) + "\n" for row in responses))
    return Round(start, reader, writer), writer


@pytest.mark.parametrize("selection, selected_id, accepted", [
    ("KEEP", "parent", True), ("PROMOTE", "candidate", True),
    ("ROLLBACK", "earlier-parent", True), ("INVALID", "parent", True), ("KEEP", "parent", False),
])
def test_sdk_candidate_and_complete_use_distinct_factual_fields(tmp_path, capsys, selection, selected_id, accepted):
    rnd, writer = sdk_round(accepted)
    refs, _ = submission.official_history(rnd, rnd.history())
    rnd.model([{"role": "user", "content": "fixture"}])
    hypothesis = submission.experiment_hypothesis(rnd, "TRAIN", recipe="guarded_current",
                                                   options={"epochs": 1})
    trained = "候选训练结束，等待公开验证比较。"
    final = f"候选训练结束。请求动作 {selection}，选中产物 {selected_id}。"
    (tmp_path / "checkpoint.npz").write_bytes(b"fixture")
    rnd.submit_candidate(tmp_path, hypothesis=hypothesis, change_summary=trained, configuration={},
                         seed=42, checkpoint_paths=["checkpoint.npz"], predict_argv=["predict"])
    kwargs = dict(selected={"selected_artifact_id": selected_id}, hypothesis=hypothesis,
                  change_summary=final, reason="fixture", configuration={}, seed=42,
                  history_ids=list(refs.values()), model_call_ids=["fixture-call"],
                  expected_next_parent={}, training_action=selection)
    if accepted:
        assert submission.finish_round(rnd, **kwargs)["accepted"] is True
    else:
        with pytest.raises(HarnessError, match="ROUND_ACK_MISSING"):
            submission.finish_round(rnd, **kwargs)
    request, complete = [json.loads(line) for line in writer.getvalue().splitlines()][-2:]
    assert request["type"] == "candidate_request"
    assert request["hypothesis"] == complete["record"]["hypothesis"] == hypothesis
    assert request["change_summary"] == trained
    assert complete["record"]["change_summary"] == final
    assert complete["record"]["history_ids"] == [f"r{i}" for i in range(1, 10)]
    logged = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert logged[-1]["event"] == ("decision_acknowledged" if accepted else "decision_ack_failed")
    assert logged[-1]["change_summary"] == final


class FixedRegressor:
    def __init__(self, predicted, steps):
        self.predicted = predicted
        self.mean = np.array([0.])
        self.scale = np.array([1.])
        self.meta = {"task": "regression", "steps": steps, "paths": ["feature"],
                     "target_mean": 0., "target_scale": 1.}

    def predict(self, _x):
        return self.predicted


@pytest.mark.parametrize("task", ["B", "C"])
@pytest.mark.parametrize("groups", [["known"] * 1200, [None] * 100 + ["known"] * 1100, [None] * 1200])
def test_missing_groups_stay_aligned_and_scope_is_visible(task, groups):
    expected = np.arange(1200, dtype=float)
    data = {"y": expected, "groups": groups, "x": expected[:, None], "sha256": "fixture"}
    rnd = SimpleNamespace(dataset_key=task)
    parent, candidate = FixedRegressor(expected + 8, 1), FixedRegressor(expected + 3, 2)
    risk = trial2_policy.regression_risk(rnd, parent, candidate, prepared=data)
    assert risk["decision"] == "PROMOTE_ELIGIBLE", risk
    assert risk["layer2_adequacy"]["metadata_coverage"]["missing"] == groups.count(None)
    known = risk["layer3_performance"]["strata"].get("known")
    assert (known["parent"]["n"] if known else 0) == groups.count("known")


@pytest.mark.parametrize("task,key", [("B", "bearing"), ("C", "source_subset")])
def test_prepared_regression_projection_uses_the_task_metadata_key(task, key):
    expected = np.arange(1200, dtype=float)
    metadata = [{key: "declared"} if index >= 100 else {} for index in range(1200)]
    data = {"y": expected, "groups": ["generic"] * len(expected), "meta": metadata,
            "x": expected[:, None], "sha256": "fixture"}
    risk = trial2_policy.regression_risk(SimpleNamespace(dataset_key=task),
        FixedRegressor(expected + 8, 1), FixedRegressor(expected + 3, 2), prepared=data)
    assert risk["layer2_adequacy"]["metadata_coverage"]["missing"] == 100
    assert set(risk["layer3_performance"]["strata"]) == {"declared"}


@pytest.mark.parametrize("increase,nasa_direction,allowed", [
    (0.10, "improve", True), (0.31, "improve", False), (0.10, "worsen", False),
])
def test_c_mae_tradeoff_consistent_between_selection_and_promotion(increase, nasa_direction, allowed):
    from round_decision import candidate_guard
    from r27_aux import _select_weight

    expected = np.arange(1200, dtype=float) + 50
    parent = expected + np.tile([-40.0, -10.0], len(expected) // 2)
    # The same absolute errors give the same MAE/RMSE but overestimating costs more.
    direction = -1 if nasa_direction == "improve" else 1
    candidate = expected + direction * (25.0 + increase)
    groups = [None] * len(expected)
    data = {"y": expected, "groups": groups, "x": expected[:, None], "sha256": "fixture"}
    rnd = SimpleNamespace(dataset_key="C")
    rule = trial2_policy.load_rule()
    c_rule = trial2_policy.regression_rule_for("C", rule)
    risk = trial2_policy.regression_risk(
        rnd, FixedRegressor(parent, 1), FixedRegressor(candidate, 2), rule=rule, prepared=data)
    perf = risk["layer3_performance"]
    host = perf["candidate"]
    assert candidate_guard("C", perf["parent"], host, host,
                           mae_tradeoff=c_rule["mae_tradeoff"])[0] is allowed
    assert risk["passed"] is allowed
    assert perf["mae_tradeoff"]["applied"] is allowed
    if allowed:
        assert risk["decision_reason"] == "supported_c_mae_tradeoff"
    # The main and family agree here, so all weights propose the same tradeoff.
    selection = _select_weight("C", candidate, candidate, expected, groups, [],
                               parent_predictions=parent, regression_rule=c_rule)
    assert (selection["selected_weight"] > 0) is allowed


def test_short_lifetime_collapse_blocks_bearing_tradeoff():
    expected = np.arange(1200, dtype=float) + 200
    candidate_error = np.repeat([-150., 0., 0.], 400)
    data = {"y": expected, "groups": [None] * len(expected), "x": expected[:, None], "sha256": "fixture"}
    risk = trial2_policy.regression_risk(SimpleNamespace(dataset_key="B"),
        FixedRegressor(expected - 100, 1), FixedRegressor(expected + candidate_error, 2), prepared=data)
    assert risk["decision"] == "PERFORMANCE_REJECT", risk
    assert risk["layer3_performance"]["candidate"]["rmse"] == pytest.approx(86.60254)
    short = risk["layer3_performance"]["stages"]["short"]
    assert short["parent"]["rmse"] == 100 and short["candidate"]["rmse"] == 150
    assert short["failed"] == ["rmse"]
    assert not trial2_policy.bearing_promotion_gate(risk)["passed"]


def test_unmeasurable_critical_lifetime_stages_block_with_scoped_reason():
    expected = np.full(1200, 100.)
    data = {"y": expected, "groups": [None] * len(expected), "x": expected[:, None], "sha256": "fixture"}
    risk = trial2_policy.regression_risk(SimpleNamespace(dataset_key="B"),
        FixedRegressor(expected + 10, 1), FixedRegressor(expected + 4, 2), prepared=data)
    assert risk["decision"] == "INSUFFICIENT_EVIDENCE", risk
    assert risk["decision_reason"] == "lifetime_risk_unmeasurable"
    assert any(row.get("disposition") == "BLOCK_PROMOTION" for row in risk["unmeasurable_checks"])
