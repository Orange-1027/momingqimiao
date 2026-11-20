"""T7 统一数据源接口单元测试（全部合成夹具；真实只读验证在脚本验收中，缺失数据根时跳过）。

覆盖：
- 接口契约（list_events/begin_event/feedback_availability/read_feedback/audit/close）
- 启动只加载事件清单、不打开数据（startup opens=0；未来批未打开）
- 两阶段解析：begin_event 只返回特征；封存前取标签被拒；篡改封存 → 校验失败
- 四类反馈：normal / delayed / absent / score_only（不伪造标签、score_only 训练用途 blocked）
- 重复投递幂等（同事件二次 begin 同摘要、审计记录 duplicate）
- 三阶段文件访问审计（startup/load/recovery）与 per_unit 字段
- 锁定 unit 拒绝访问；SDK 占位运行时注入、无网络
- 进程内中断 + 恢复：按原序恢复、游标不重复推进、预算不重复扣
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.core.task_contract import sha256_bytes, sha256_json  # noqa: E402
from zhixun_engine.harness.data_source import (  # noqa: E402
    EventSourceError,
    FeedbackAccessDenied,
    FileAccessAudit,
    SdkNotConfigured,
    build_event_source,
    default_mock_config,
    four_mode_mock_config,
)
from zhixun_engine.harness.resumable import (  # noqa: E402
    Interrupted,
    InterruptionController,
    StateStore,
    idempotency_key,
    utc_now,
)

MODEL_SHA = "sha256:" + "a" * 64


def _make_seal_file(seal_dir: Path, payload: dict, *, tag: str = "test") -> dict:
    feature_hash = sha256_json({
        "sample_ids": list(payload["sample_ids"]),
        "features": [[round(float(v), 9) for v in row] for row in payload["features"]]})
    sample_set_hash = sha256_json({"sample_ids": list(payload["sample_ids"]),
                                   "feature_hash": feature_hash})
    content = {
        "seal_id": "seal-{}-{}".format(payload["event_id"], tag),
        "event_id": payload["event_id"],
        "unit_id": payload["unit_id"],
        "sample_ids": list(payload["sample_ids"]),
        "model_sha256": MODEL_SHA,
        "feature_hash": feature_hash,
        "label_available": False,
        "sealed_at": utc_now(),
    }
    seal_dir.mkdir(parents=True, exist_ok=True)
    path = seal_dir / "{}.json".format(content["seal_id"])
    raw = json.dumps(content, ensure_ascii=False, sort_keys=True).encode("utf-8")
    path.write_bytes(raw)
    return {
        "seal_id": content["seal_id"],
        "event_id": payload["event_id"],
        "model_sha256": MODEL_SHA,
        "feature_hash": feature_hash,
        "sample_set_hash": sample_set_hash,
        "n_samples": len(payload["sample_ids"]),
        "seal_path": str(path),
        "seal_file_sha256": sha256_bytes(raw),
        "verified": True,
    }


class DataSourceInterfaceTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="zxe-datasource-test-")
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    # -- 1. 接口契约 -----------------------------------------------------
    def test_01_interface_contract(self) -> None:
        source = build_event_source("mock", four_mode_mock_config(), None)
        for method in ("list_events", "begin_event", "feedback_availability",
                       "read_feedback", "audit", "close"):
            self.assertTrue(callable(getattr(source, method, None)), method)
        manifest = source.list_events()
        self.assertGreaterEqual(len(manifest), 4)
        for item in manifest:
            for key in ("event_id", "unit_id", "arrival_order", "delivery_index",
                        "role"):
                self.assertIn(key, item)
        payload = source.begin_event("mock-dev-01")
        self.assertEqual(payload["phase"], "features_only")
        for key in ("event_id", "unit_id", "arrival_order", "sample_ids",
                    "features", "file_sha256", "phase"):
            self.assertIn(key, payload)
        self.assertNotIn("labels", payload)
        self.assertEqual(len(payload["features"][0]), 128)
        audit = source.audit()
        for key in ("startup", "load", "recovery", "per_unit"):
            self.assertIn(key, audit)
        self.assertEqual(audit["protocol_version"], "zxe-data-source/1.0")
        # 工厂拒绝未知 kind
        with self.assertRaises(ValueError):
            build_event_source("unknown-kind", {}, None)

    # -- 2. 启动阶段不打开数据；未来批未打开 -----------------------------
    def test_02_startup_only_manifest_no_file_opens(self) -> None:
        audit = FileAccessAudit()
        source = build_event_source("mock", four_mode_mock_config(), None,
                                    audit=audit)
        source.list_events()
        snapshot = source.audit()
        self.assertEqual(snapshot["startup_opens_total"], 0)
        self.assertTrue(snapshot["startup_must_be_zero"])
        self.assertGreater(len(snapshot["startup"]), 0)
        # 只读取 batch1 特征后，未来 batch2 的 load 打开次数仍为 0
        source.begin_event("mock-dev-01")
        future = source.audit()["per_unit"]["mock.batch2"]
        self.assertEqual(future["load_opens"], 0)
        self.assertEqual(future["opens_total"], 0)

    # -- 3. 两阶段：先特征、封存前标签被拒；篡改封存失败 -----------------
    def test_03_two_phase_and_seal_security(self) -> None:
        source = build_event_source("mock", four_mode_mock_config(), None)
        source.list_events()
        payload = source.begin_event("mock-dev-01")
        # 特征阶段：审计 parsed_label=False
        load = source.audit()["load"]
        self.assertTrue(any(record["opened"] and not record["parsed_label"]
                            for record in load))
        # 封存记录缺失 → NO_PREDICTIONS_SEALED
        with self.assertRaises(FeedbackAccessDenied) as caught:
            source.read_feedback("mock-dev-01", None)
        self.assertEqual(caught.exception.code, "NO_PREDICTIONS_SEALED")
        seal = _make_seal_file(self.root / "seals", payload)
        # 篡改封存文件 → SEAL_VERIFICATION_FAILED，且取不到标签
        path = Path(seal["seal_path"])
        raw = bytearray(path.read_bytes())
        raw[-3] = raw[-3] ^ 0xFF
        tampered = path.with_suffix(".tampered.json")
        tampered.write_bytes(bytes(raw))
        tampered_seal = dict(seal)
        tampered_seal["seal_path"] = str(tampered)
        with self.assertRaises(FeedbackAccessDenied) as caught:
            source.read_feedback("mock-dev-01", tampered_seal)
        self.assertEqual(caught.exception.code, "SEAL_VERIFICATION_FAILED")
        # 伪造模型身份 → 拒绝（封存文件未改动，但记录与文件不一致）
        forged = dict(seal)
        forged["model_sha256"] = "sha256:" + "b" * 64
        with self.assertRaises(FeedbackAccessDenied):
            source.read_feedback("mock-dev-01", forged)
        # 封存文件与记录一致时正常释放标签
        fresh = _make_seal_file(self.root / "seals2", payload, tag="fresh")
        released = source.read_feedback("mock-dev-01", fresh)
        self.assertEqual(released["kind"], "LABELS")
        self.assertTrue(released["released_after_seal"])
        self.assertEqual(len(released["labels"]), payload["n_samples"])
        labels_audit = [record for record in source.audit()["load"]
                        if record["parsed_label"]]
        self.assertTrue(labels_audit)

    # -- 4. normal 反馈 --------------------------------------------------
    def test_04_normal_feedback(self) -> None:
        source = build_event_source("mock", default_mock_config(), None)
        source.list_events()
        payload = source.begin_event("mock-dev-01")
        self.assertEqual(source.feedback_availability("mock-dev-01", 1), "AVAILABLE")
        seal = _make_seal_file(self.root / "seals", payload)
        feedback = source.read_feedback("mock-dev-01", seal)
        self.assertEqual(feedback["kind"], "LABELS")
        self.assertEqual(feedback["label_sha256"],
                         sha256_json([int(v) for v in feedback["labels"]]))
        self.assertTrue(all(1 <= int(v) <= 6 for v in feedback["labels"]))
        self.assertEqual(feedback["training_use"], "allowed_after_round_rule")

    # -- 5. delayed 反馈 -------------------------------------------------
    def test_05_delayed_feedback(self) -> None:
        source = build_event_source("mock", four_mode_mock_config(), None)
        source.list_events()
        payload = source.begin_event("mock-dev-02")
        seal = _make_seal_file(self.root / "seals", payload)
        self.assertEqual(source.feedback_availability("mock-dev-02", 1), "DELAYED")
        with self.assertRaises(FeedbackAccessDenied) as caught:
            source.read_feedback("mock-dev-02", seal)
        self.assertEqual(caught.exception.code, "FEEDBACK_DELAYED")
        # 可预测/封存/记账（封存不受反馈延迟影响）
        self.assertTrue(Path(seal["seal_path"]).is_file())
        self.assertEqual(source.audit()["per_unit"]["mock.batch2"]["parsed_label_parses"],
                         0)
        self.assertEqual(source.feedback_availability("mock-dev-02", 3), "AVAILABLE")
        feedback = source.read_feedback("mock-dev-02", seal)
        self.assertEqual(feedback["kind"], "LABELS")

    # -- 6. absent 反馈 --------------------------------------------------
    def test_06_absent_feedback_no_fabricated_labels(self) -> None:
        source = build_event_source("mock", four_mode_mock_config(), None)
        source.list_events()
        payload = source.begin_event("mock-dev-03")
        seal = _make_seal_file(self.root / "seals", payload)
        self.assertEqual(source.feedback_availability("mock-dev-03", 3), "ABSENT")
        with self.assertRaises(FeedbackAccessDenied) as caught:
            source.read_feedback("mock-dev-03", seal)
        self.assertEqual(caught.exception.code, "FEEDBACK_ABSENT")
        self.assertTrue(Path(seal["seal_path"]).is_file())
        self.assertEqual(source.audit()["per_unit"]["mock.batch3"]["parsed_label_parses"],
                         0)

    # -- 7. score_only 反馈 ----------------------------------------------
    def test_07_score_only_feedback(self) -> None:
        source = build_event_source("mock", four_mode_mock_config(), None)
        source.list_events()
        payload = source.begin_event("mock-dev-04")
        seal = _make_seal_file(self.root / "seals", payload)
        self.assertEqual(source.feedback_availability("mock-dev-04", 4), "SCORE_ONLY")
        feedback = source.read_feedback("mock-dev-04", seal)
        self.assertEqual(feedback["kind"], "SCORES")
        self.assertIsNone(feedback["label_sha256"])
        self.assertIsNone(feedback.get("labels"))
        self.assertEqual(feedback["training_use"], "blocked")
        self.assertEqual(len(feedback["scores"]), payload["n_samples"])
        second = source.read_feedback("mock-dev-04", seal)
        self.assertEqual(feedback["scores"], second["scores"])  # 确定性

    # -- 8. 重复投递幂等 -------------------------------------------------
    def test_08_duplicate_delivery(self) -> None:
        source = build_event_source("mock", four_mode_mock_config(), None)
        manifest = source.list_events()
        deliveries = [item for item in manifest
                      if item["event_id"] == "mock-dev-01"]
        self.assertEqual(len(deliveries), 2)
        self.assertTrue(deliveries[1]["duplicate"])
        first = source.begin_event("mock-dev-01")
        second = source.begin_event("mock-dev-01")
        self.assertEqual(first["file_sha256"], second["file_sha256"])
        self.assertTrue(second["duplicate_delivery"])
        audit = source.audit()
        self.assertGreaterEqual(audit["duplicate_deliveries"]["mock-dev-01"], 1)
        self.assertTrue(any(record["operation"] == "duplicate_delivery_ignored"
                            for record in audit["load"]))

    # -- 9. 锁定 unit 拒绝 ----------------------------------------------
    def test_09_locked_unit_forbidden(self) -> None:
        config = default_mock_config()
        config["events"] = [{"event_id": "mock-dev-01", "unit_id": "mock.batch9",
                             "order": 1, "n_samples": 12,
                             "feedback": {"mode": "normal"}}]
        config["locked_units"] = ["mock.batch9"]
        source = build_event_source("mock", config, None)
        source.list_events()
        with self.assertRaises(FeedbackAccessDenied) as caught:
            source.begin_event("mock-dev-01")
        self.assertEqual(caught.exception.code, "LOCKED_UNIT_FORBIDDEN")
        audit = source.audit()
        self.assertGreaterEqual(
            len([record for record in audit["recovery"] + audit["load"] + audit["startup"]
                 if record["operation"] == "locked_open_attempt"]), 1)

    # -- 10. recovery 阶段审计 -------------------------------------------
    def test_10_recovery_phase_audit(self) -> None:
        source = build_event_source("mock", default_mock_config(), None)
        source.list_events()
        with source.enter_recovery():
            payload = source.begin_event("mock-dev-01")
        audit = source.audit()
        self.assertTrue(audit["recovery_mode"])
        self.assertTrue(any(record["unit_id"] == payload["unit_id"]
                            for record in audit["recovery"]))
        per_unit = audit["per_unit"]["mock.batch1"]
        self.assertGreaterEqual(per_unit["recovery_opens"], 1)

    # -- 11. SDK 占位 ----------------------------------------------------
    def test_11_sdk_placeholder_no_network(self) -> None:
        source = build_event_source("sdk", {}, None)
        self.assertFalse(source.configured)
        with self.assertRaises(SdkNotConfigured) as caught:
            source.list_events()
        self.assertEqual(caught.exception.code, "SDK_NOT_CONFIGURED")
        audit = source.audit()
        self.assertFalse(audit["configured"])

    # -- 12. 进程内中断 + 恢复：顺序/游标/预算 ---------------------------
    def test_12_resume_order_cursor_budget(self) -> None:
        def run(state_root: Path, *, resume: bool, interrupt_at=None) -> dict:
            source = build_event_source("mock", default_mock_config(), None)
            store = StateStore(state_root, "unit-resume")
            if store.exists():
                self.assertTrue(resume)
                store.load()
            else:
                store.initialize(task_key="A", task_slug="gas",
                                 mode="LOCAL_STREAM", fixture_id="unit-resume",
                                 evidence_class="SYNTHETIC_ONLY",
                                 config_fingerprint={"fixture": "unit-resume"},
                                 budget={"max_total_candidates": 2,
                                         "max_promotions": 1})
            controller = InterruptionController(kill_at=interrupt_at,
                                                after_commit=True,
                                                mode="exception") if interrupt_at else None
            manifest = source.list_events()
            for index, event in enumerate(manifest):
                event_id = event["event_id"]
                key = "{}#d{}".format(event_id, index)
                if store.find_committed("ARRIVAL", key) is None:
                    store.commit_stage(
                        stage="ARRIVAL", key=key, status="COMMITTED",
                        payload={"event_id": event_id, "delivery_index": index},
                        idempotency_key=idempotency_key("ARRIVAL", event_id, index),
                        result={"event_id": event_id})
                    if controller:
                        controller.check("ARRIVAL", key, committed=True)
                payload = source.begin_event(event_id)
                seal = _make_seal_file(self.root / "seals", payload, tag="resume")
                if store.find_committed("SEAL", event_id) is None:
                    store.commit_stage(
                        stage="SEAL", key=event_id, status="COMMITTED",
                        payload={"event_id": event_id, "seal_id": seal["seal_id"]},
                        idempotency_key=idempotency_key("SEAL", event_id),
                        result={"seal_id": seal["seal_id"]})
                    if controller:
                        controller.check("SEAL", event_id, committed=True)
                if store.find_committed("SCORE", event_id) is None:
                    feedback = source.read_feedback(event_id, seal)
                    store.commit_stage(
                        stage="SCORE", key=event_id, status="SCORED",
                        payload={"event_id": event_id,
                                 "label_sha256": feedback["label_sha256"]},
                        idempotency_key=idempotency_key("SCORE", event_id),
                        result={"kind": feedback["kind"]})
                    if controller:
                        controller.check("SCORE", event_id, committed=True)
                if int(event["arrival_order"]) == 1 and \
                        store.find_committed("TRAIN", event_id) is None:
                    store.commit_stage(
                        stage="TRAIN", key=event_id, status="COMMITTED",
                        payload={"candidate_id": event_id},
                        idempotency_key=idempotency_key("TRAIN", event_id),
                        result={"candidate_id": event_id},
                        budget_delta={"candidates": 1})
                    if controller:
                        controller.check("TRAIN", event_id, committed=True)
                if store.find_committed("ADVANCE", key) is None:
                    refs = sorted({record["seq"] for record in store.state["stages"]})
                    store.advance_cursor(next_event_index=index + 1,
                                         frontier_order=int(event["arrival_order"]),
                                         event_id=event_id,
                                         verified_stage_seqs=refs,
                                         verified_receipt_ids=[])
                    if controller:
                        controller.check("ADVANCE", key, committed=True)
            return {
                "event_order": [event["event_id"] for event in manifest],
                "budget_used": dict(store.state["budget"]["used"]),
                "cursor": dict(store.state["cursor"]["advances"][-1]
                               if store.state["cursor"]["advances"] else {}),
                "n_stages": len(store.state["stages"]),
            }

        baseline = run(self.root / "baseline", resume=False)
        with self.assertRaises(Interrupted):
            run(self.root / "killed", resume=False, interrupt_at="SEAL")
        resumed = run(self.root / "killed", resume=True)
        self.assertEqual(resumed["event_order"], baseline["event_order"])
        self.assertEqual(resumed["budget_used"], baseline["budget_used"])
        self.assertEqual(resumed["n_stages"], baseline["n_stages"])
        self.assertEqual(resumed["cursor"].get("committed_event_id"),
                         baseline["cursor"].get("committed_event_id"))
        # 恢复后不得重复扣预算（候选=1）
        self.assertEqual(resumed["budget_used"]["candidates"], 1)


if __name__ == "__main__":
    unittest.main()
