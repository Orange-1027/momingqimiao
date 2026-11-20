"""stream 训练资格贯通与真实拟合清单测试（SYNTHETIC_ONLY）。

覆盖必做一A：
  (i)   已评分但 fit_eligible_from_round 未到期的记录不进入 trainer，到轮后进入；
  (ii)  training_use=blocked 的记录即使 judgeable 也不进入 trainer；
  (iii) 迟到补评分后 released 文件含 training_use / fit_eligible_from_round，
        到轮后进入拟合；
  (iv)  kill/resume 后同一前沿的 fit manifest 完全一致（用持久化 released 文件
        与持久化事件登记字段重算，不依赖内存）；
  (v)  记录型 fake driver 断言 trainer 实际收到的 fit_samples 行集合/用途与
        work/fit_manifests/<candidate_id>.json 逐行一致。

全部为纯合成夹具；不读工业数据、不训练官方模型、不调用任何网络。
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.harness.live_runner import run_live_stream  # noqa: E402
from zhixun_engine.harness.live_stages import (  # noqa: E402
    FIT_TRAINING_USE_ALLOWED,
    FIT_TRAINING_USE_LEGACY_DEFAULT,
    select_fit_events,
)
from zhixun_engine.harness.live_stream import (  # noqa: E402
    DecisionRecord,
    _digest_json,
    _sha256_bytes,
)
from zhixun_engine.harness.resumable import InterruptionController  # noqa: E402
from zhixun_engine.harness.synthetic_live import (  # noqa: E402
    SyntheticDriver,
    SyntheticEventSource,
    synthetic_config,
)

CONFIG_PATH = REPO_ROOT / "configs" / "drift" / "synthetic_fault_r1.json"


# ---------------------------------------------------------------------------
# 合成夹具：可配置 fit_eligible_from_round / training_use 的事件源
# ---------------------------------------------------------------------------


class EligibilitySource(SyntheticEventSource):
    """在合成源之上按事件开启登记轮次与训练用途（不改生产夹具语义）。"""

    def __init__(self, fixture):
        self.event_specs = {
            str(spec["event_id"]): dict(spec)
            for spec in fixture.get("events") or []}
        super().__init__(fixture)

    def begin_event(self, event_id):
        payload = super().begin_event(event_id)
        spec = self.event_specs.get(str(event_id)) or {}
        if spec.get("fit_eligible_from_round") is not None:
            payload["fit_eligible_from_round"] = int(
                spec["fit_eligible_from_round"])
        return payload

    def read_feedback(self, event_id, seal_record):
        feedback = super().read_feedback(event_id, seal_record)
        spec = self.event_specs.get(str(event_id)) or {}
        if spec.get("training_use") is not None:
            feedback = dict(feedback)
            feedback["training_use"] = str(spec["training_use"])
        return feedback


class RecordingDriver(SyntheticDriver):
    """记录 trainer 实际收到的 fit_samples 行与轮次（验收侧 fake driver）。"""

    def __init__(self, *, config, training_rounds):
        super().__init__(config=config)
        self.training_rounds = tuple(int(item) for item in training_rounds)
        self.fit_receipts = []

    def trigger(self, *, event, arm_metrics, static_metrics, history,
                trigger_rule):
        if int(event.arrival_order) in self.training_rounds:
            presets = ((self.config.get("fit_rule") or {}).get("presets")
                       or [{}])
            return DecisionRecord(
                decision="TRAIN", source="RULE",
                reason="test fixture: trigger at configured rounds",
                preset_id=presets[0].get("preset_id"),
                reason_code="TEST_TRIGGER")
        return DecisionRecord(decision="KEEP", source="RULE",
                              reason="test fixture: no trigger",
                              reason_code="NO_TRIGGER")

    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        samples = list(fit_samples)
        self.fit_receipts.append({
            "candidate_id": str(candidate_id),
            "round_index": int(round_index),
            "n_rows": len(samples),
            "source_event_ids": sorted(
                {str(sample.source_event_id) for sample in samples}),
            "rows": [(str(sample.source_event_id), str(sample.sample_id))
                     for sample in samples]})
        return super().train_candidate(
            base=base, fit_samples=fit_samples, preset=preset,
            out_dir=out_dir, candidate_id=candidate_id,
            round_index=round_index)


# ---------------------------------------------------------------------------
# 纯函数：资格规则与旧文件回填策略
# ---------------------------------------------------------------------------


class SelectFitEventsPureTest(unittest.TestCase):
    @staticmethod
    def _candidate(event_id, *, released=None, judgeable=True,
                   registered=None):
        return {"event_id": event_id, "released": released,
                "judgeable": judgeable,
                "registered_fit_eligible_from_round": registered}

    @staticmethod
    def _payload(event_id, **fields):
        payload = {"event_id": event_id,
                   "sample_ids": ["{}-s0".format(event_id)],
                   "features": [[1.0, 2.0]],
                   "labels": [1.0],
                   "scored": True,
                   "judgeable": True}
        payload.update(fields)
        return payload

    def test_round_not_eligible_until_threshold(self) -> None:
        candidates = [
            self._candidate("dev-01", released=self._payload(
                "dev-01", training_use="allowed_after_round_rule",
                fit_eligible_from_round=4),
                registered=4)]
        at_round3 = select_fit_events(round_index=3,
                                      candidates=candidates)
        self.assertEqual(at_round3["eligible_event_ids"], [])
        self.assertEqual(at_round3["excluded"][0]["reason"],
                         "ROUND_NOT_ELIGIBLE")
        at_round4 = select_fit_events(round_index=4,
                                      candidates=candidates)
        self.assertEqual(at_round4["eligible_event_ids"], ["dev-01"])

    def test_blocked_training_use_never_eligible(self) -> None:
        candidates = [
            self._candidate("dev-01", released=self._payload(
                "dev-01", training_use="blocked",
                fit_eligible_from_round=1))]
        selection = select_fit_events(round_index=9,
                                      candidates=candidates)
        self.assertEqual(selection["eligible_event_ids"], [])
        self.assertEqual(selection["excluded"][0]["training_use"], "blocked")
        self.assertEqual(selection["excluded"][0]["reason"],
                         "TRAINING_USE_NOT_ALLOWED")

    def test_unjudgeable_and_missing_released_excluded(self) -> None:
        candidates = [
            self._candidate("dev-01", released=self._payload(
                "dev-01", training_use="allowed_after_round_rule",
                fit_eligible_from_round=1), judgeable=False),
            self._candidate("dev-02", released=None, judgeable=True,
                            registered=1)]
        selection = select_fit_events(round_index=2,
                                      candidates=candidates)
        reasons = {item["event_id"]: item["reason"]
                   for item in selection["excluded"]}
        self.assertEqual(reasons["dev-01"], "NOT_JUDGEABLE")
        self.assertEqual(reasons["dev-02"], "RELEASED_FILE_MISSING")

    def test_legacy_released_backfill_policy(self) -> None:
        # 旧文件（本修复前写入）：有标签但缺 training_use / fit 轮次字段。
        legacy = self._payload("dev-01", scored=True, judgeable=True)
        candidate = self._candidate("dev-01", released=legacy, registered=2)
        selection = select_fit_events(round_index=2,
                                      candidates=[candidate])
        self.assertEqual(selection["eligible_event_ids"], ["dev-01"])
        self.assertEqual(selection["legacy_backfilled_event_ids"], ["dev-01"])
        self.assertEqual(selection["allowed_training_use"],
                         list(FIT_TRAINING_USE_ALLOWED))
        detail = selection["selected_detail"][0]
        self.assertEqual(detail["training_use"],
                         FIT_TRAINING_USE_LEGACY_DEFAULT)
        self.assertEqual(detail["training_use_source"], "legacy_default")
        self.assertEqual(detail["fit_eligible_from_round"], 2)
        self.assertEqual(detail["fit_eligible_source"], "event_registration")
        fields = {(item["event_id"], item["field"])
                  for item in selection["backfilled"]}
        self.assertIn(("dev-01", "training_use"), fields)
        self.assertIn(("dev-01", "fit_eligible_from_round"), fields)
        # 严格模式：training_use 缺失 fail-closed（不允许静默回填）。
        strict = select_fit_events(round_index=2, candidates=[candidate],
                                   backfill_legacy=False)
        self.assertEqual(strict["eligible_event_ids"], [])
        self.assertEqual(strict["excluded"][0]["reason"],
                         "TRAINING_USE_MISSING")

    def test_unregistered_round_fails_closed(self) -> None:
        legacy = self._payload("dev-01", scored=True, judgeable=True)
        selection = select_fit_events(
            round_index=5,
            candidates=[self._candidate("dev-01", released=legacy,
                                        registered=None)])
        self.assertEqual(selection["eligible_event_ids"], [])
        self.assertEqual(selection["excluded"][0]["reason"],
                         "FIT_ELIGIBLE_ROUND_UNREGISTERED")
        self.assertIsNone(
            selection["excluded"][0]["fit_eligible_from_round"])

    def test_round_index_semantics_documented(self) -> None:
        # 轮次语义：round_index = 1-based dev 事件序号（与 candidate_id 一致）。
        from zhixun_engine.harness.live_stages import FIT_ROUND_SEMANTICS

        self.assertIn("1-based dev event index", FIT_ROUND_SEMANTICS)
        self.assertIn("candidate_id", FIT_ROUND_SEMANTICS)
        legacy = self._payload("dev-01", scored=True, judgeable=True)
        candidate = self._candidate("dev-01", released=legacy, registered=3)
        before = select_fit_events(round_index=2, candidates=[candidate])
        self.assertEqual(before["eligible_event_ids"], [])
        # excluded 明细必须包含验收要求字段。
        excluded = before["excluded"][0]
        for required in ("event_id", "judgeable", "training_use",
                         "fit_eligible_from_round", "reason"):
            self.assertIn(required, excluded)
        on_round = select_fit_events(round_index=3, candidates=[candidate])
        self.assertEqual(on_round["eligible_event_ids"], ["dev-01"])
        self.assertEqual(on_round["excluded"], [])
        self.assertEqual(on_round["round_index"], 3)


# ---------------------------------------------------------------------------
# 执行器集成：真实 run_live_stream + 记录型 fake driver
# ---------------------------------------------------------------------------


class StreamFitEligibilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="zxe-fit-elig-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    # -- 夹具 ------------------------------------------------------------
    # The round-four fit fixture needs a forward gate and a later scored event.
    def _config(self, *, n_events=6, training_rounds=(1,),
                event_overrides=None, delayed_event=None,
                max_total_candidates=2):
        config = synthetic_config(n_events=n_events,
                                  delayed_event=delayed_event)
        config["budget"]["max_total_candidates"] = max_total_candidates
        config["budget"]["max_promotions"] = 1
        config["decision"]["policy"] = "rule"
        overrides = dict(event_overrides or {})
        for event in config["events"]:
            spec = overrides.get(event["event_id"])
            if spec:
                event.update(spec)
        config["_training_rounds"] = list(training_rounds)
        return config

    def _run(self, *, run_id, config, source=None, driver=None,
             resume=False, interruption=None):
        events = list(config.get("events") or [])
        if source is None:
            source = EligibilitySource({"init_fit_samples": 120,
                                        "events": events})
        if driver is None:
            driver = RecordingDriver(
                config=config,
                training_rounds=config.get("_training_rounds") or (1,))
        return run_live_stream(
            config_path=CONFIG_PATH, config=config, out_root=self.tmp,
            experiment_id=run_id, resume=resume, operator="test",
            interruption=interruption, driver=driver, source=source)

    def _manifest_path(self, run_id, candidate_id):
        return (self.tmp / run_id / "work" / "fit_manifests"
                / "{}.json".format(candidate_id))

    def _read_manifest(self, run_id, candidate_id):
        path = self._manifest_path(run_id, candidate_id)
        self.assertTrue(path.is_file(), "缺少拟合清单 {}".format(path))
        payload = json.loads(path.read_text(encoding="utf-8"))
        embedded = payload.pop("manifest_sha256")
        self.assertEqual(_digest_json(payload), embedded)
        payload["manifest_sha256"] = embedded
        return payload

    def _assert_receipt_matches_manifest(self, receipt, manifest):
        """(v) trainer 实际收到的行集合/用途 == 清单逐行记录。"""

        self.assertEqual(receipt["round_index"], manifest["round_index"])
        self.assertEqual(receipt["n_rows"], manifest["total_rows"])
        self.assertEqual(receipt["source_event_ids"],
                         manifest["fit_event_ids"])
        purposes = Counter(
            "init_fit" if source_id == "init_fit" else "released_event"
            for source_id, _sample_id in receipt["rows"])
        expected_purpose_counts = dict(purposes)
        expected_purpose_counts.setdefault("init_fit", 0)
        expected_purpose_counts.setdefault("released_event", 0)
        self.assertEqual(expected_purpose_counts,
                         manifest["row_purpose_counts"])
        rows = manifest["rows"]
        self.assertEqual(len(rows), receipt["n_rows"])
        for (source_id, sample_id), manifest_row in zip(receipt["rows"],
                                                        rows):
            self.assertEqual(manifest_row["source_event_id"], source_id)
            self.assertEqual(manifest_row["sample_id_sha256"],
                             _sha256_bytes(sample_id.encode("utf-8")))
            expected_purpose = ("init_fit" if source_id == "init_fit"
                                else "released_event")
            self.assertEqual(manifest_row["purpose"], expected_purpose)
        self.assertEqual(sum(manifest["row_purpose_counts"].values()),
                         manifest["total_rows"])

    # -- (i) 评分可用但拟合未到期：round<4 不进，round=4 进 -------------
    def test_round_threshold_gates_training_rows(self) -> None:
        config = self._config(
            training_rounds=(1, 4),
            event_overrides={"syn-dev-01": {"fit_eligible_from_round": 4}})
        driver = RecordingDriver(config=config, training_rounds=(1, 4))
        result = self._run(run_id="round-gate", config=config, driver=driver)
        self.assertEqual(result["status"], "COMPLETED", result["checks"])
        self.assertEqual(len(driver.fit_receipts), 2, driver.fit_receipts)
        first, second = driver.fit_receipts
        self.assertEqual(first["round_index"], 1)
        self.assertEqual(first["candidate_id"], "cand-A-1-1")
        # round=1 时 dev-01 登记为第 4 轮起才可拟合 → 不在 trainer 输入里。
        self.assertNotIn("syn-dev-01", first["source_event_ids"])
        self.assertEqual(first["source_event_ids"], ["init_fit"])
        first_manifest = self._read_manifest("round-gate", "cand-A-1-1")
        excluded = {item["event_id"]: item for item
                    in first_manifest["excluded"]}
        self.assertEqual(excluded["syn-dev-01"]["reason"],
                         "ROUND_NOT_ELIGIBLE")
        self.assertEqual(excluded["syn-dev-01"]["fit_eligible_from_round"], 4)
        self.assertEqual(first_manifest["eligible_event_ids"], [])
        self._assert_receipt_matches_manifest(first, first_manifest)
        # round=4 时 dev-01 到期，进入拟合；dev-02/03/04 按登记轮次均到期。
        self.assertEqual(second["round_index"], 4)
        self.assertEqual(second["candidate_id"], "cand-A-4-2")
        self.assertIn("syn-dev-01", second["source_event_ids"])
        for event_id in ("syn-dev-02", "syn-dev-03", "syn-dev-04"):
            self.assertIn(event_id, second["source_event_ids"])
        self.assertNotIn("syn-dev-05", second["source_event_ids"])
        second_manifest = self._read_manifest("round-gate", "cand-A-4-2")
        self.assertEqual(second_manifest["eligible_event_ids"],
                         ["syn-dev-01", "syn-dev-02", "syn-dev-03",
                          "syn-dev-04"])
        self.assertEqual(second_manifest["excluded_event_ids"], [])
        self._assert_receipt_matches_manifest(second, second_manifest)
        # PERMIT 必须带清单 sha256 与资格摘要（state 阶段事实的 payload）。
        state = json.loads((self.tmp / "round-gate" / "state" / "state.json")
                           .read_text(encoding="utf-8"))
        permits = {item["key"]: item for item in state.get("stages") or []
                   if item.get("stage") == "PERMIT"}
        permit = permits["cand-A-4-2"]["payload"]
        self.assertEqual(permit["fit_manifest_sha256"],
                         second_manifest["manifest_sha256"])
        self.assertEqual(permit["fit_eligibility"]["total_rows"],
                         second["n_rows"])
        self.assertEqual(permit["fit_eligibility"]["eligible_event_ids"],
                         ["syn-dev-01", "syn-dev-02", "syn-dev-03",
                          "syn-dev-04"])
        ledger_permits = json.loads(
            (self.tmp / "round-gate" / "ledgers" / "ledger-export"
             / "training_permits.json").read_text(encoding="utf-8"))
        by_candidate = {item["candidate_id"]: item
                        for item in ledger_permits}
        self.assertEqual(by_candidate["cand-A-4-2"]["fit_events_json"],
                         json.dumps(second_manifest["fit_event_ids"]))
        self.assertEqual(
            state["fit_eligibility"]["syn-dev-01"]
            ["fit_eligible_from_round"], 4)

    # -- (ii) training_use=blocked 即使 judgeable 也不进 ----------------
    def test_blocked_training_use_excluded_from_trainer(self) -> None:
        config = self._config(
            training_rounds=(1,),
            event_overrides={"syn-dev-01": {"training_use": "blocked"}})
        driver = RecordingDriver(config=config, training_rounds=(1,))
        result = self._run(run_id="blocked", config=config, driver=driver)
        self.assertEqual(result["status"], "COMPLETED", result["checks"])
        rows = {row["event_id"]: row for row in result["per_event"]}
        self.assertTrue(rows["syn-dev-01"]["judgeable"])
        released = json.loads(
            (self.tmp / "blocked" / "work" / "released"
             / "syn-dev-01.json").read_text(encoding="utf-8"))
        self.assertEqual(released["training_use"], "blocked")
        self.assertEqual(len(driver.fit_receipts), 1)
        receipt = driver.fit_receipts[0]
        self.assertEqual(receipt["source_event_ids"], ["init_fit"])
        self.assertNotIn("syn-dev-01",
                         {source_id for source_id, _ in receipt["rows"]})
        manifest = self._read_manifest("blocked", "cand-A-1-1")
        excluded = {item["event_id"]: item for item in manifest["excluded"]}
        self.assertEqual(excluded["syn-dev-01"]["reason"],
                         "TRAINING_USE_NOT_ALLOWED")
        self.assertEqual(excluded["syn-dev-01"]["training_use"], "blocked")
        self.assertEqual(manifest["eligible_event_ids"], [])
        self._assert_receipt_matches_manifest(receipt, manifest)

    # -- (iii) 迟到补评分：两字段落盘、到轮后进入 -----------------------
    def test_late_release_persists_fields_and_joins_at_round(self) -> None:
        config = self._config(
            training_rounds=(1, 3), delayed_event="syn-dev-02",
            event_overrides={"syn-dev-02":
                             {"fit_eligible_from_round": 3}})
        # Test the release frontier while leaving the candidate slot open at round three.
        config["gate_rule"]["min_delta_macro_f1"] = 1.1
        driver = RecordingDriver(config=config, training_rounds=(1, 3))
        result = self._run(run_id="late", config=config, driver=driver)
        self.assertEqual(result["status"], "COMPLETED", result["checks"])
        rows = {row["event_id"]: row for row in result["per_event"]}
        self.assertTrue(rows["syn-dev-02"]["judgeable"])
        released = json.loads(
            (self.tmp / "late" / "work" / "released"
             / "syn-dev-02.json").read_text(encoding="utf-8"))
        self.assertTrue(released["late_release"])
        self.assertEqual(released["training_use"], "allowed_after_round_rule")
        self.assertEqual(released["fit_eligible_from_round"], 3)
        self.assertTrue(released["judgeable"])
        self.assertEqual(len(driver.fit_receipts), 2, driver.fit_receipts)
        first, second = driver.fit_receipts
        self.assertNotIn("syn-dev-02", first["source_event_ids"])
        self.assertEqual(second["round_index"], 3)
        self.assertIn("syn-dev-02", second["source_event_ids"])
        manifest = self._read_manifest("late", second["candidate_id"])
        self.assertIn("syn-dev-02", manifest["eligible_event_ids"])
        detail = {item["event_id"]: item
                  for item in manifest["per_event"]}
        self.assertEqual(detail["syn-dev-02"]["fit_eligible_from_round"], 3)
        self.assertEqual(detail["syn-dev-02"]["training_use"],
                         "allowed_after_round_rule")
        self.assertTrue(detail["syn-dev-02"]["contributed"])
        self._assert_receipt_matches_manifest(second, manifest)

    # -- (iv) kill/resume 前后同一前沿拟合清单等价 ----------------------
    def test_kill_resume_fit_manifest_equivalent(self) -> None:
        config = self._config(
            training_rounds=(1, 4),
            event_overrides={"syn-dev-01": {"fit_eligible_from_round": 4}},
            max_total_candidates=2)
        baseline = self._run(run_id="baseline", config=config)
        self.assertEqual(baseline["status"], "COMPLETED", baseline["checks"])
        baseline_manifests = {}
        for candidate_id in ("cand-A-1-1", "cand-A-4-2"):
            payload = self._read_manifest("baseline", candidate_id)
            baseline_manifests[candidate_id] = payload["manifest_sha256"]
        baseline_state = json.loads(
            (self.tmp / "baseline" / "state" / "state.json")
            .read_text(encoding="utf-8"))
        baseline_registry = dict(baseline_state.get("fit_eligibility") or {})
        self.assertEqual(
            baseline_registry["syn-dev-01"]["fit_eligible_from_round"], 4)

        interrupted = self._run(
            run_id="resume", config=config,
            interruption=InterruptionController(kill_at="TRAIN",
                                                mode="exception"))
        self.assertEqual(interrupted["status"], "INTERRUPTED")
        resumed = self._run(run_id="resume", config=config, resume=True)
        self.assertEqual(resumed["status"], "COMPLETED", resumed["checks"])
        resumed_manifests = {}
        for candidate_id in ("cand-A-1-1", "cand-A-4-2"):
            payload = self._read_manifest("resume", candidate_id)
            resumed_manifests[candidate_id] = payload["manifest_sha256"]
            # 同一前沿（同一 candidate / 同一 round / 同一 eligible 事件集）
            # 的清单内容必须逐字节等价，证明重算只依赖持久化事实。
            self.assertEqual(
                (self.tmp / "resume" / "work" / "fit_manifests"
                 / "{}.json".format(candidate_id)).read_bytes(),
                (self.tmp / "baseline" / "work" / "fit_manifests"
                 / "{}.json".format(candidate_id)).read_bytes(),
                "resume 前后 fit manifest 必须一致: {}".format(candidate_id))
        self.assertEqual(resumed_manifests, baseline_manifests)
        resumed_state = json.loads(
            (self.tmp / "resume" / "state" / "state.json")
            .read_text(encoding="utf-8"))
        self.assertEqual(dict(resumed_state.get("fit_eligibility") or {}),
                         baseline_registry)
        # 恢复后新训练的候选（round=4）同样按持久化 released/登记字段重算。
        second = self._read_manifest("resume", "cand-A-4-2")
        self.assertEqual(second["round_index"], 4)
        self.assertIn("syn-dev-01", second["eligible_event_ids"])
        self.assertEqual(second["excluded_event_ids"], [])


if __name__ == "__main__":
    unittest.main()
