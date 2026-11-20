"""真实 Qwen 决策接入统一 stream 入口的离线测试（零网络、零真实调用）。

覆盖：
- 聚合证据包结构（逐类错分/混淆矩阵/输入漂移/历史候选/剩余预算/菜单 description）与
  ≤900 token 上限、evidence_ids 白名单子集；
- 授权守卫（真实证据零外发、证据类别与事件源身份不一致 fail-closed、LIVE 开关）；
- 调用/Token 预算耗尽后不再请求；
- Provider 异常/非法输出 → 执行器规则回退并记录 reason_code；
- qwen 合法提案 → PERMIT/TRAIN → 候选 → GATE 全链路 + 真实 usage 计数；
- preset fail-closed（_validate_proposal 与 _maybe_train 双层）；
- 合成夹具接线回归（config.source.kind=synthetic_fixture 必须使用合成 driver/source，
  真实驱动 + SYNTHETIC_ONLY 声明必须 FAILED_CHECKS）。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.adapters.llm.live_decision import (  # noqa: E402
    AUTHORIZED_EVIDENCE_CLASS,
    LIVE_ENV,
    REAL_EVIDENCE_ENV,
    LiveQwenDecisionEngine,
    estimate_tokens,
)
from zhixun_engine.harness.live_runner import (  # noqa: E402
    LiveStreamRunner,
    MockDecisionEngine,
    run_live_stream,
)
from zhixun_engine.harness.live_stream import StreamEvent  # noqa: E402
from zhixun_engine.harness.synthetic_live import (  # noqa: E402
    SyntheticDriver,
    SyntheticEventSource,
    build_fixture,
)

SYNTHETIC_QWEN_CONFIG = (REPO_ROOT / "configs" / "drift"
                         / "synthetic_qwen_r1.json")
SYNTHETIC_QWEN_CONFIG_SHA = __import__("hashlib").sha256(
    SYNTHETIC_QWEN_CONFIG.read_bytes()).hexdigest()


def load_config() -> Dict[str, Any]:
    return json.loads(SYNTHETIC_QWEN_CONFIG.read_text(encoding="utf-8"))


def event(event_id: str = "syn-dev-01", order: int = 1) -> StreamEvent:
    return StreamEvent(event_id=event_id, unit_id="syn-unit-01",
                       arrival_order=order, role="dev_stream",
                       meta={"synthetic": True})


def diagnosis(evidence_class: str = AUTHORIZED_EVIDENCE_CLASS,
              event_id: str = "syn-dev-01") -> Dict[str, Any]:
    return {
        "schema": "zxe-live-diagnosis/1.0",
        "task_key": "A",
        "event_id": event_id,
        "evidence_class": evidence_class,
        "evidence_ids": [
            "ev-{}-perf.macro_f1".format(event_id),
            "ev-{}-perf.class_metrics".format(event_id),
            "ev-{}-drift.input_summary".format(event_id),
        ],
        "performance": {"macro_f1": 0.512, "static_macro_f1": 0.548,
                        "delta_macro_f1": -0.036, "support": 160},
        "input_drift": {
            "status": "OBSERVED", "n_rows": 160, "n_features": 4,
            "top_features": [{"feature": "f1", "mean": 0.51,
                              "abs_mean": 0.51, "std": 0.29}],
        },
        "trigger_hint": {"macro_f1_delta": -0.036},
        "diagnosis_sha256": "a" * 64,
    }


def synthetic_row(judgeable: bool = True) -> Dict[str, Any]:
    e2 = {
        "display": {"primary": 0.512, "metric": "macro_f1_fixed6",
                    "support": 160, "accuracy": 0.60},
        "macro_f1_fixed6": 0.512,
        "n_samples": 160,
        "classes": {str(label): {"support": 10 + label,
                                 "predicted_support": 8 + label,
                                 "true_positive": 6 + label,
                                 "recall": 0.6, "precision": 0.7,
                                 "f1": 0.65}
                    for label in range(1, 5)},
        "confusion_matrix": [[4, 2, 0, 0], [0, 5, 1, 0],
                             [0, 0, 6, 1], [1, 0, 0, 5]],
    }
    e0 = dict(e2)
    e0["display"] = dict(e2["display"], primary=0.548)
    return {
        "event_id": "syn-dev-01", "unit_id": "syn-unit-01",
        "arrival_order": 1, "role": "dev_stream", "judgeable": judgeable,
        "availability": "AVAILABLE" if judgeable else "ABSENT",
        "n_samples": 160,
        "scores": {"E0": e0, "E2": e2},
        "supports": {"E0": {"n": 160, "unit_kind": "batch"},
                     "E2": {"n": 160, "unit_kind": "batch"}},
        "misclassification": {
            "E0": {"labels": ["class1", "class2", "class3", "class4"],
                   "confusion_matrix": [[20, 15, 0, 0], [0, 18, 15, 0],
                                        [0, 0, 20, 13], [14, 0, 0, 29]],
                   "per_class": [], "n_samples": 160, "n_errors": 77,
                   "error_rate": 0.4813, "top_confusions": []},
            "E2": {"labels": ["class1", "class2", "class3", "class4"],
                   "confusion_matrix": [[24, 18, 0, 0], [0, 13, 20, 0],
                                        [0, 0, 19, 18], [26, 0, 0, 22]],
                   "per_class": [
                       {"class": "class1", "support": 42, "predicted": 50,
                        "true_positive": 24, "recall": 0.5714,
                        "precision": 0.48, "f1": 0.5217,
                        "misclassified": 18},
                       {"class": "class2", "support": 33, "predicted": 31,
                        "true_positive": 13, "recall": 0.3939,
                        "precision": 0.4194, "f1": 0.4062,
                        "misclassified": 20},
                       {"class": "class3", "support": 37, "predicted": 39,
                        "true_positive": 19, "recall": 0.5135,
                        "precision": 0.4872, "f1": 0.5,
                        "misclassified": 18},
                       {"class": "class4", "support": 48, "predicted": 40,
                        "true_positive": 22, "recall": 0.4583,
                        "precision": 0.55, "f1": 0.5,
                        "misclassified": 26}],
                   "n_samples": 160, "n_errors": 82, "error_rate": 0.5125,
                   "top_confusions": [
                       {"true": "class4", "pred": "class1", "count": 26},
                       {"true": "class2", "pred": "class3", "count": 20}]},
        },
    }


def gas_like_row() -> Dict[str, Any]:
    labels = list(range(1, 7))
    matrix = [[5 if row == col else (1 if (row + col) % 3 == 0 else 0)
               for col in range(6)] for row in range(6)]
    classes = {str(label): {"support": 20 + label,
                            "predicted_support": 18 + label,
                            "true_positive": 12 + label,
                            "recall": 0.6, "precision": 0.7, "f1": 0.65}
               for label in labels}
    e2 = {"display": {"primary": 0.512, "metric": "macro_f1_fixed6",
                      "support": 161, "accuracy": 0.62,
                      "class4_precision": 0.22, "class4_recall": 0.31,
                      "false_alarm_rate_c4": 0.14, "class1_recall": 0.93},
          "macro_f1_fixed6": 0.512, "accuracy": 0.62, "n_samples": 161,
          "classes": classes, "confusion_matrix": matrix}
    e0 = json.loads(json.dumps(e2))
    e0["display"] = dict(e2["display"], primary=0.548)
    e0["macro_f1_fixed6"] = 0.548
    return {"event_id": "gas-mlp-dev-01", "unit_id": "gas.batch3",
            "arrival_order": 1, "role": "dev_stream", "judgeable": True,
            "availability": "AVAILABLE", "n_samples": 161,
            "scores": {"E0": e0, "E2": e2},
            "supports": {"E0": {"n": 161, "unit_kind": "batch"}}}


def regression_row() -> Dict[str, Any]:
    e2 = {"display": {"primary": 54.66, "metric": "rmse", "support": 42,
                      "mae": 40.1, "overestimate_rate": 0.12,
                      "overestimate_p95": 96.0, "worst_group_rmse": 66.0},
          "rmse": 54.66, "n_samples": 42}
    e0 = json.loads(json.dumps(e2))
    e0["display"] = dict(e2["display"], primary=55.0)
    e0["rmse"] = 55.0
    return {"event_id": "bearing-dev-01", "unit_id": "bearing1_1",
            "arrival_order": 1, "role": "dev_stream", "judgeable": True,
            "availability": "AVAILABLE", "n_samples": 42,
            "scores": {"E0": e0, "E2": e2},
            "supports": {"E0": {"n": 42, "units": 1}}}


def regression_diagnosis() -> Dict[str, Any]:
    return {
        "schema": "zxe-live-diagnosis/1.0", "task_key": "B",
        "event_id": "bearing-dev-01", "evidence_class": "A_SIMULATED",
        "evidence_ids": ["ev-bearing-dev-01-perf.rmse",
                         "ev-bearing-dev-01-perf.overestimate"],
        "performance": {"rmse": 54.66, "static_rmse": 55.0, "mae": 40.1,
                        "overestimate_rate": 0.12,
                        "static_overestimate_rate": 0.10,
                        "overestimate_p95": 96.0, "worst_group_rmse": 66.0,
                        "support": 42},
        "input_drift": {"status": "OBSERVED", "n_rows": 42,
                        "n_features": 8, "row_std_mean": 0.5,
                        "top_features": []},
        "diagnosis_sha256": "b" * 64,
    }


def menu() -> Dict[str, Any]:
    return {"policy": "qwen", "menu_actions": ["KEEP", "TRAIN"],
            "menu_presets": ["synthetic-preset"],
            "qwen": {"max_evidence_tokens": 900}}


def live_budget(candidates_used: int = 0) -> Dict[str, Any]:
    return {"limits": {"max_total_candidates": 2, "max_promotions": 1,
                       "max_rollbacks": 1, "max_qwen_calls": 2,
                       "max_qwen_tokens": 4000},
            "used": {"candidates": candidates_used, "promotions": 0,
                     "rollbacks": 0}}


def candidate_context() -> Dict[str, Any]:
    return {
        "candidates": [{
            "candidate_id": "cand-A-1-1",
            "trained_after_event": "syn-dev-01",
            "status": "PROMOTED", "preset": {"preset_id": "synthetic-preset"},
            "gate_decision": "PASS",
            "gate_verdict": {"decision": "PASS",
                             "reason_code": "GATE_PASS",
                             "detail": {"delta_macro_f1": 0.1316}},
            "fit_sample_count": 2935}],
        "promotions": [{"candidate_id": "cand-A-1-1",
                        "decided_event_id": "syn-dev-02",
                        "effective_event_id": "syn-dev-03"}],
    }


def history() -> List[Dict[str, Any]]:
    return [
        {"event_id": "syn-dev-01", "judgeable": True,
         "scores": {"E0": {"display": {"primary": 0.55}},
                    "E2": {"display": {"primary": 0.51}}}},
        {"event_id": "syn-dev-02", "judgeable": True,
         "scores": {"E0": {"display": {"primary": 0.53}},
                    "E2": {"display": {"primary": 0.544}}}},
    ]


class FakeUsage:
    def __init__(self) -> None:
        self.calls = 0
        self.http_attempts = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.calls_log: List[Dict[str, Any]] = []

    def to_json(self) -> Dict[str, Any]:
        return {"calls": self.calls, "http_attempts": self.http_attempts,
                "prompt_tokens": self.prompt_tokens,
                "output_tokens": self.output_tokens,
                "total_tokens": self.total_tokens,
                "calls_log": self.calls_log}


class FakeProvider:
    """零网络 Provider 替身：记录输入证据包，可配置返回/异常行为。"""

    def __init__(self, *, mode: str = "keep", tokens: int = 150) -> None:
        self.mode = mode
        self.tokens = int(tokens)
        self.usage = FakeUsage()
        self.evidence_packs: List[Dict[str, Any]] = []
        self.menus: List[Dict[str, Any]] = []
        self.system_prompts: List[str] = []
        self.network_calls = 0

    def readiness(self, *, live_enabled: Optional[bool] = None
                  ) -> Dict[str, Any]:
        return {"ready": True, "live_enabled": bool(live_enabled),
                "interpreter_present": True, "bridge_present": True,
                "model_id": "fake-qwen", "backend": "native_sdk"}

    def sanitized_config(self) -> Dict[str, Any]:
        return {"schema": "zxe-native-pytrio/1.0", "backend": "native_sdk",
                "model_id": "fake-qwen", "interpreter": "C:\\...\\python.exe",
                "credentials": "not loaded"}

    def propose(self, *, evidence_pack: Mapping[str, Any],
                menu: Mapping[str, Any],
                system_prompt: Optional[str] = None) -> Dict[str, Any]:
        self.evidence_packs.append(json.loads(json.dumps(evidence_pack)))
        self.menus.append(dict(menu))
        self.system_prompts.append(str(system_prompt or ""))
        if self.mode == "raise":
            raise RuntimeError("FAKE_PROVIDER_FAILURE")
        self.network_calls += 1
        self.usage.calls += 1
        self.usage.prompt_tokens += 100
        self.usage.output_tokens += max(0, self.tokens - 100)
        self.usage.total_tokens += self.tokens
        usage = self.usage.to_json()
        if self.mode == "timeout":
            return {"status": "FAILED", "reason_code": "PROVIDER_TIMEOUT",
                    "proposal": None, "usage": usage,
                    "prompt_sha256": "b" * 64,
                    "system_prompt_sha256": "c" * 64,
                    "finish_reason": None, "text_sha256": None,
                    "model_id": "fake-qwen"}
        evidence_ids = [str(item) for item in
                        evidence_pack.get("evidence_ids") or []][:1]
        presets = list(menu.get("menu_presets") or [])
        if self.mode == "train":
            proposal = {"decision": "TRAIN",
                        "preset_id": presets[0] if presets else None,
                        "evidence_ids": evidence_ids,
                        "expected_gain": 0.02, "risk": "low",
                        "reason": "fake train proposal"}
        else:
            proposal = {"decision": "KEEP", "preset_id": None,
                        "evidence_ids": evidence_ids,
                        "expected_gain": 0, "risk": "mid",
                        "reason": "fake keep proposal"}
        return {"status": "PROPOSED", "reason_code": "OK",
                "proposal": proposal, "usage": usage,
                "finish_reason": "stop", "text_sha256": "d" * 64,
                "text_length": 120,
                "prompt_sha256": "e" * 64,
                "system_prompt_sha256": "f" * 64,
                "model_id": "fake-qwen"}


class StubEngine:
    """执行器集成用桩引擎（零网络，不实现 report）。"""

    def __init__(self, *, decision: str = "TRAIN",
                 preset_id: str = "synthetic-preset",
                 status: str = "OK", reason_code: str = "OK") -> None:
        self.decision = decision
        self.preset_id = preset_id
        self.status = status
        self.reason_code = reason_code
        self.calls: List[Dict[str, Any]] = []

    def propose(self, *, task_key: str, event: StreamEvent,
                diagnosis: Mapping[str, Any], row: Mapping[str, Any],
                menu: Mapping[str, Any], history: Any = None,
                live_budget: Optional[Mapping[str, Any]] = None,
                candidate_context: Optional[Mapping[str, Any]] = None,
                source_identity: Optional[Mapping[str, Any]] = None
                ) -> Dict[str, Any]:
        evidence = [str(item) for item in
                    diagnosis.get("evidence_ids") or []][:1]
        self.calls.append({"event_id": event.event_id,
                           "source_identity": dict(source_identity or {})})
        return {"decision": self.decision, "preset_id": self.preset_id,
                "evidence_ids": evidence, "reason": "stub proposal",
                "status": self.status, "reason_code": self.reason_code,
                "source": "STUB"}


class QwenDecisionPackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="zxe-qwen-pack-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _engine(self, provider: FakeProvider,
                *, config: Optional[Mapping[str, Any]] = None,
                max_calls: Optional[int] = None,
                max_tokens: Optional[int] = None,
                run_dir: bool = False) -> LiveQwenDecisionEngine:
        config = dict(config or load_config())
        config.setdefault("budget", {})
        if max_calls is not None:
            config["budget"]["max_qwen_calls"] = max_calls
        if max_tokens is not None:
            config["budget"]["max_qwen_tokens"] = max_tokens
        return LiveQwenDecisionEngine(
            config=config, provider=provider,
            run_dir=(self.tmp if run_dir else None),
            live_enabled=True, real_evidence_authorized=False)

    def _propose(self, engine: LiveQwenDecisionEngine,
                 *, evidence_class: str = AUTHORIZED_EVIDENCE_CLASS,
                 row: Optional[Mapping[str, Any]] = None,
                 source_identity: Optional[Mapping[str, Any]] = None
                 ) -> Dict[str, Any]:
        return engine.propose(
            task_key="A", event=event(), diagnosis=diagnosis(evidence_class),
            row=dict(row or synthetic_row()), menu=menu(),
            history=history(), live_budget=live_budget(),
            candidate_context=candidate_context(),
            source_identity=source_identity or {
                "kind": "synthetic_live_source", "synthetic": True,
                "origin": "runtime"})

    def test_estimate_tokens_conservative(self) -> None:
        self.assertEqual(estimate_tokens("中文"), 2)
        self.assertEqual(estimate_tokens("abcdef"), 2)

    def test_evidence_pack_contains_required_aggregates(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider, run_dir=True)
        result = self._propose(engine)
        self.assertEqual(result.get("decision"), "KEEP")
        self.assertEqual(provider.network_calls, 1)
        pack = provider.evidence_packs[0]
        self.assertEqual(pack["schema"], "zxe-live-qwen-evidence/2.0")
        self.assertEqual(pack["evidence_class"], AUTHORIZED_EVIDENCE_CLASS)
        performance = pack["performance"]
        misclassification = performance["misclassification"]
        self.assertEqual(misclassification["source"], "sealed_predictions")
        self.assertEqual(len(misclassification["confusion_matrix"]), 4)
        self.assertEqual(len(misclassification["per_class"]), 4)
        self.assertTrue(misclassification["per_class"][0]["class"].startswith(
            "class"))
        self.assertEqual(pack["input_drift"]["status"], "OBSERVED")
        self.assertTrue(pack["input_drift"]["top_features"])
        self.assertTrue(pack["candidate_history"]["candidates"])
        self.assertEqual(
            pack["candidate_history"]["candidates"][0]["preset"],
            "synthetic-preset")
        self.assertEqual(
            pack["candidate_history"]["candidates"][0]["gate"], "PASS")
        budget = pack["budget_remaining"]
        self.assertEqual(budget["candidates_limit"], 2)
        self.assertEqual(budget["qwen_calls_limit"], 2)
        self.assertEqual(pack["menu"]["presets"][0]["preset_id"],
                         "synthetic-preset")
        self.assertIn("description", pack["menu"]["presets"][0])
        allowed = set(diagnosis()["evidence_ids"])
        self.assertTrue(pack["evidence_ids"])
        self.assertTrue(set(pack["evidence_ids"]).issubset(allowed))
        self.assertLessEqual(estimate_tokens(pack), 900)
        self.assertEqual(provider.menus[0]["menu_presets"],
                         ["synthetic-preset"])
        # usage/audit 落 run 目录
        self.assertTrue((self.tmp / "decisions"
                         / "syn-dev-01-qwen-proposal.json").is_file())
        self.assertTrue((self.tmp / "decisions" / "qwen_calls.jsonl").is_file())
        report = engine.report()
        self.assertTrue((self.tmp / "decisions" / "qwen_usage.json")
                        .is_file())
        self.assertFalse(report["credentials_logged"])
        self.assertEqual(report["usage"]["calls"], 1)
        self.assertEqual(report["logical_calls"], 1)
        text = json.dumps(report, ensure_ascii=False)
        self.assertNotIn("api_key", text.lower())
        self.assertNotIn("pytrio_api_key", text.lower())

    def test_evidence_pack_six_class_from_gas_driver_scores(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        pack = engine.build_evidence_pack(
            task_key="A", event=event("gas-mlp-dev-01"),
            diagnosis=diagnosis(event_id="gas-mlp-dev-01"), row=gas_like_row(),
            menu=menu(), history=history(), live_budget=live_budget(),
            candidate_context=candidate_context())
        misclassification = pack["performance"]["misclassification"]
        self.assertEqual(misclassification["labels"],
                         ["class{}".format(i) for i in range(1, 7)])
        self.assertEqual(len(misclassification["confusion_matrix"]), 6)
        self.assertEqual(len(misclassification["per_class"]), 6)
        self.assertEqual(misclassification["source"], "driver_score_E2")
        self.assertLessEqual(estimate_tokens(pack), 900)

    def test_regression_task_pack_degrades_to_error_summary(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        diag = regression_diagnosis()
        pack = engine.build_evidence_pack(
            task_key="B", event=event("bearing-dev-01"), diagnosis=diag,
            row=regression_row(),
            menu={"menu_actions": ["KEEP", "TRAIN"],
                  "menu_presets": ["synthetic-preset"]},
            history=[], live_budget=live_budget(), candidate_context={})
        misclassification = pack["performance"]["misclassification"]
        self.assertEqual(misclassification["source"],
                         "regression_error_summary")
        self.assertEqual(misclassification["status"], "NO_CONFUSION_MATRIX")
        self.assertEqual(misclassification["E2_rmse"], 54.66)
        self.assertEqual(misclassification["E0_rmse"], 55.0)
        self.assertIsNotNone(misclassification["relative_delta"])
        self.assertEqual(pack["performance"]["metric"], "rmse")
        self.assertLessEqual(estimate_tokens(pack), 900)

    def test_pack_evidence_ids_subset(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        diag = diagnosis()
        diag["evidence_ids"] = diag["evidence_ids"][:2]
        engine.propose(task_key="A", event=event(), diagnosis=diag,
                       row=synthetic_row(), menu=menu(), history=history(),
                       live_budget=live_budget(),
                       candidate_context=candidate_context(),
                       source_identity={"kind": "synthetic_live_source",
                                        "synthetic": True})
        pack = provider.evidence_packs[0]
        self.assertTrue(set(pack["evidence_ids"]).issubset(
            set(diag["evidence_ids"])))


class QwenAuthorizationGuardTest(unittest.TestCase):
    def _engine(self, provider: FakeProvider,
                **kwargs: Any) -> LiveQwenDecisionEngine:
        return LiveQwenDecisionEngine(
            config=load_config(), provider=provider,
            live_enabled=kwargs.pop("live_enabled", True),
            real_evidence_authorized=kwargs.pop(
                "real_evidence_authorized", False), **kwargs)

    def _call(self, engine: LiveQwenDecisionEngine,
              *, evidence_class: str,
              source_identity: Mapping[str, Any]) -> Dict[str, Any]:
        return engine.propose(
            task_key="A", event=event(), diagnosis=diagnosis(evidence_class),
            row=synthetic_row(), menu=menu(), history=history(),
            live_budget=live_budget(), candidate_context=candidate_context(),
            source_identity=source_identity)

    def test_real_evidence_not_authorized_zero_network(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        with mock.patch.dict(os.environ):
            os.environ.pop(REAL_EVIDENCE_ENV, None)
            result = self._call(
                engine, evidence_class="A_SIMULATED",
                source_identity={"kind": "gas_two_phase_real_source",
                                 "synthetic": False})
        self.assertEqual(result["status"], "BLOCKED")
        self.assertEqual(result["reason_code"],
                         "EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED")
        self.assertEqual(provider.network_calls, 0)
        self.assertFalse(engine.calls)
        self.assertTrue(engine.guard_blocks)

    def test_synthetic_claim_but_real_source_fails_closed(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        result = self._call(
            engine, evidence_class="SYNTHETIC_ONLY",
            source_identity={"kind": "gas_two_phase_real_source",
                             "synthetic": False})
        self.assertEqual(result["reason_code"],
                         "EVIDENCE_CLASS_SOURCE_MISMATCH")
        self.assertEqual(provider.network_calls, 0)

    def test_real_claim_but_synthetic_source_fails_closed(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        result = self._call(
            engine, evidence_class="A_SIMULATED",
            source_identity={"kind": "synthetic_live_source",
                             "synthetic": True})
        self.assertEqual(result["reason_code"],
                         "EVIDENCE_CLASS_SOURCE_MISMATCH")
        self.assertEqual(provider.network_calls, 0)

    def test_real_evidence_authorized_via_env_allows_call(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = LiveQwenDecisionEngine(
            config=load_config(), provider=provider, live_enabled=True)
        with mock.patch.dict(os.environ, {REAL_EVIDENCE_ENV: "1"}):
            result = self._call(
                engine, evidence_class="A_SIMULATED",
                source_identity={"kind": "gas_two_phase_real_source",
                                 "synthetic": False})
            report = engine.report()
        self.assertEqual(provider.network_calls, 1)
        self.assertEqual(result.get("decision"), "KEEP")
        self.assertTrue(report["real_evidence_authorized"])

    def test_live_disabled_zero_network(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider, live_enabled=False)
        result = self._call(
            engine, evidence_class="SYNTHETIC_ONLY",
            source_identity={"kind": "synthetic_live_source",
                             "synthetic": True})
        self.assertEqual(result["reason_code"], "LIVE_CALLS_DISABLED")
        self.assertEqual(provider.network_calls, 0)

    def test_unjudgeable_event_skips_network(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider)
        result = engine.propose(
            task_key="A", event=event(), diagnosis=diagnosis(),
            row=synthetic_row(judgeable=False), menu=menu(),
            history=history(), live_budget=live_budget(),
            candidate_context=candidate_context(),
            source_identity={"kind": "synthetic_live_source",
                             "synthetic": True})
        self.assertEqual(result["reason_code"], "EVENT_UNJUDGEABLE")
        self.assertEqual(provider.network_calls, 0)


class QwenBudgetTest(unittest.TestCase):
    def _engine(self, provider: FakeProvider, *, max_calls: int,
                max_tokens: int = 4000) -> LiveQwenDecisionEngine:
        config = load_config()
        config["budget"]["max_qwen_calls"] = max_calls
        config["budget"]["max_qwen_tokens"] = max_tokens
        return LiveQwenDecisionEngine(config=config, provider=provider,
                                      live_enabled=True,
                                      real_evidence_authorized=False)

    def _call(self, engine: LiveQwenDecisionEngine) -> Dict[str, Any]:
        return engine.propose(
            task_key="A", event=event(), diagnosis=diagnosis(),
            row=synthetic_row(), menu=menu(), history=history(),
            live_budget=live_budget(), candidate_context=candidate_context(),
            source_identity={"kind": "synthetic_live_source",
                             "synthetic": True})

    def test_call_budget_exhausted(self) -> None:
        provider = FakeProvider(mode="keep")
        engine = self._engine(provider, max_calls=1)
        first = self._call(engine)
        self.assertEqual(first.get("decision"), "KEEP")
        second = self._call(engine)
        self.assertEqual(second["reason_code"], "BUDGET_EXHAUSTED")
        self.assertEqual(provider.network_calls, 1)
        self.assertEqual(len(engine.calls), 1)

    def test_token_budget_exhausted(self) -> None:
        provider = FakeProvider(mode="keep", tokens=150)
        engine = self._engine(provider, max_calls=5, max_tokens=100)
        first = self._call(engine)
        self.assertEqual(first.get("decision"), "KEEP")
        second = self._call(engine)
        self.assertEqual(second["reason_code"], "BUDGET_EXHAUSTED")
        self.assertEqual(provider.network_calls, 1)

    def test_provider_failure_returns_structured_fallback(self) -> None:
        provider = FakeProvider(mode="raise")
        engine = self._engine(provider, max_calls=2)
        result = self._call(engine)
        self.assertEqual(result["status"], "FAILED")
        self.assertEqual(result["reason_code"], "PROVIDER_DEGRADED")
        self.assertIsNone(result["decision"])
        self.assertEqual(len(engine.calls), 1)

    def test_provider_timeout_structured(self) -> None:
        provider = FakeProvider(mode="timeout")
        engine = self._engine(provider, max_calls=2)
        result = self._call(engine)
        self.assertEqual(result["reason_code"], "PROVIDER_TIMEOUT")
        self.assertIsNone(result["decision"])


class RunnerIntegrationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="zxe-qwen-runner-"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _config(self, **changes: Any) -> Dict[str, Any]:
        config = load_config()
        config["decision"]["policy"] = "qwen"
        for key, value in changes.items():
            if key == "budget":
                config["budget"].update(value)
            elif key == "menu_presets":
                config["decision"]["menu_presets"] = value
            else:
                config[key] = value
        return config

    def _run(self, *, run_id: str, config: Mapping[str, Any],
             engine: Optional[Any] = None) -> Dict[str, Any]:
        return run_live_stream(
            config_path=SYNTHETIC_QWEN_CONFIG, config=dict(config),
            out_root=self.tmp, experiment_id=run_id, operator="test",
            decision_engine=engine)

    def test_qwen_train_proposal_reaches_permit_and_gate(self) -> None:
        provider = FakeProvider(mode="train", tokens=150)
        engine = LiveQwenDecisionEngine(
            config=self._config(), provider=provider,
            run_dir=self.tmp / "qwen-chain", live_enabled=True,
            real_evidence_authorized=False)
        result = self._run(run_id="qwen-chain",
                           config=self._config(), engine=engine)
        run_dir = self.tmp / "qwen-chain"
        self.assertEqual(result["status"], "COMPLETED", result["checks"])
        self.assertTrue(result["evidence_class_source_consistent"])
        decisions = list(result["decisions"])
        pytrio = [item for item in decisions
                  if item.get("source") == "PYTRIO"]
        self.assertTrue(pytrio, decisions)
        self.assertEqual(pytrio[0]["decision"], "TRAIN")
        self.assertEqual(pytrio[0]["reason_code"], "OK")
        permits = sorted((run_dir / "ledgers").glob(
            "ledger-export/training_permits.json"))
        self.assertTrue(permits, "训练许可必须入账")
        candidates = dict(result["candidates"])
        self.assertTrue(candidates, "合法 Qwen 提案必须产生候选")
        self.assertTrue(any(str(value.get("gate_decision")) in
                            ("PASS", "REJECT") for value in
                            candidates.values()), candidates)
        self.assertTrue((run_dir / "gates").is_dir())
        resources = dict(result["resources"])
        self.assertEqual(resources["qwen_calls"], 2)
        self.assertEqual(resources["qwen_tokens"], 300)
        self.assertEqual(result["llm_decision_acceptance"]["status"], "PASS")
        llm = dict(result.get("llm") or {})
        self.assertEqual(llm.get("logical_calls"), 2)
        self.assertFalse(llm.get("credentials_logged"))
        self.assertTrue(llm.get("guard_blocks"))
        guard_codes = {item.get("reason_code")
                       for item in llm.get("guard_blocks") or []}
        self.assertIn("BUDGET_EXHAUSTED", guard_codes)
        fallback = [item for item in decisions
                    if item.get("source") == "RULE_FALLBACK"]
        self.assertTrue(fallback, decisions)
        self.assertIn("BUDGET_EXHAUSTED",
                      {item.get("reason_code") for item in fallback})
        self.assertTrue((run_dir / "decisions" / "qwen_usage.json").is_file())
        self.assertTrue(all(item["ok"] for item in result["checks"]))
        self.assertEqual(result["config_sha256"], SYNTHETIC_QWEN_CONFIG_SHA)

    def test_provider_timeout_falls_back_to_rule_and_chain_continues(
            self) -> None:
        provider = FakeProvider(mode="timeout")
        engine = LiveQwenDecisionEngine(
            config=self._config(budget={"max_qwen_calls": 1}),
            provider=provider, run_dir=self.tmp / "qwen-timeout",
            live_enabled=True, real_evidence_authorized=False)
        config = self._config(budget={"max_qwen_calls": 1})
        result = self._run(run_id="qwen-timeout", config=config, engine=engine)
        self.assertEqual(result["status"], "COMPLETED", result["checks"])
        decisions = list(result["decisions"])
        fallback = [item for item in decisions
                    if item.get("source") == "RULE_FALLBACK"]
        self.assertTrue(fallback)
        self.assertEqual(fallback[0]["reason_code"], "PROVIDER_TIMEOUT")
        self.assertEqual(fallback[0]["decision"], "TRAIN")
        self.assertTrue(dict(result["candidates"]))
        self.assertEqual(result["resources"]["qwen_calls"], 1)
        self.assertEqual(result["llm_decision_acceptance"]["status"], "FAIL")
        self.assertTrue(all(item["ok"] for item in result["checks"]))

    def test_zero_calls_cannot_pass_llm_acceptance(self) -> None:
        config = self._config(budget={"max_qwen_calls": 0})
        engine = LiveQwenDecisionEngine(
            config=config, provider=FakeProvider(mode="train"),
            run_dir=self.tmp / "qwen-zero-budget", live_enabled=True)
        result = self._run(run_id="qwen-zero-budget", config=config, engine=engine)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["llm_decision_acceptance"],
                         {"status": "FAIL", "provider_calls": 0, "adopted_proposals": 0})

    def test_synthetic_fixture_config_uses_synthetic_driver(self) -> None:
        config = self._config()
        config["decision"]["policy"] = "rule"
        result = run_live_stream(
            config_path=SYNTHETIC_QWEN_CONFIG, config=config,
            out_root=self.tmp, experiment_id="wiring", operator="test")
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["source"]["kind"], "synthetic_live_source")
        self.assertTrue(result["source"]["synthetic"])
        self.assertTrue(result["evidence_class_source_consistent"])
        event_ids = [row["event_id"] for row in result["per_event"]]
        self.assertTrue(all(str(item).startswith("syn-dev-") for item in
                            event_ids), event_ids)
        run_dir = self.tmp / "wiring"
        state = json.loads((run_dir / "state" / "state.json").read_text(
            encoding="utf-8"))
        first_row = state["score_rows"][0]
        self.assertIn("misclassification", first_row)
        self.assertIn("confusion_matrix",
                      first_row["misclassification"]["E2"])
        diag = json.loads((run_dir / "diagnosis" / "syn-dev-01.json").read_text(
            encoding="utf-8"))
        self.assertEqual(diag["input_drift"]["status"], "OBSERVED")
        self.assertTrue(diag["input_drift"]["top_features"])

    def test_synthetic_claim_with_real_source_fails_closed(self) -> None:
        config = self._config()
        config["decision"]["policy"] = "rule"

        class _RealKindSource(SyntheticEventSource):
            kind = "gas_two_phase_real_source"

        class _RealKindDriver(SyntheticDriver):
            def source_checks(self) -> Dict[str, Any]:
                return {"kind": "gas_two_phase_real_source"}

        fixture = build_fixture(config)
        source = _RealKindSource(fixture)
        driver = _RealKindDriver(config=config)
        result = run_live_stream(
            config_path=SYNTHETIC_QWEN_CONFIG, config=config,
            out_root=self.tmp, experiment_id="mismatch",
            driver=driver, source=source, operator="test")
        self.assertEqual(result["status"], "FAILED_CHECKS")
        self.assertFalse(result["evidence_class_source_consistent"])
        check = next(item for item in result["checks"]
                     if item["id"] == "evidence_class_source_consistent")
        self.assertEqual(check["status"], "FAIL")

    def test_validate_proposal_rejects_preset_not_in_fit_rule(self) -> None:
        config = self._config(menu_presets=["ghost-preset"])
        engine = StubEngine(decision="TRAIN", preset_id="ghost-preset")
        result = self._run(run_id="bad-preset", config=config, engine=engine)
        decisions = list(result["decisions"])
        first = decisions[0]
        self.assertEqual(first["source"], "RULE_FALLBACK")
        self.assertEqual(first["reason_code"],
                         "PRESET_NOT_REGISTERED_IN_FIT_RULE")
        self.assertEqual(result["status"], "COMPLETED")
        proposal_path = (self.tmp / "bad-preset" / "decisions"
                         / "syn-dev-01-proposal.json")
        self.assertTrue(proposal_path.is_file())
        proposal = json.loads(proposal_path.read_text(encoding="utf-8"))
        self.assertEqual(proposal["fallback_reason"],
                         "PRESET_NOT_REGISTERED_IN_FIT_RULE")
        self.assertEqual(proposal["engine"], "StubEngine")
        # rule_decision 只留本地对照记录
        self.assertIn("rule_decision", proposal)

    def test_maybe_train_fail_closed_on_unregistered_preset(self) -> None:
        config = self._config(menu_presets=["ghost-preset"])
        engine = StubEngine(decision="TRAIN", preset_id="ghost-preset")
        with mock.patch.object(LiveStreamRunner, "_validate_proposal",
                               lambda self, proposal, diag, menu: (True, None)):
            result = self._run(run_id="maybe-train-guard", config=config,
                               engine=engine)
        self.assertEqual(result["status"], "FAILED_CHECKS")
        self.assertFalse(dict(result["candidates"]),
                         "未登记 preset 不得训练任何候选")
        run_dir = self.tmp / "maybe-train-guard"
        self.assertTrue((run_dir / "candidates"
                         / "syn-dev-01-preset-rejected.json").is_file())
        state = json.loads((run_dir / "state" / "state.json").read_text(
            encoding="utf-8"))
        rejections = list(state.get("preset_rejections") or [])
        self.assertTrue(rejections)
        self.assertEqual(rejections[0]["candidate_preset_id"], "ghost-preset")
        self.assertTrue(rejections[0]["fail_closed"])
        check = next(item for item in result["checks"]
                     if item["id"] == "unregistered_preset_not_trained")
        self.assertEqual(check["status"], "FAIL")

    def test_rule_policy_unchanged_by_qwen_engine_modules(self) -> None:
        config = self._config()
        config["decision"]["policy"] = "rule"
        result = self._run(run_id="rule-baseline", config=config)
        self.assertEqual(result["status"], "COMPLETED")
        self.assertEqual(result["resources"]["qwen_calls"], 0)
        self.assertEqual(result["resources"]["qwen_tokens"], 0)
        self.assertEqual(result["decision_runtime"],
                         {"rule": 0, "mock": 0, "qwen": 0})
        self.assertEqual(dict(result.get("llm") or {}), {})
        self.assertTrue(all(item["ok"] for item in result["checks"]))


class MockEngineDecisionPackTest(unittest.TestCase):
    """Mock 引擎与 qwen 引擎共用执行器入口参数（零网络链路回归）。"""

    def test_mock_engine_accepts_runner_kwargs(self) -> None:
        engine = MockDecisionEngine(profile="valid")
        proposal = engine.propose(
            task_key="A", event=event(), diagnosis=diagnosis(),
            row=synthetic_row(), menu=menu(), history=history(),
            live_budget=live_budget(), candidate_context=candidate_context(),
            source_identity={"kind": "synthetic_live_source",
                             "synthetic": True})
        self.assertEqual(proposal["decision"], "TRAIN")
        self.assertEqual(engine.calls[0]["presets"], ["synthetic-preset"])


if __name__ == "__main__":
    unittest.main()
