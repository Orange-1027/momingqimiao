"""Qwen 证据包 v2（预算机会成本 / 决策视野）离线单测（零网络、零真实调用）。

覆盖：
- schema 升到 ``zxe-live-qwen-evidence/2.0``；既有证据字段全部保留（additive）；
- ``opportunity_cost`` 只用决策时点已知的协议结构 + 计数器：events_total（仅
  config.events 存在时取 len）、events_scored、events_remaining、剩余候选/晋升，
  以及 train_now / wait_one_event 的门控事件序号、生效事件序号、
  可影响的未来已评分批数、训练后剩余候选数；
- 末事件无未来事件时训练被跳过：gate/effective 为 null、candidate 不消耗；
- config 无 events 清单时 events_total/events_remaining/future 为 null；
- 证据包 token 上限 900：真实 r5 合成配置下 propose 路径 pack_token_estimate ≤900，
  且 ``_fit_pack`` 压缩路径不删除 opportunity_cost；
- 既有授权守卫/预算逻辑未被改动（真实证据仍 fail-closed）。
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.adapters.llm.live_decision import (  # noqa: E402
    AUTHORIZED_EVIDENCE_CLASS,
    EVIDENCE_SCHEMA,
    LiveQwenDecisionEngine,
    estimate_tokens,
)
from zhixun_engine.harness.live_stream import StreamEvent  # noqa: E402

R5_CONFIG_PATH = (REPO_ROOT / "configs" / "drift"
                  / "synthetic_qwen_r5_budget.json")
R5_CONFIG_SHA256 = __import__("hashlib").sha256(
    R5_CONFIG_PATH.read_bytes()).hexdigest()
EXPECTED_R5_CONFIG_SHA256 = (
    "7fb3fe60b2732815b16d83295b18222e307ec04abdc017b4dccdf0341758d469")


def load_r5_config() -> Dict[str, Any]:
    return json.loads(R5_CONFIG_PATH.read_text(encoding="utf-8"))


def event(order: int = 1, event_id: Optional[str] = None) -> StreamEvent:
    return StreamEvent(event_id=event_id or "syn5-dev-{:02d}".format(order),
                       unit_id="syn5-unit-{:02d}".format(order),
                       arrival_order=order, role="dev_stream",
                       meta={"synthetic": True})


def diagnosis(evidence_class: str = AUTHORIZED_EVIDENCE_CLASS,
              event_id: str = "syn5-dev-01") -> Dict[str, Any]:
    return {
        "schema": "zxe-live-diagnosis-synthetic/1.0",
        "task_key": "A", "event_id": event_id,
        "evidence_class": evidence_class,
        "evidence_ids": [
            "ev-{}-perf.macro_f1".format(event_id),
            "ev-{}-perf.accuracy".format(event_id),
        ],
        "performance": {"macro_f1": 0.2243, "static_macro_f1": 0.2243},
        "input_drift": {
            "status": "OBSERVED", "n_rows": 160, "n_features": 4,
            "top_features": [{"feature": "f0", "mean": 2.55,
                              "abs_mean": 2.55, "std": 1.13}],
        },
        "diagnosis_sha256": "5" * 64,
    }


def row(*, macro_f1: float = 0.2243, judgeable: bool = True,
        with_breakdown: bool = True) -> Dict[str, Any]:
    """合成分类事件评分行（与 r5 合成夹具同结构：4 类 + 混淆矩阵）。"""
    labels = ["class1", "class2", "class3", "class4"]
    matrix = [[9, 31, 0, 0], [0, 4, 31, 0], [0, 0, 9, 33], [28, 0, 0, 15]]
    per_class = []
    for index, name in enumerate(labels):
        per_class.append({"class": name, "support": 40,
                          "recall": 0.25, "precision": 0.25, "f1": 0.25,
                          "misclassified": 30})
    e2 = {"display": {"primary": macro_f1, "metric": "macro_f1_fixed6",
                      "support": 160, "accuracy": 0.2313},
          "macro_f1_fixed6": macro_f1, "n_samples": 160}
    e0 = json.loads(json.dumps(e2))
    e0["display"] = dict(e2["display"], primary=macro_f1)
    packed = {
        "event_id": "syn5-dev-01", "unit_id": "syn5-unit-01",
        "arrival_order": 1, "role": "dev_stream", "judgeable": judgeable,
        "availability": "AVAILABLE" if judgeable else "ABSENT",
        "n_samples": 160, "scores": {"E0": e0, "E2": e2},
        "supports": {"E0": {"n": 160, "units": 1, "unit_kind": "batch"},
                     "E2": {"n": 160, "units": 1, "unit_kind": "batch"}},
    }
    if with_breakdown and judgeable:
        packed["misclassification"] = {
            "E0": {"labels": labels, "confusion_matrix": matrix,
                   "per_class": [], "n_samples": 160, "n_errors": 123,
                   "error_rate": 0.7688, "top_confusions": []},
            "E2": {"labels": labels, "confusion_matrix": matrix,
                   "per_class": per_class, "n_samples": 160,
                   "n_errors": 123, "error_rate": 0.7688,
                   "top_confusions": [
                       {"true": "class3", "pred": "class4", "count": 33},
                       {"true": "class1", "pred": "class2", "count": 31},
                       {"true": "class2", "pred": "class3", "count": 31},
                       {"true": "class4", "pred": "class1", "count": 28}]},
        }
    return packed


def history(count: int = 1) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for order in range(1, count + 1):
        e2 = {"display": {"primary": 0.2 + 0.05 * order,
                          "metric": "macro_f1_fixed6", "support": 160}}
        e0 = json.loads(json.dumps(e2))
        rows.append({"event_id": "syn5-dev-{:02d}".format(order),
                     "arrival_order": order, "role": "dev_stream",
                     "judgeable": True, "scores": {"E0": e0, "E2": e2}})
    return rows


def live_budget(*, candidates_used: int = 0, promotions_used: int = 0,
                call_limit: int = 3, token_limit: int = 6000
                ) -> Dict[str, Any]:
    return {"limits": {"max_total_candidates": 1, "max_promotions": 1,
                       "max_rollbacks": 1, "max_qwen_calls": call_limit,
                       "max_qwen_tokens": token_limit},
            "used": {"candidates": candidates_used,
                     "promotions": promotions_used, "rollbacks": 0}}


def menu(config: Mapping[str, Any]) -> Dict[str, Any]:
    return dict(config.get("decision") or {})


def candidate_context(rejected: bool = True) -> Dict[str, Any]:
    if not rejected:
        return {"candidates": [], "promotions": []}
    return {
        "candidates": [{
            "candidate_id": "cand-A-1-1",
            "trained_after_event": "syn5-dev-01",
            "status": "REJECTED", "preset": {"preset_id": "synthetic-preset"},
            "gate_decision": "REJECT",
            "gate_verdict": {"decision": "REJECT",
                             "reason_code": "GATE_NO_MATERIAL_IMPROVEMENT",
                             "detail": {"delta_macro_f1": -0.91}},
            "fit_sample_count": 360}],
        "promotions": [],
    }


class _StubProvider:
    """零网络 Provider：记录证据包，返回固定合法提案。"""

    def __init__(self, decision: str = "KEEP") -> None:
        self.decision = decision
        self.usage = {"calls": 0, "http_attempts": 0, "prompt_tokens": 0,
                      "output_tokens": 0, "total_tokens": 0, "calls_log": []}
        self.evidence_packs: List[Dict[str, Any]] = []
        self.network_calls = 0

    def readiness(self, *, live_enabled: Optional[bool] = None
                  ) -> Dict[str, Any]:
        return {"ready": True, "live_enabled": bool(live_enabled),
                "interpreter_present": True, "bridge_present": True,
                "model_id": "stub-qwen", "backend": "native_sdk"}

    def sanitized_config(self) -> Dict[str, Any]:
        return {"model_id": "stub-qwen", "backend": "native_sdk",
                "credentials": "not loaded"}

    def propose(self, *, evidence_pack: Mapping[str, Any],
                menu: Mapping[str, Any],
                system_prompt: Optional[str] = None) -> Dict[str, Any]:
        self.evidence_packs.append(json.loads(json.dumps(evidence_pack)))
        self.network_calls += 1
        self.usage = {"calls": self.network_calls, "http_attempts":
                      self.network_calls, "prompt_tokens": 600 * self.network_calls,
                      "output_tokens": 100 * self.network_calls,
                      "total_tokens": 700 * self.network_calls,
                      "calls_log": []}
        evidence_ids = [str(item) for item in
                        evidence_pack.get("evidence_ids") or []][:1]
        return {"status": "PROPOSED", "reason_code": "OK",
                "proposal": {"decision": self.decision,
                             "preset_id": (list(menu.get("menu_presets")
                                                or [])[0]
                                           if self.decision == "TRAIN" else None),
                             "evidence_ids": evidence_ids,
                             "reason": "stub proposal"},
                "usage": self.usage, "finish_reason": "stop",
                "text_sha256": "d" * 64, "text_length": 80,
                "model_id": "stub-qwen"}


def make_engine(provider: _StubProvider, *,
                config: Optional[Mapping[str, Any]] = None,
                max_evidence_tokens: Optional[int] = None
                ) -> LiveQwenDecisionEngine:
    return LiveQwenDecisionEngine(
        config=dict(config or load_r5_config()), provider=provider,
        max_evidence_tokens=max_evidence_tokens,
        live_enabled=True, real_evidence_authorized=False)


class OpportunityCostTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_r5_config()

    def test_r5_config_sha_frozen(self) -> None:
        self.assertEqual(R5_CONFIG_SHA256, EXPECTED_R5_CONFIG_SHA256)

    def test_events_total_from_config_only(self) -> None:
        engine = make_engine(_StubProvider())
        pack = engine.build_evidence_pack(
            task_key="A", event=event(1), diagnosis=diagnosis(),
            row=row(), menu=menu(self.config), history=history(1),
            live_budget=live_budget(), candidate_context=candidate_context(False))
        cost = pack["opportunity_cost"]
        self.assertEqual(cost["events_total"], 5)
        self.assertEqual(cost["events_scored"], 1)
        self.assertEqual(cost["events_remaining"], 4)
        self.assertEqual(cost["remaining_candidates"], 1)
        self.assertEqual(cost["remaining_promotions"], 1)
        # 训练→下一事件门控→再下一事件生效
        self.assertEqual(cost["train_now"],
                         {"gate": 2, "effective": 3,
                          "future": 3, "cand_left": 0})
        self.assertEqual(cost["wait_one_event"],
                         {"gate": 3, "effective": 4,
                          "future": 2, "cand_left": 0})

    def test_no_events_config_gives_null_horizon(self) -> None:
        config = load_r5_config()
        config.pop("events")
        engine = make_engine(_StubProvider(), config=config)
        pack = engine.build_evidence_pack(
            task_key="A", event=event(2), diagnosis=diagnosis(),
            row=row(), menu=menu(config), history=history(2),
            live_budget=live_budget(candidates_used=1),
            candidate_context=candidate_context())
        cost = pack["opportunity_cost"]
        self.assertIsNone(cost["events_total"])
        self.assertIsNone(cost["events_remaining"])
        self.assertEqual(cost["events_scored"], 2)
        self.assertEqual(cost["remaining_candidates"], 0)
        self.assertEqual(cost["train_now"]["gate"], 3)
        self.assertEqual(cost["train_now"]["effective"], 4)
        self.assertIsNone(cost["train_now"]["future"])
        self.assertEqual(cost["train_now"]["cand_left"], 0)

    def test_budget_used_reduces_remaining_candidates(self) -> None:
        engine = make_engine(_StubProvider())
        pack = engine.build_evidence_pack(
            task_key="A", event=event(2), diagnosis=diagnosis(),
            row=row(), menu=menu(self.config), history=history(2),
            live_budget=live_budget(candidates_used=1),
            candidate_context=candidate_context())
        cost = pack["opportunity_cost"]
        self.assertEqual(cost["remaining_candidates"], 0)
        self.assertEqual(cost["train_now"]["cand_left"], 0)
        self.assertEqual(cost["wait_one_event"]["cand_left"], 0)

    def test_last_event_has_no_future_window(self) -> None:
        engine = make_engine(_StubProvider())
        pack = engine.build_evidence_pack(
            task_key="A", event=event(5), diagnosis=diagnosis(),
            row=row(), menu=menu(self.config), history=history(5),
            live_budget=live_budget(candidates_used=0),
            candidate_context=candidate_context())
        cost = pack["opportunity_cost"]
        self.assertEqual(cost["events_scored"], 5)
        self.assertEqual(cost["events_remaining"], 0)
        # 末事件后训练会被执行器跳过（无未来事件可门控）：候选不消耗。
        self.assertIsNone(cost["train_now"]["gate"])
        self.assertIsNone(cost["train_now"]["effective"])
        self.assertEqual(cost["train_now"]["future"], 0)
        self.assertEqual(cost["train_now"]["cand_left"], 1)
        self.assertIsNone(cost["wait_one_event"]["gate"])

    def test_penultimate_event_wait_window_empty(self) -> None:
        engine = make_engine(_StubProvider())
        pack = engine.build_evidence_pack(
            task_key="A", event=event(4), diagnosis=diagnosis(),
            row=row(), menu=menu(self.config), history=history(4),
            live_budget=live_budget(candidates_used=0),
            candidate_context=candidate_context())
        cost = pack["opportunity_cost"]
        # train_now 可在事件 5 门控、但无再下一事件可生效 → effective=null。
        self.assertEqual(cost["train_now"]["gate"], 5)
        self.assertIsNone(cost["train_now"]["effective"])
        self.assertEqual(cost["train_now"]["future"], 0)
        # wait 在事件 5 训练需要事件 6 门控 → 不可行。
        self.assertIsNone(cost["wait_one_event"]["gate"])
        self.assertEqual(cost["wait_one_event"]["cand_left"], 1)


class EvidencePackV2ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.config = load_r5_config()

    def test_schema_upgraded_and_legacy_fields_preserved(self) -> None:
        engine = make_engine(_StubProvider())
        pack = engine.build_evidence_pack(
            task_key="A", event=event(1), diagnosis=diagnosis(),
            row=row(), menu=menu(self.config), history=history(1),
            live_budget=live_budget(), candidate_context=candidate_context(False))
        self.assertEqual(EVIDENCE_SCHEMA, "zxe-live-qwen-evidence/2.0")
        self.assertEqual(pack["schema"], EVIDENCE_SCHEMA)
        for key in ("pack_id", "task_key", "event_id", "event_index",
                    "evidence_class", "data_scope", "performance",
                    "input_drift", "trigger_hint", "diagnosis",
                    "event_history", "candidate_history", "budget_remaining",
                    "opportunity_cost", "menu", "evidence_ids",
                    "_token_estimate"):
            self.assertIn(key, pack)
        # 既有字段内容语义不变（抽查）
        budget = pack["budget_remaining"]
        self.assertEqual(budget["candidates_used"], 0)
        self.assertEqual(budget["candidates_limit"], 1)
        self.assertEqual(pack["menu"]["actions"], ["KEEP", "TRAIN"])
        self.assertEqual(pack["menu"]["presets"][0]["preset_id"],
                         "synthetic-preset")
        self.assertEqual(pack["performance"]["misclassification"]["source"],
                         "sealed_predictions")

    def test_propose_path_pack_token_estimate_within_900(self) -> None:
        provider = _StubProvider(decision="KEEP")
        engine = make_engine(provider)
        result = engine.propose(
            task_key="A", event=event(3), diagnosis=diagnosis(),
            row=row(), menu=menu(self.config), history=history(3),
            live_budget=live_budget(candidates_used=1),
            candidate_context=candidate_context(),
            source_identity={"kind": "synthetic_live_source",
                             "synthetic": True, "origin": "runtime"})
        self.assertEqual(result.get("decision"), "KEEP")
        call = engine.calls[0]
        pack = provider.evidence_packs[0]
        self.assertEqual(call["pack_token_estimate"],
                         pack["_token_estimate"])
        self.assertLessEqual(call["pack_token_estimate"], 900)
        self.assertLessEqual(estimate_tokens(pack), 900)
        self.assertIn("opportunity_cost", pack)

    def test_fit_pack_compression_keeps_opportunity_cost(self) -> None:
        # 强制压缩路径：代表 e3 规模的证据包在 900 上限附近触发既有压缩，
        # opportunity_cost 必须保留（不因压缩被删）。
        large = row()
        large["misclassification"]["E2"]["per_class"] = [
            {"class": "class{}".format(i), "support": 40 - i,
             "recall": 0.25, "precision": 0.25, "f1": 0.25,
             "misclassified": 30} for i in range(1, 5)]
        pack = make_engine(_StubProvider()).build_evidence_pack(
            task_key="A", event=event(3), diagnosis=diagnosis(),
            row=large, menu=menu(self.config), history=history(3),
            live_budget=live_budget(candidates_used=1),
            candidate_context=candidate_context())
        self.assertLessEqual(pack["_token_estimate"], 900)
        cost = pack["opportunity_cost"]
        self.assertEqual(cost["events_total"], 5)
        self.assertEqual(cost["train_now"]["gate"], 4)

    def test_real_evidence_still_fail_closed(self) -> None:
        provider = _StubProvider(decision="KEEP")
        engine = make_engine(provider)
        result = engine.propose(
            task_key="A", event=event(1),
            diagnosis=diagnosis(evidence_class="A_SIMULATED"), row=row(),
            menu=menu(self.config), history=history(1),
            live_budget=live_budget(), candidate_context=candidate_context(),
            source_identity={"kind": "gas_two_phase_real_source",
                             "synthetic": False, "origin": "runtime"})
        self.assertEqual(result["reason_code"],
                         "EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED")
        self.assertEqual(provider.network_calls, 0)
        self.assertFalse(engine.calls)


if __name__ == "__main__":
    unittest.main()
