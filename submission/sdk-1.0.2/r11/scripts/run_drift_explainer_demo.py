"""T9 证据解释器离线运行入口（零网络）。

- 四场景模拟（外加 2 个负向/边界场景）：
  ① 正常归因；② 引用无效证据被拒；③ 反馈缺失只能标 evidence_gaps；④ Provider 超时→规则回落；
  ⑤ 缺标签下声称性能退化被拒；⑥ 质量通道失败不得建议训练。
- 若 T8（drift-attrib）已产出 diagnosis（outputs/experiments/d2-diagnosis/<run-id>/index.json），
  追加 batch5→batch6 真实证据解释链（A_SIMULATED 输入 + MockProvider，零网络），
  解释引用 T8 evidence ID，并记录「甲苯误报为乙醛」与「物理解释待验证」缺口。
- 产物：outputs/experiments/d2-explain/<run-id>/
  result.json / checks.json / config_snapshot.json / README.md
  scenarios/<id>/{explanation.json,evidence_pack.json,validation.json}
  audit/explanations.jsonl
  platform/{receipts,validation}.json   # MOCK_PLATFORM，仅模拟
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.adapters.llm.mock_provider import (  # noqa: E402
    MockProvider,
    sha256_text,
)
from zhixun_engine.harness.authority import canonical_json  # noqa: E402
from zhixun_engine.harness.decision_policy import (  # noqa: E402
    DecisionAuditLog,
    EvidenceWhitelist,
    PlatformReceiptValidator,
)
from zhixun_engine.harness.drift_explainer import (  # noqa: E402
    CODE_INVALID_EVIDENCE,
    CODE_OK,
    CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS,
    CODE_PROVIDER_TIMEOUT,
    CODE_QUALITY_BLOCK_TRAINING,
    DiagnosisEvidenceBuilder,
    DriftExplainer,
    ExplanationBundle,
    ExplanationError,
    build_synthetic_context,
    build_synthetic_diagnosis,
    load_explanation_bundle,
    load_t8_batches,
    validate_explanation_bundle,
)
from zhixun_engine.harness.decision_policy import load_decision_bundle  # noqa: E402

EVIDENCE_CLASS_SYNTHETIC = "SYNTHETIC_ONLY"
EVIDENCE_CLASS_REAL_INPUT = "A_SIMULATED"
EVIDENCE_CLASS_MOCK_PLATFORM = "MOCK_PLATFORM"

SYNTHETIC_SCENARIOS: List[Dict[str, Any]] = [
    {
        "scenario_id": "normal-attribution",
        "variant": "degraded_labels",
        "mock": "explain_normal_update",
        "context": build_synthetic_context(allow_update=True, candidates_remaining=2),
        "expected": {"accepted": True, "action": "UPDATE",
                     "fallback_code": None},
    },
    {
        "scenario_id": "invalid-evidence-rejected",
        "variant": "degraded_labels",
        "mock": "explain_invalid_evidence",
        "context": build_synthetic_context(allow_update=True, candidates_remaining=2),
        "expected": {"accepted": False, "fallback_code": CODE_INVALID_EVIDENCE},
    },
    {
        "scenario_id": "feedback-missing-gaps",
        "variant": "unlabeled",
        "mock": "explain_unlabeled",
        "context": build_synthetic_context(allow_update=False, candidates_remaining=2),
        "expected": {"accepted": True, "action": "KEEP",
                     "fallback_code": None,
                     "required_gap_phrase": "缺性能通道证据：需获准反馈后评分",
                     "no_performance_claims": True},
    },
    {
        "scenario_id": "feedback-missing-negative-claim",
        "variant": "unlabeled",
        "mock": "explain_unlabeled_claim",
        "context": build_synthetic_context(allow_update=False, candidates_remaining=2),
        "expected": {"accepted": False,
                     "fallback_code": CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS},
    },
    {
        "scenario_id": "provider-timeout-fallback",
        "variant": "degraded_labels",
        "mock": "timeout",
        "context": build_synthetic_context(allow_update=True, candidates_remaining=2),
        "expected": {"accepted": False, "fallback_code": CODE_PROVIDER_TIMEOUT},
    },
    {
        "scenario_id": "quality-fail-blocks-training",
        "variant": "quality_fail",
        "mock": "explain_normal_update",
        "context": build_synthetic_context(allow_update=True, candidates_remaining=2),
        "expected": {"accepted": False, "fallback_code": CODE_QUALITY_BLOCK_TRAINING},
    },
]


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rel_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return str(Path(path)).replace("\\", "/")


def write_json(path: Path, payload: Any) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return {"path": rel_path(path),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def add_check(checks: List[Dict[str, Any]], check_id: str, ok: bool,
              detail: str, evidence: Optional[Mapping[str, Any]] = None) -> None:
    checks.append({"check_id": check_id, "ok": bool(ok), "detail": detail,
                   "evidence": dict(evidence or {})})


def _strip_volatile(node: Any) -> Any:
    volatile = {"at", "recorded_at", "audit_seq", "record_sha256", "created_at",
                "issued_at", "decision_id", "explanation_id", "latency_ms"}
    if isinstance(node, Mapping):
        return {key: _strip_volatile(value) for key, value in node.items()
                if key not in volatile}
    if isinstance(node, list):
        return [_strip_volatile(item) for item in node]
    return node


def _scenario_digest(result: Mapping[str, Any]) -> str:
    payload = {
        "scenario_id": result.get("scenario_id"),
        "record": {key: value for key, value in result.get("record", {}).items()
                   if key not in ("explanation",)},
        "explanation": result.get("record", {}).get("explanation"),
        "pack_sha256": result.get("pack_sha256"),
        "provider_calls": result.get("provider_calls"),
    }
    return sha256_text(canonical_json(_strip_volatile(payload)))


def _run_scenario(bundle: ExplanationBundle, spec: Mapping[str, Any],
                  run_dir: Path, run_id: str,
                  audit_path: Path) -> Dict[str, Any]:
    scenario_id = str(spec["scenario_id"])
    diagnosis = build_synthetic_diagnosis(str(spec["variant"]))
    context = spec.get("context")
    provider = MockProvider(scenarios=[str(spec["mock"])])
    audit_log = DecisionAuditLog(audit_path, run_id=scenario_id,
                                 evidence_class=EVIDENCE_CLASS_SYNTHETIC)
    explainer = DriftExplainer(bundle, provider, run_id=run_id,
                               audit_log=audit_log,
                               evidence_class=EVIDENCE_CLASS_SYNTHETIC)
    record = explainer.explain(diagnosis, scenario_id=scenario_id,
                               context=context)
    scenario_dir = run_dir / "scenarios" / scenario_id
    builder = DiagnosisEvidenceBuilder(bundle)
    pack: Optional[Dict[str, Any]] = None
    try:
        pack, _, _ = builder.build(diagnosis, context=context)
        write_json(scenario_dir / "evidence_pack.json", pack)
    except ExplanationError as exc:  # 诊断本身不可用时也应留痕
        write_json(scenario_dir / "evidence_pack_error.json",
                   {"code": exc.code, "message": exc.message,
                    "detail": exc.detail})
    record_for_file = {key: value for key, value in record.items()}
    write_json(scenario_dir / "explanation.json", record_for_file)
    write_json(scenario_dir / "validation.json", {
        "scenario_id": scenario_id,
        "explanation_id": record.get("explanation_id"),
        "source": record.get("source"),
        "reason_code": record.get("reason_code"),
        "validation": record.get("validation"),
        "permission": record.get("permission"),
        "fallback": record.get("fallback"),
        "promotion_performed": record.get("promotion_performed"),
        "execution_performed": record.get("execution_performed"),
    })
    return {
        "scenario_id": scenario_id,
        "kind": "synthetic",
        "variant": spec.get("variant"),
        "expected": dict(spec.get("expected") or {}),
        "record": record,
        "pack": pack,
        "pack_sha256": (sha256_text(canonical_json(pack)) if pack else None),
        "provider_calls": provider.call_count,
        "mock_scenario": spec.get("mock"),
    }


def discover_t8_root(repo_root: Path,
                     explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        return candidate.resolve() if candidate.is_dir() else None
    root = repo_root / "outputs" / "experiments" / "d2-diagnosis"
    if not root.is_dir():
        return None
    candidates = [item for item in root.glob("*") if item.is_dir()
                  and (item / "index.json").is_file()]
    return sorted(candidates)[-1] if candidates else None


def _run_real_chain(bundle: ExplanationBundle, t8_root: Path, run_dir: Path,
                    run_id: str, audit_path: Path) -> Dict[str, Any]:
    loaded = load_t8_batches(t8_root, ("gas.batch5", "gas.batch6"))
    units = sorted(loaded["batches"].keys(),
                   key=lambda unit: loaded["batches"][unit].get(
                       "arrival_order") or 0)
    results: List[Dict[str, Any]] = []
    history: Dict[str, Any] = {}
    for index, unit_id in enumerate(units):
        batch = loaded["batches"][unit_id]
        diagnosis = batch["diagnosis"]
        evidence_class = str(diagnosis.get("evidence_class")
                             or EVIDENCE_CLASS_REAL_INPUT)
        allow_update = index == 0
        candidates_remaining = 2 if allow_update else 0
        context = build_synthetic_context(allow_update=allow_update,
                                          candidates_remaining=candidates_remaining)
        context["data_scope"]["fit_eligible_events"] = [
            str(item) for item in
            (loaded.get("event_order") or [])][:index + 1] or [
            str(batch.get("event_id") or "gas-mlp-dev")]
        provider = MockProvider(scenarios=["explain_normal"])
        audit_log = DecisionAuditLog(audit_path, run_id="real-" + unit_id,
                                     evidence_class=evidence_class)
        explainer = DriftExplainer(bundle, provider, run_id=run_id,
                                   audit_log=audit_log,
                                   evidence_class=evidence_class)
        record = explainer.explain(
            diagnosis, scenario_id="t8-{}-explain".format(unit_id),
            context=context, history_evidence=history or None,
            diagnosis_path=str(batch["diagnosis_path"]))
        scenario_id = "t8-{}-explain".format(unit_id)
        scenario_dir = run_dir / "scenarios" / "real" / unit_id
        builder = DiagnosisEvidenceBuilder(bundle)
        pack = None
        try:
            pack, _, _ = builder.build(diagnosis, context=context,
                                       history_evidence=history or None)
            write_json(scenario_dir / "evidence_pack.json", pack)
        except ExplanationError as exc:
            write_json(scenario_dir / "evidence_pack_error.json",
                       {"code": exc.code, "message": exc.message})
        write_json(scenario_dir / "explanation.json", record)
        write_json(scenario_dir / "validation.json", {
            "scenario_id": scenario_id,
            "explanation_id": record.get("explanation_id"),
            "source": record.get("source"),
            "reason_code": record.get("reason_code"),
            "validation": record.get("validation"),
            "permission": record.get("permission"),
            "fallback": record.get("fallback"),
        })
        explanation = record.get("explanation") or {}
        binding = {
            "t8_run_id": loaded.get("t8_run_id"),
            "unit_id": unit_id,
            "event_id": batch.get("event_id"),
            "diagnosis_path": rel_path(Path(batch["diagnosis_path"])),
            "diagnosis_sha256": batch.get("diagnosis_sha256"),
            "evidence_ids": list(explanation.get("evidence_ids") or []),
            "registry_evidence_ids": list(batch.get("registry_evidence_ids")
                                          or batch.get("evidence_ids") or []),
            "explanation_id": record.get("explanation_id"),
        }
        write_json(scenario_dir / "t8_binding.json", binding)
        result = {
            "scenario_id": scenario_id,
            "kind": "real_t8",
            "unit_id": unit_id,
            "t8_run_id": loaded.get("t8_run_id"),
            "diagnosis": diagnosis,
            "record": record,
            "pack": pack,
            "pack_sha256": (sha256_text(canonical_json(pack)) if pack else None),
            "provider_calls": provider.call_count,
            "binding": binding,
            "evidence_class": evidence_class,
        }
        results.append(result)
        history = dict(batch.get("evidence_registry") or {})
    return {
        "t8_run_id": loaded.get("t8_run_id"),
        "t8_run_dir": loaded.get("run_dir"),
        "t8_run_dir_rel": rel_path(Path(loaded.get("run_dir") or ".")),
        "index_sha256": loaded.get("index_sha256"),
        "registry_sha256": loaded.get("evidence_registry_sha256"),
        "results": results,
        "binding_count": sum(1 for result in results
                             if result.get("binding")),
    }


def _build_platform_receipts(bundle: ExplanationBundle,
                             scenario_results: Sequence[Mapping[str, Any]],
                             run_dir: Path) -> Dict[str, Any]:
    contract = bundle.decision_bundle.platform_contract
    validator = PlatformReceiptValidator(
        contract, mock_profile=bundle.decision_bundle.mock_profile,
        formal_profile=bundle.decision_bundle.formal_profile)
    receipts: List[Dict[str, Any]] = []
    validations: List[Dict[str, Any]] = []
    attempt = 0
    for result in scenario_results:
        record = result.get("record") or {}
        for phase in ("DECISION_SUBMIT", "ACK"):
            attempt += 1
            payload = {
                "scenario_id": result.get("scenario_id"),
                "explanation_id": record.get("explanation_id"),
                "source": record.get("source"),
                "reason_code": record.get("reason_code"),
                "evidence_ids": (record.get("explanation") or {}).get(
                    "evidence_ids") or [],
                "model_visible_pack_sha256": record.get("model_visible_pack", {}).get(
                    "sha256"),
            }
            receipt = validator.make_mock_receipt(
                phase=phase,
                batch_id=str(result.get("unit_id")
                             or result.get("scenario_id") or "synthetic"),
                round_index=int((record.get("diagnosis_source") or {}).get(
                    "batch", {}).get("arrival_order") or 1),
                payload=payload, status="ACCEPTED", attempt=attempt,
                note="T9 解释器本地模拟回执（非正式 ACK）")
            receipts.append(receipt)
            validations.append(validator.validate(receipt))
    platform_dir = run_dir / "platform"
    write_json(platform_dir / "receipts.json", {"mock_receipts": receipts})
    write_json(platform_dir / "validation.json", {
        "mock_validations": validations,
        "note": "全部为 MOCK_PLATFORM；本轮不产生 PLATFORM 证据"})
    return {"mock_receipts": receipts, "mock_validations": validations}


def _no_forbidden_keys(node: Any, whitelist: EvidenceWhitelist,
                       path: str = "$") -> List[str]:
    hits: List[str] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            child = "{}.{}".format(path, key)
            if whitelist.is_forbidden(str(key)):
                hits.append(child)
            hits.extend(_no_forbidden_keys(value, whitelist, child))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            hits.extend(_no_forbidden_keys(item, whitelist,
                                           "{}[{}]".format(path, index)))
    return hits


def _contains_any(texts: Sequence[str], tokens: Sequence[str]) -> bool:
    return any(any(token in text for token in tokens) for text in texts)


def collect_checks(bundle: ExplanationBundle,
                   synthetic_results: Sequence[Mapping[str, Any]],
                   real_chain: Mapping[str, Any],
                   platform_checks: Mapping[str, Any],
                   determinism_checks: Mapping[str, Any],
                   *, allow_missing_t8: bool = False) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    for item in validate_explanation_bundle(bundle):
        add_check(checks, "config_" + item["check_id"], item["ok"],
                  item["detail"], item.get("evidence"))
    by_id = {result["scenario_id"]: result
             for result in synthetic_results}

    def record_of(scenario_id: str) -> Mapping[str, Any]:
        return (by_id.get(scenario_id) or {}).get("record") or {}

    def expected_matches(scenario_id: str) -> List[str]:
        result = by_id.get(scenario_id) or {}
        expected = result.get("expected") or {}
        record = result.get("record") or {}
        problems: List[str] = []
        accepted = record.get("source") == "MODEL"
        if bool(expected.get("accepted")) != accepted:
            problems.append("accepted 期望 {} 实际 source={}".format(
                expected.get("accepted"), record.get("source")))
        fallback_code = (record.get("fallback") or {}).get("code")
        if expected.get("fallback_code") != fallback_code:
            problems.append("fallback_code 期望 {} 实际 {}".format(
                expected.get("fallback_code"), fallback_code))
        action = str(((record.get("explanation") or {}).get(
            "suggested_action") or {}).get("action"))
        if expected.get("action") and expected["action"] != action:
            problems.append("action 期望 {} 实际 {}".format(
                expected["action"], action))
        phrase = expected.get("required_gap_phrase")
        if phrase:
            gaps = [str(item.get("description")) for item in
                    ((record.get("explanation") or {}).get("evidence_gaps") or [])]
            if not any(phrase in item for item in gaps):
                problems.append("缺少必需缺口短语: {}".format(phrase))
        return problems

    add_check(checks, "synthetic_scenarios_complete",
              len(synthetic_results) >= 4 and len(by_id) == len(SYNTHETIC_SCENARIOS),
              "四场景（外加负向/边界）均实际运行",
              {"scenarios": sorted(by_id)})
    for scenario_id in ("normal-attribution", "invalid-evidence-rejected",
                        "feedback-missing-gaps",
                        "feedback-missing-negative-claim",
                        "provider-timeout-fallback",
                        "quality-fail-blocks-training"):
        problems = expected_matches(scenario_id)
        add_check(checks, "scenario_" + scenario_id, not problems,
                  "场景预期结果与实际一致", {"problems": problems,
                                            "reason_code": record_of(
                                                scenario_id).get("reason_code")})

    normal = record_of("normal-attribution")
    normal_explanation = normal.get("explanation") or {}
    add_check(checks, "normal_attribution_content",
              bool(normal_explanation.get("observed_changes"))
              and bool(normal_explanation.get("possible_causes"))
              and bool(normal_explanation.get("evidence_ids"))
              and bool(normal_explanation.get("evidence_gaps")),
              "正常归因给出变化/原因/证据 ID/缺口",
              {"observed": len(normal_explanation.get("observed_changes") or []),
               "causes": len(normal_explanation.get("possible_causes") or []),
               "evidence_ids": normal_explanation.get("evidence_ids")})
    add_check(checks, "normal_action_permission_ok",
              bool((normal.get("permission") or {}).get("allowed")),
              "正常场景动作建议通过许可（触发/门控/预算/数据范围）",
              {"permission": normal.get("permission")})
    invalid = record_of("invalid-evidence-rejected")
    add_check(checks, "invalid_evidence_rejected",
              invalid.get("source") == "RULE_FALLBACK"
              and (invalid.get("fallback") or {}).get("code") == CODE_INVALID_EVIDENCE
              and not bool(invalid.get("promotion_performed")),
              "引用无效证据被拒绝并回落规则解释",
              {"reason_code": invalid.get("reason_code"),
               "fallback": invalid.get("fallback")})
    unlabeled = record_of("feedback-missing-gaps")
    unlabeled_texts = [str(item.get("description"))
                       for key in ("observed_changes", "possible_causes")
                       for item in ((unlabeled.get("explanation") or {}).get(key) or [])]
    add_check(checks, "feedback_missing_no_performance_claim",
              unlabeled.get("source") == "MODEL"
              and not _contains_any(unlabeled_texts,
                                    ("性能退化", "精确率", "precision_c4",
                                     "false_alarm_rate_c4", "macro_f1")),
              "反馈缺失场景不声称性能退化/指标下降",
              {"texts": unlabeled_texts})
    negative = record_of("feedback-missing-negative-claim")
    add_check(checks, "feedback_missing_negative_claim_rejected",
              negative.get("source") == "RULE_FALLBACK"
              and (negative.get("fallback") or {}).get("code")
              == CODE_PERFORMANCE_CLAIM_WITHOUT_LABELS,
              "缺标签时声称性能退化被语义校验拒绝",
              {"fallback": negative.get("fallback")})
    timeout_record = record_of("provider-timeout-fallback")
    add_check(checks, "provider_timeout_rule_fallback",
              (timeout_record.get("fallback") or {}).get("code")
              == CODE_PROVIDER_TIMEOUT
              and (timeout_record.get("fallback") or {}).get(
                  "rule_explanation_validation", {}).get("ok") is True,
              "Provider 超时回落规则解释且规则解释自身通过校验",
              {"fallback": timeout_record.get("fallback")})
    quality_record = record_of("quality-fail-blocks-training")
    add_check(checks, "quality_failure_blocks_training",
              (quality_record.get("fallback") or {}).get("code")
              == CODE_QUALITY_BLOCK_TRAINING,
              "质量通道失败时训练建议被拒（异常处置）",
              {"fallback": quality_record.get("fallback")})
    add_check(checks, "metric_naming_frozen",
              all(not any(error.get("code") == "METRIC_NAMING_INCONSISTENT"
                          for error in ((result.get("record") or {}).get(
                              "validation", {}).get("semantics", {}).get(
                                  "errors") or []))
                  for result in synthetic_results),
              "所有解释文本引用 c4 指标时使用冻结名（占比/精确率/误报率不混淆）",
              {})
    all_records = [result["record"] for result in synthetic_results]
    add_check(checks, "explanation_no_promotion_no_execution",
              all(record.get("promotion_performed") is False
                  and record.get("execution_performed") is False
                  for record in all_records)
              and all("executor" not in record for record in all_records),
              "解释器不执行训练/不晋升（promotion_performed=false）",
              {"records": len(all_records)})
    whitelist = EvidenceWhitelist(bundle.decision_bundle.whitelist)
    leak_hits: List[str] = []
    for result in synthetic_results:
        if result.get("pack"):
            leak_hits.extend(_no_forbidden_keys(result["pack"], whitelist))
    add_check(checks, "f10_no_forbidden_evidence", not leak_hits,
              "模型可见证据包无 labels/per_sample/raw_features/gate_labels 等字段",
              {"hits": leak_hits[:10]})
    add_check(checks, "zero_network",
              all((result.get("record") or {}).get("provider", {}).get("route")
                  in (None, "MOCK_PROVIDER")
                  for result in synthetic_results)
              and all(result.get("provider_calls") >= 1
                      for result in synthetic_results),
              "全部解释由 MockProvider 生成（零网络请求）",
              {"provider_calls": {result["scenario_id"]: result["provider_calls"]
                                  for result in synthetic_results}})
    audit_paths = []
    add_check(checks, "audit_records_present",
              all(str((record.get("record_sha256") or "")).strip()
                  for record in all_records),
              "每条解释记录含 record_sha256，写入审计 JSONL",
              {"audit_count": len(all_records)})
    mock_validations = platform_checks.get("mock_validations") or []
    add_check(checks, "platform_mock_receipts_valid",
              bool(mock_validations) and all(
                  item.get("ok") and item.get("mock_evidence")
                  for item in mock_validations),
              "解释决策/ACK 的 MOCK_PLATFORM 回执全部通过契约校验",
              {"receipts": len(mock_validations)})
    add_check(checks, "no_platform_formal_evidence",
              not any(item.get("formal_evidence") for item in mock_validations),
              "本轮不产生 PLATFORM 正式证据", {})
    add_check(checks, "deterministic_replay",
              bool(determinism_checks.get("all_equal")),
              "同输入/同场景重放后解释记录摘要一致（去时间戳）",
              {"digests": determinism_checks.get("digests"),
               "problems": determinism_checks.get("problems")})

    real_results = real_chain.get("results") or []
    if real_chain.get("status") == "PENDING_T8":
        add_check(checks, "t8_real_chain", bool(allow_missing_t8),
                  "T8 真实诊断尚未产出，真实证据解释链待补"
                  + ("（并行开发模式允许缺失）" if allow_missing_t8 else ""),
                  {"t8_run_dir": real_chain.get("t8_run_dir")})
    else:
        binding_ok = all(
            binding.get("evidence_ids") and binding.get("diagnosis_sha256")
            for binding in [result.get("binding") or {} for result in real_results])
        add_check(checks, "t8_real_chain", len(real_results) >= 1 and binding_ok,
                  "至少 1 条 T8 真实诊断解释链，且绑定 diagnosis sha256/T8 evidence ID",
                  {"t8_run_id": real_chain.get("t8_run_id"),
                   "units": [result.get("unit_id") for result in real_results],
                   "bindings": [result.get("binding") for result in real_results]})
        batch6 = next((result for result in real_results
                       if result.get("unit_id") == "gas.batch6"), None)
        if batch6 is not None:
            explanation = (batch6.get("record") or {}).get("explanation") or {}
            observed_texts = [str(item.get("description")) for item in
                              (explanation.get("observed_changes") or [])]
            cause_texts = [str(item.get("description")) for item in
                           (explanation.get("possible_causes") or [])]
            gap_texts = [str(item.get("description")) for item in
                         (explanation.get("evidence_gaps") or [])]
            add_check(checks, "t8_batch6_toluene_misclassification",
                      _contains_any(observed_texts + cause_texts, ("甲苯", "class6"))
                      and _contains_any(observed_texts + cause_texts, ("乙醛", "class4")),
                      "真实 batch6 解释记录甲苯(class6)→乙醛(class4)错分",
                      {"observed": observed_texts, "causes": cause_texts})
            add_check(checks, "t8_batch6_physical_gap",
                      any("物理解释待验证" in text for text in gap_texts),
                      "真实 batch6 解释记录物理解释待验证缺口",
                      {"gaps": gap_texts})
            evidence_ids = list(explanation.get("evidence_ids") or [])
            add_check(checks, "t8_evidence_ids_cited",
                      bool(evidence_ids)
                      and all(str(item).startswith("ev-") for item in evidence_ids)
                      and all(item in (batch6.get("pack") or {}).get(
                          "evidence_ids", []) for item in evidence_ids),
                      "解释引用 T8 evidence ID 且均在可见集合内",
                      {"evidence_ids": evidence_ids})
            add_check(checks, "t8_evidence_class_a_simulated",
                      str((batch6.get("record") or {}).get("evidence_class"))
                      == EVIDENCE_CLASS_REAL_INPUT,
                      "真实链输入证据类别为 A_SIMULATED",
                      {"evidence_class": (batch6.get("record") or {}).get(
                          "evidence_class")})
        else:
            add_check(checks, "t8_batch6_present", False,
                      "真实链缺少 gas.batch6 诊断")
    return checks


def write_readme(run_dir: Path, result: Mapping[str, Any]) -> Dict[str, Any]:
    lines = [
        "# T9 漂移归因证据解释（MockProvider，零网络）",
        "",
        "- run_id: `{}`".format(result["run_id"]),
        "- 证据范围: {}".format(json.dumps(result["evidence_scope"],
                                          ensure_ascii=False, sort_keys=True)),
        "- 检查结果: {}/{} 通过 (all_passed={})".format(
            result["checks_summary"]["passed"],
            result["checks_summary"]["total"],
            result["checks_summary"]["all_passed"]),
        "",
        "## 模拟场景",
        "",
        "| 场景 | 输入 | Mock 场景 | 结果 | 原因码 | 动作建议 |",
        "|---|---|---|---|---|---|",
    ]
    for item in result["scenarios"]:
        record = item["record"]
        action = str(((record.get("explanation") or {}).get(
            "suggested_action") or {}).get("action"))
        lines.append("| {} | {} | {} | {} | {} | {} |".format(
            item["scenario_id"], item.get("variant"), item.get("mock_scenario"),
            record.get("source"), record.get("reason_code"), action))
    lines.extend(["", "## T8 真实证据链", ""])
    real = result.get("real_chain") or {}
    if real.get("status") == "PENDING_T8":
        lines.append("- 状态: PENDING_T8（T8 diagnosis 尚未产出）")
    else:
        lines.append("- T8 run-id: `{}`".format(real.get("t8_run_id")))
        for item in real.get("results", []):
            record = item.get("record") or {}
            explanation = record.get("explanation") or {}
            lines.append("- `{}`: source={}，evidence_ids={}".format(
                item.get("unit_id"), record.get("source"),
                explanation.get("evidence_ids")))
    lines.extend([
        "",
        "## 证据文件",
        "",
        "- `result.json` / `checks.json` / `config_snapshot.json`",
        "- `zero_network_evidence.json`：MockProvider 调用计数与零网络声明",
        "- `determinism.json`：同输入/同场景重放摘要一致性证据",
        "- `scenarios/<id>/{explanation.json,evidence_pack.json,validation.json}`",
        "- `scenarios/real/<unit>/`（T8 真实诊断解释与 t8_binding.json）",
        "- `audit/explanations.jsonl`：解释审计（含 record_sha256）",
        "- `platform/{receipts,validation}.json`：MOCK_PLATFORM 模拟回执",
        "",
    ])
    text = "\n".join(lines) + "\n"
    (run_dir / "README.md").write_text(text, encoding="utf-8")
    return {"path": rel_path(run_dir / "README.md"),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="T9 证据解释器离线验证")
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--repo-root", default=str(REPO))
    parser.add_argument("--t8-run-dir", default=None)
    parser.add_argument("--allow-missing-t8", action="store_true",
                        help="仅并行开发用：T8 尚未产出时允许只跑合成场景")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    out_root = (Path(args.out_root) if args.out_root
                else repo_root / "outputs" / "experiments" / "d2-explain")
    run_id = args.run_id or "d2-explain-{}-{}".format(utc_stamp(),
                                                      uuid4().hex[:8])
    try:
        bundle = load_explanation_bundle(repo_root)
    except ExplanationError as exc:
        print(json.dumps({"ok": False, "status": "CONFIG_INVALID",
                          "code": exc.code, "message": exc.message},
                         ensure_ascii=False))
        return 2
    t8_root = discover_t8_root(repo_root, args.t8_run_dir)
    if t8_root is None and not args.allow_missing_t8:
        print(json.dumps({
            "ok": False, "status": "T8_NOT_READY",
            "message": ("未找到 T8 diagnosis（outputs/experiments/d2-diagnosis/"
                        "<run-id>/index.json）；先并行开发可用 --allow-missing-t8"),
            "run_dir": rel_path(out_root / run_id)}, ensure_ascii=False))
        return 3
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    audit_path = run_dir / "audit" / "explanations.jsonl"
    synthetic_results: List[Dict[str, Any]] = []
    for spec in SYNTHETIC_SCENARIOS:
        synthetic_results.append(_run_scenario(bundle, spec, run_dir, run_id,
                                               audit_path))
    if t8_root is None:
        real_chain: Dict[str, Any] = {"status": "PENDING_T8",
                                      "t8_run_dir": None}
    else:
        try:
            chain = _run_real_chain(bundle, t8_root, run_dir, run_id, audit_path)
        except ExplanationError as exc:
            real_chain = {"status": "T8_INVALID", "t8_run_dir": rel_path(t8_root),
                          "error": {"code": exc.code, "message": exc.message}}
        else:
            real_chain = {"status": "READY", **chain}
    platform_checks = _build_platform_receipts(
        bundle, synthetic_results + list((real_chain.get("results") or [])),
        run_dir)
    determinism_checks: Dict[str, Any] = {"all_equal": True, "digests": {},
                                          "problems": []}
    with tempfile.TemporaryDirectory(prefix="zxe-d2-explain-replay-") as tmp:
        replay_root = Path(tmp)
        for spec in SYNTHETIC_SCENARIOS:
            scenario_id = str(spec["scenario_id"])
            first = _scenario_digest(next(
                item for item in synthetic_results
                if item["scenario_id"] == scenario_id))
            replay = _run_scenario(bundle, spec, replay_root, run_id,
                                   replay_root / "audit" / "explanations.jsonl")
            replay_digest = _scenario_digest(replay)
            determinism_checks["digests"][scenario_id] = {
                "first": first, "replay": replay_digest,
                "equal": first == replay_digest}
            if first != replay_digest:
                determinism_checks["all_equal"] = False
                determinism_checks["problems"].append(
                    "{}: replay digest mismatch".format(scenario_id))
    checks = collect_checks(bundle, synthetic_results, real_chain,
                            platform_checks, determinism_checks,
                            allow_missing_t8=bool(args.allow_missing_t8))
    all_records = [result["record"] for result in synthetic_results] + [
        result["record"] for result in (real_chain.get("results") or [])]
    result = {
        "schema": "zxe-d2-explain-run/1.0",
        "run_id": run_id,
        "created_at": utc_stamp(),
        "mode": "drift-explainer-demo",
        "evidence_scope": {
            "synthetic_scenarios": EVIDENCE_CLASS_SYNTHETIC,
            "real_t8_inputs": (EVIDENCE_CLASS_REAL_INPUT
                               if real_chain.get("status") == "READY" else "PENDING_T8"),
            "provider": "MOCK_PROVIDER",
            "platform_receipts": EVIDENCE_CLASS_MOCK_PLATFORM,
            "real_llm_calls_performed": False,
            "network_used": False,
            "formal_platform_evidence_produced": False,
            "note": ("四场景+负向/边界场景为 SYNTHETIC_ONLY；T8 真实链输入为 A_SIMULATED 聚合证据；"
                     "Provider 为 MockProvider（零网络）；平台回执为 MOCK_PLATFORM。"),
        },
        "t8_source": (
            {"t8_run_id": real_chain.get("t8_run_id"),
             "t8_run_dir": real_chain.get("t8_run_dir_rel"),
             "index_sha256": real_chain.get("index_sha256"),
             "registry_sha256": real_chain.get("registry_sha256"),
             "binding_count": real_chain.get("binding_count")}
            if real_chain.get("status") == "READY" else
            {"status": real_chain.get("status"),
             "t8_run_dir": real_chain.get("t8_run_dir")}),
        "scenarios": [{
            "scenario_id": item["scenario_id"],
            "kind": "synthetic",
            "variant": item.get("variant"),
            "mock_scenario": item.get("mock_scenario"),
            "provider_calls": item.get("provider_calls"),
            "pack_sha256": item.get("pack_sha256"),
            "record": item["record"],
        } for item in synthetic_results],
        "real_chain": {
            "status": real_chain.get("status"),
            "t8_run_id": real_chain.get("t8_run_id"),
            "t8_run_dir": real_chain.get("t8_run_dir_rel"),
            "results": [{
                "unit_id": item["unit_id"],
                "event_id": item["binding"]["event_id"],
                "provider_calls": item["provider_calls"],
                "pack_sha256": item["pack_sha256"],
                "binding": item["binding"],
                "record": item["record"],
            } for item in (real_chain.get("results") or [])],
        },
        "platform_contract": {
            "mock_receipts": platform_checks.get("mock_receipts"),
            "mock_validations": platform_checks.get("mock_validations"),
        },
        "determinism": determinism_checks,
        "checks_summary": {
            "total": len(checks),
            "passed": sum(1 for item in checks if item["ok"]),
            "failed": sum(1 for item in checks if not item["ok"]),
            "all_passed": all(item["ok"] for item in checks),
        },
        "audit": {"records": len(all_records),
                  "path": rel_path(audit_path)},
        "environment": {"python_version": sys.version.split()[0]},
    }
    zero_network_evidence = {
        "schema": "zxe-d2-explain-zero-network/1.0",
        "run_id": run_id,
        "network_used": False,
        "real_llm_calls": 0,
        "pytrio_provider_instantiated": False,
        "providers": [{
            "scenario_id": item["scenario_id"],
            "kind": "synthetic",
            "route": "MOCK_PROVIDER",
            "calls": item["provider_calls"],
            "usage_source": "MOCK_ESTIMATE",
        } for item in synthetic_results] + [{
            "scenario_id": "real-" + (item.get("unit_id") or ""),
            "kind": "real_t8",
            "route": (item.get("record") or {}).get("provider", {}).get(
                "route", "MOCK_PROVIDER"),
            "calls": item["provider_calls"],
            "usage_source": ((item.get("record") or {}).get("provider") or {}).get(
                "usage", {}).get("source"),
        } for item in (real_chain.get("results") or [])],
        "note": ("全部解释调用由 MockProvider 返回；未实例化 PyTRiO Provider、未读取真实凭据、"
                 "未发起网络请求；平台回执为 MOCK_PLATFORM。"),
    }
    zero_network_artifact = write_json(
        run_dir / "zero_network_evidence.json", zero_network_evidence)
    determinism_artifact = write_json(run_dir / "determinism.json",
                                      determinism_checks)
    result["artifacts"] = {
        "zero_network_evidence": zero_network_artifact,
        "determinism": determinism_artifact,
    }
    result["checks"] = checks
    write_json(run_dir / "config_snapshot.json", {
        "explanation_schema": json.loads(
            bundle.raw_texts["explanation_schema"]),
        "explanation_config": json.loads(
            bundle.raw_texts["explanation_config"]),
        "explanation_prompt": bundle.raw_texts["explanation_prompt"],
        "menu_sha256": sha256_text(canonical_json(dict(
            bundle.decision_bundle.menu))),
        "evidence_whitelist_sha256": sha256_text(canonical_json(dict(
            bundle.decision_bundle.whitelist))),
    })
    write_json(run_dir / "checks.json", {
        "run_id": run_id,
        "evidence_classes": [EVIDENCE_CLASS_SYNTHETIC,
                             EVIDENCE_CLASS_MOCK_PLATFORM],
        "checks": checks,
        "all_passed": all(item["ok"] for item in checks)})
    result["readme"] = write_readme(run_dir, result)
    write_json(run_dir / "result.json", result)
    all_passed = all(item["ok"] for item in checks)
    print(json.dumps({
        "run_id": run_id,
        "run_dir": rel_path(run_dir),
        "t8_status": real_chain.get("status"),
        "t8_run_id": real_chain.get("t8_run_id"),
        "scenarios": len(synthetic_results),
        "checks": {"total": len(checks),
                   "passed": sum(1 for item in checks if item["ok"]),
                   "failed": sum(1 for item in checks if not item["ok"])},
        "all_passed": all_passed,
        "network_used": False,
        "platform_evidence": False,
    }, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
