"""D2-LLM 最小可运行验证入口（离线，无外部网络）。

用途：
1. 校验 configs/llm/* 与 configs/platform/* 的契约一致性（菜单/schema/白名单/预算/Provider/平台契约）；
2. 用 MockProvider 复现至少 3 条“读历史→做实验→依据结果决策”的合成决策链（SYNTHETIC_ONLY）；
3. 覆盖正常建议、超时、非法动作、预算耗尽、Provider 降级（回落规则 KEEP）；
4. 生成并校验 MOCK_PLATFORM 回执，证明模拟回执不能被冒充为 PLATFORM 正式回执；
5. 输出可审计证据到 outputs/experiments/d2-llm/<run-id>/。

模式：
- validate-configs  : 只做配置/契约/校验器离线检查，不写运行目录
- demo-chains       : 完整离线演练并写证据（默认）
- fault-injection   : 只跑故障链（超时/非法/降级/预算耗尽）与平台契约
- env-check         : 检查 PyTRiO 运行时注入是否齐备（脱敏；不发起请求）
- probe-pytrio      : 获授权后最小连通性探测（一次真实请求；本仓库本轮不执行）
- live-decision     : 获授权后单轮真实建议调用（验证结构化输出与降级路径）

约束：本脚本默认绝不发起真实网络调用；PyTRiO 模式要求显式 ZHIXUN_LLM_ENABLE_LIVE=1。
本脚本输出 SYNTHETIC_ONLY / MOCK_PLATFORM 证据，不产生 PLATFORM 证据。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
from uuid import uuid4

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.adapters.llm.mock_provider import (  # noqa: E402
    MockProvider,
    ProviderError,
    ProviderConfigError,
    approx_tokens,
    mock_fault_matrix,
    sha256_text,
)
from zhixun_engine.adapters.llm.pytrio import (  # noqa: E402
    LIVE_ENABLE_ENV,
    PytrioProvider,
    TransportResult,
    build_runtime_config,
    mask_endpoint,
    normalize_endpoint,
    provider_from_env,
)
from zhixun_engine.harness.decision_policy import (  # noqa: E402
    CODE_BUDGET_EXCEEDED,
    CODE_ILLEGAL_ACTION_REJECTED,
    CODE_INVALID_PROVIDER_OUTPUT,
    CODE_PROVIDER_DEGRADED,
    CODE_PROVIDER_TIMEOUT,
    CODE_ROLLBACK_UNVERIFIED,
    CODE_UNKNOWN_PRESET,
    DecisionAuditLog,
    DecisionBundle,
    DecisionConfigError,
    DecisionPolicy,
    EvidenceWhitelist,
    MenuRegistry,
    PlatformReceiptValidator,
    RulePolicy,
    canonical_json,
    load_decision_bundle,
    parse_proposal,
    platform_contract_summary,
    scan_configs_for_credentials,
    validate_decision_bundle,
    validate_proposal_semantics,
)

EVIDENCE_CLASS_SYNTHETIC = "SYNTHETIC_ONLY"
EVIDENCE_CLASS_MOCK_PLATFORM = "MOCK_PLATFORM"
INITIAL_SYNTHETIC_CHAMPION = "sha256:" + sha256_text("zxe-d2-llm-synthetic-frozen-e0")


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------

def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def rel_path(path: Path) -> str:
    """优先返回相对仓库路径；仓库外路径（如临时目录）返回绝对字符串。"""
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


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def add_check(checks: List[Dict[str, Any]], check_id: str, ok: bool, detail: str,
              evidence: Optional[Mapping[str, Any]] = None) -> None:
    checks.append({"check_id": check_id, "ok": bool(ok), "detail": detail,
                   "evidence": dict(evidence or {})})


def assert_no_formal_evidence(payload: Any) -> bool:
    """确认没有任何 PLATFORM 证据被生成（本轮只允许 SYNTHETIC_ONLY/MOCK_PLATFORM）。"""
    if isinstance(payload, Mapping):
        if payload.get("evidence_class") == "PLATFORM" and payload.get("formal_evidence"):
            return False
        return all(assert_no_formal_evidence(value) for value in payload.values())
    if isinstance(payload, list):
        return all(assert_no_formal_evidence(item) for item in payload)
    return True


def assert_no_forbidden_keys(node: Any, whitelist: EvidenceWhitelist,
                             path: str = "$") -> List[str]:
    hits: List[str] = []
    if isinstance(node, Mapping):
        for key, value in node.items():
            child = "{}.{}".format(path, key)
            if whitelist.is_forbidden(str(key)):
                hits.append(child)
            hits.extend(assert_no_forbidden_keys(value, whitelist, child))
    elif isinstance(node, list):
        for index, item in enumerate(node):
            hits.extend(assert_no_forbidden_keys(item, whitelist,
                                                 "{}[{}]".format(path, index)))
    return hits


# ---------------------------------------------------------------------------
# 合成决策执行器（不训练真实模型、不读真实数据）
# ---------------------------------------------------------------------------

class SyntheticDecisionExecutor:
    """合成 executor：模拟“训练候选→门控→晋升/回滚”，但不训练真实模型。

    输出行为由每轮预注册的 gain 决定；gate PASS 需 delta >= 0.02。
    """

    def __init__(self, initial_champion_sha: str, gains: Mapping[int, float]) -> None:
        self.initial_champion_sha = initial_champion_sha
        self.champion_sha = initial_champion_sha
        self.champion_macro_f1 = 0.60
        self.gains = dict(gains)
        self.stable: List[Dict[str, Any]] = [
            {"artifact_id": initial_champion_sha, "reason": "冻结初任现役（合成）"}]
        self.staged: Optional[Dict[str, Any]] = None
        self.candidates: List[Dict[str, Any]] = []
        self.promotions: List[Dict[str, Any]] = []
        self.rollbacks: List[Dict[str, Any]] = []

    def advance_to_round(self, round_index: int) -> None:
        if self.staged and int(self.staged["effective_at_round"]) <= int(round_index):
            previous_sha = self.champion_sha
            previous_f1 = self.champion_macro_f1
            self.champion_sha = self.staged["candidate_artifact_id"]
            self.champion_macro_f1 = round(previous_f1 + float(self.staged["delta"]), 4)
            known_stable = [item["artifact_id"] for item in self.stable]
            if previous_sha != self.champion_sha and previous_sha not in known_stable:
                self.stable.append({"artifact_id": previous_sha,
                                    "reason": "晋升前稳定版本（合成）"})
            self.promotions.append({
                "candidate_artifact_id": self.champion_sha,
                "previous_champion_sha": previous_sha,
                "effective_at_round": int(round_index),
                "delta_macro_f1": float(self.staged["delta"]),
            })
            self.staged = None

    def train_and_gate(self, proposal: Mapping[str, Any], preset: Mapping[str, Any],
                       round_index: int) -> Mapping[str, Any]:
        delta = round(float(self.gains.get(int(round_index), 0.0)), 4)
        candidate_sha = "sha256:" + sha256_text(canonical_json({
            "synthetic_candidate": True,
            "preset_id": preset.get("preset_id"),
            "round_index": int(round_index),
            "parent": self.champion_sha,
            "delta": delta,
        }))
        gate_decision = "PASS" if delta >= 0.02 else "REJECT"
        candidate = {
            "candidate_artifact_id": candidate_sha,
            "preset_id": preset.get("preset_id"),
            "round_index": int(round_index),
            "parent": self.champion_sha,
            "delta_macro_f1": delta,
            "gate_decision": gate_decision,
            "training_performed": False,
            "note": "SYNTHETIC_ONLY：未训练真实模型",
        }
        self.candidates.append(candidate)
        if gate_decision == "PASS":
            self.staged = {"candidate_artifact_id": candidate_sha,
                           "effective_at_round": int(round_index) + 1,
                           "delta": delta}
        return {
            "executed": True,
            "gate_decision": gate_decision,
            "candidate_artifact_id": candidate_sha,
            "delta_macro_f1": delta,
            "effective_at_round": int(round_index) + 1 if gate_decision == "PASS" else None,
            "note": "合成门控：delta>=0.02 才 PASS；未训练真实模型",
        }

    def rollback(self, proposal: Mapping[str, Any],
                 round_index: int) -> Mapping[str, Any]:
        target = str(proposal.get("target_artifact"))
        previous = self.champion_sha
        self.champion_sha = target
        self.staged = None
        self.rollbacks.append({"restored_artifact_id": target,
                               "previous_champion_sha": previous,
                               "round_index": int(round_index)})
        return {"executed": True, "restored_artifact_id": target,
                "effective_at_round": int(round_index) + 1,
                "note": "合成回滚：恢复已验证稳定制品；未加载真实模型"}


# ---------------------------------------------------------------------------
# 决策链定义与运行
# ---------------------------------------------------------------------------

CHAIN_SPECS: Dict[str, Dict[str, Any]] = {
    "chain-a-read-history-experiment-decide": {
        "goal": "正常链路：读历史→提出候选→门控→依据结果在下一轮做决策；预算耗尽时回退 KEEP",
        "max_rounds": 5,
        "budget_overrides": {},
        "rounds": [
            {"scenario": "normal", "triggered": False, "drift_penalty": 0.0,
             "regression": None, "gain": None},
            {"scenario": "normal_update", "triggered": True, "drift_penalty": 0.020,
             "regression": None, "gain": 0.030},
            {"scenario": "normal", "triggered": False, "drift_penalty": 0.0,
             "regression": None, "gain": None},
            {"scenario": "normal_update", "triggered": True, "drift_penalty": 0.030,
             "regression": None, "gain": 0.010},
            {"scenario": "normal_update", "triggered": True, "drift_penalty": 0.035,
             "regression": None, "gain": 0.020},
        ],
        "expected": [
            {"final_action": "KEEP", "source": "MODEL"},
            {"final_action": "UPDATE_STAGED", "source": "MODEL",
             "gate_decision": "PASS"},
            {"final_action": "KEEP", "source": "MODEL"},
            {"final_action": "KEEP", "source": "MODEL",
             "gate_decision": "REJECT", "reason_code": "CANDIDATE_GATE_REJECT"},
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": CODE_BUDGET_EXCEEDED},
        ],
    },
    "chain-b-fault-degrade": {
        "goal": "故障链路：超时→规则 KEEP；非法 JSON 修复失败→规则 KEEP；未登记预设拒绝；不可用降级；恢复",
        "max_rounds": 5,
        "budget_overrides": {},
        "rounds": [
            {"scenarios": ["timeout"], "triggered": True, "drift_penalty": 0.03,
             "regression": None, "gain": None},
            {"scenarios": ["invalid_json", "illegal_action"], "triggered": True,
             "drift_penalty": 0.03, "regression": None, "gain": None},
            {"scenarios": ["unknown_preset"], "triggered": True,
             "drift_penalty": 0.03, "regression": None, "gain": None},
            {"scenarios": ["unavailable"], "triggered": True, "drift_penalty": 0.03,
             "regression": None, "gain": None},
            {"scenarios": ["normal"], "triggered": False, "drift_penalty": 0.0,
             "regression": None, "gain": None},
        ],
        "expected": [
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": CODE_PROVIDER_TIMEOUT},
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": CODE_INVALID_PROVIDER_OUTPUT},
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": CODE_ILLEGAL_ACTION_REJECTED},
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": CODE_PROVIDER_DEGRADED},
            {"final_action": "KEEP", "source": "MODEL"},
        ],
    },
    "chain-c-budget-exhausted": {
        "goal": "预算链路：候选预算与调用预算耗尽时，在调用前/执行前拦截并回落规则 KEEP",
        "max_rounds": 3,
        "budget_overrides": {"max_provider_calls": 2, "max_candidates": 2,
                             "max_repair_calls": 0},
        "rounds": [
            {"scenario": "normal_update", "triggered": True, "drift_penalty": 0.02,
             "regression": None, "gain": 0.030},
            {"scenario": "normal", "triggered": False, "drift_penalty": 0.0,
             "regression": None, "gain": None},
            {"scenario": "normal_update", "triggered": True, "drift_penalty": 0.04,
             "regression": None, "gain": 0.020},
        ],
        "expected": [
            {"final_action": "UPDATE_STAGED", "source": "MODEL",
             "gate_decision": "PASS"},
            {"final_action": "KEEP", "source": "MODEL"},
            {"final_action": "KEEP", "source": "RULE_BUDGET",
             "reason_code": CODE_BUDGET_EXCEEDED},
        ],
        "assert_provider_calls": 2,
    },
    "chain-d-rollback": {
        "goal": "回滚链路：严重退化时回滚到已验证稳定制品；未验证目标被拒绝",
        "max_rounds": 3,
        "budget_overrides": {"max_rollbacks": 2},
        "rounds": [
            {"scenario": "normal_update", "triggered": True, "drift_penalty": 0.02,
             "regression": None, "gain": 0.030},
            {"scenario": "normal_rollback", "triggered": True, "drift_penalty": 0.06,
             "regression": {"detected": True, "metric": "eval/current/macro_f1",
                            "delta": -0.05, "severe": True}, "gain": None},
            {"scenario": "rollback_unverified", "triggered": True,
             "drift_penalty": 0.05,
             "regression": {"detected": True, "metric": "eval/current/macro_f1",
                            "delta": -0.04, "severe": True}, "gain": None},
        ],
        "expected": [
            {"final_action": "UPDATE_STAGED", "source": "MODEL",
             "gate_decision": "PASS"},
            {"final_action": "ROLLBACK", "source": "MODEL"},
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": CODE_ROLLBACK_UNVERIFIED},
        ],
    },
}

PER_CLASS_LABELS = ("1", "2", "3", "4", "5", "6")


def _build_raw_evidence(round_spec: Mapping[str, Any], champion_macro_f1: float,
                        round_index: int) -> Dict[str, Any]:
    penalty = float(round_spec.get("drift_penalty", 0.0))
    triggered = bool(round_spec.get("triggered"))
    macro = round(max(0.0, champion_macro_f1 - penalty), 4)
    per_class: Dict[str, Any] = {}
    for label in PER_CLASS_LABELS:
        class_index = int(label)
        per_class[label] = {
            "support": 40 + class_index * 5,
            "recall": round(max(0.0, 0.72 - class_index * 0.02 - penalty), 4),
            "precision": round(max(0.0, 0.76 - class_index * 0.015), 4),
        }
    evidence: Dict[str, Any] = {
        "metrics": {
            "n_samples": 300 + round_index * 10,
            "eval/current/macro_f1": macro,
            "eval/current/accuracy": round(macro + 0.18, 4),
            "worst_batch_macro_f1": macro,
            "per_class": per_class,
        },
        "drift": {
            "status": "DRIFT" if triggered else "STABLE",
            "js_divergence": round(0.02 + (0.05 if triggered else 0.0), 4),
            "clipped_rate": round(0.01 + (0.02 if triggered else 0.0), 4),
            "missing_rate": 0.0,
        },
        "trigger": {
            "rule_id": "gas-e2-perf-drop-trigger-r1",
            "triggered": triggered,
            "code": "TRIGGERED" if triggered else "NO_TRIGGER",
            "reason": ("现役Macro-F1较上一事件下降达到冻结阈值" if triggered
                       else "下降幅度未达阈值"),
        },
        "cooldown": {"remaining_events": 0},
    }
    regression = round_spec.get("regression")
    if regression:
        evidence["regression"] = dict(regression)
    return evidence


def run_chain(bundle: DecisionBundle, chain_id: str, spec: Mapping[str, Any],
              out_dir: Path, audit_path: Path) -> Dict[str, Any]:
    rounds = list(spec.get("rounds") or [])
    gains = {index + 1: round_spec.get("gain") for index, round_spec in enumerate(rounds)
             if round_spec.get("gain") is not None}
    executor = SyntheticDecisionExecutor(INITIAL_SYNTHETIC_CHAMPION, gains)
    scenarios: List[Any] = []
    for round_spec in rounds:
        if round_spec.get("scenarios"):
            scenarios.extend(round_spec["scenarios"])
        else:
            scenarios.append(round_spec.get("scenario", "normal"))
    provider = MockProvider(scenarios=scenarios)
    audit_log = DecisionAuditLog(audit_path, run_id=chain_id,
                                 evidence_class=EVIDENCE_CLASS_SYNTHETIC)
    policy = DecisionPolicy(bundle, provider, rule_policy=RulePolicy(MenuRegistry(bundle.menu)),
                            audit_log=audit_log, evidence_class=EVIDENCE_CLASS_SYNTHETIC,
                            budget_overrides=spec.get("budget_overrides"))
    chain_dir = out_dir / "chains" / chain_id
    chain_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    for index, round_spec in enumerate(rounds):
        round_index = index + 1
        executor.advance_to_round(round_index)
        visible_ids = ["ev-{}-r{}-metrics".format(chain_id, round_index),
                       "ev-{}-r{}-trigger".format(chain_id, round_index)]
        record = policy.decide(
            _build_raw_evidence(round_spec, executor.champion_macro_f1, round_index),
            task="gas", round_index=round_index,
            event_id="gas-p2-dev-{:02d}".format(round_index),
            allowed_actions=policy.menu.actions,
            allowed_presets=policy.menu.enabled_presets("gas"),
            visible_evidence_ids=visible_ids,
            gate={"independent_validation_available": True,
                  "gate_block_available": True, "gate_used_count": 0,
                  "last_gate_decision": "NONE"},
            data_scope={
                "fit_eligible_events": ["gas-p2-dev-{:02d}".format(i)
                                        for i in range(1, round_index + 1)],
                "forbidden_accesses": [],
                "roles_allowed": ["init_fit", "dev_stream"],
            },
            champion={"artifact_id": executor.champion_sha,
                      "macro_f1": executor.champion_macro_f1,
                      "frozen_at": "synthetic"},
            verified_stable_artifacts=executor.stable,
            executor=executor,
        )
        write_json(chain_dir / "packs" / "round-{:02d}.json".format(round_index),
                   record.get("evidence_context", {}))
        write_json(chain_dir / "rounds" / "round-{:02d}.json".format(round_index),
                   {key: value for key, value in record.items()
                    if key != "evidence_context"})
        records.append(record)
    summary = {
        "chain_id": chain_id,
        "goal": spec.get("goal"),
        "evidence_class": EVIDENCE_CLASS_SYNTHETIC,
        "rounds": [{
            "round_index": record["round_index"],
            "event_id": record["event_id"],
            "model_proposal": (record.get("model_proposal") or {}).get("action"),
            "applied_action": (record.get("applied_proposal") or {}).get("action"),
            "source": record["source"],
            "reason_code": record["reason_code"],
            "final_action": record.get("final_action"),
            "gate_decision": (record.get("execution") or {}).get("gate_decision"),
            "delta_macro_f1": (record.get("execution") or {}).get("delta_macro_f1"),
            "evidence_sha256": (record.get("evidence") or {}).get("sha256"),
        } for record in records],
        "provider_calls": provider.call_count,
        "executor": {"candidates": executor.candidates,
                     "promotions": executor.promotions,
                     "rollbacks": executor.rollbacks,
                     "stable_artifacts": executor.stable,
                     "final_champion_sha": executor.champion_sha},
    }
    write_json(chain_dir / "chain_summary.json", summary)
    return {"summary": summary, "records": records, "provider": provider,
            "executor": executor, "audit_records": list(audit_log.records)}


def evaluate_chain_expectations(chain_result: Mapping[str, Any],
                                spec: Mapping[str, Any]) -> List[Dict[str, Any]]:
    summary = chain_result["summary"]
    expected = list(spec.get("expected") or [])
    problems: List[str] = []
    for index, expectation in enumerate(expected):
        actual = summary["rounds"][index] if index < len(summary["rounds"]) else {}
        for key, value in expectation.items():
            actual_value = actual.get(key)
            if actual_value != value:
                problems.append("round {} {}: 期望 {} 实际 {}".format(
                    index + 1, key, value, actual_value))
    if "assert_provider_calls" in spec:
        if int(summary["provider_calls"]) != int(spec["assert_provider_calls"]):
            problems.append("provider_calls 期望 {} 实际 {}".format(
                spec["assert_provider_calls"], summary["provider_calls"]))
    return problems


def _strip_volatile(node: Any) -> Any:
    volatile = {"at", "recorded_at", "audit_seq", "record_sha256", "issued_at"}
    if isinstance(node, Mapping):
        return {key: _strip_volatile(value) for key, value in node.items()
                if key not in volatile}
    if isinstance(node, list):
        return [_strip_volatile(item) for item in node]
    return node


def stable_chain_digest(chain_result: Mapping[str, Any]) -> str:
    """去掉时间戳后再做规范摘要，用于验证 Mock 决策链可复现。"""
    payload = {
        "summary": chain_result["summary"],
        "records": [{key: value for key, value in record.items()
                     if key != "evidence_context"}
                    for record in chain_result["records"]],
        "packs": [record.get("evidence_context") for record in chain_result["records"]],
    }
    return sha256_text(canonical_json(_strip_volatile(payload)))


def run_determinism_replay(bundle: DecisionBundle, chain_ids: Sequence[str],
                           replay_root: Path) -> Dict[str, Any]:
    replay_results: Dict[str, Any] = {}
    for chain_id in chain_ids:
        replay_results[chain_id] = run_chain(
            bundle, chain_id, CHAIN_SPECS[chain_id], replay_root,
            replay_root / "audit" / "decisions.jsonl")
    return replay_results


# ---------------------------------------------------------------------------
# T1 真实 A_SIMULATED 聚合证据回放（决策输入真实；Provider 仍为 Mock；零网络）
# ---------------------------------------------------------------------------

T1_EVIDENCE_CLASS = "A_SIMULATED"
T1_RUN_REL_ROOT = "outputs/experiments/d1-mlp-e0e2"
T1_REQUIRED_FILES = (
    "result.json",
    "per_batch.json",
    "evidence/gate_evaluations.json",
    "evidence/trigger_records.json",
    "evidence/training_records.json",
    "evidence/promotions.json",
)
T1_EXTRACTION_POLICY = {
    "policy_id": "zxe-t1-aggregate-evidence-extract/2026-11-12-r1",
    "allowed_from_result": ["run_id", "evidence_class", "plan_id", "plan_version",
                            "experiment_id"],
    "allowed_from_per_batch": [
        "event_id", "unit_id", "arrival_order", "n_samples",
        "e0.{macro_f1_fixed6,accuracy,balanced_accuracy,macro_f1_present_classes,"
        "incomplete_classes,class1,class4,cm_class1_to_class4,cm_class4_to_class1}",
        "e2.{同上}",
        "trigger.{rule_id,triggered,code,reason}",
        "candidate_gate.{candidate_id,decision,code,failed_conditions,delta_macro_f1,"
        "delta_recall_class1,delta_recall_class4,precision_class4,candidate_macro_f1,"
        "parent_macro_f1}",
        "candidate_training_after_event.{candidate_id,after_event,gate_event_id,"
        "fit_event_ids,n_fit_samples,artifact_sha256,parent_sha256}",
        "promotion_this_event.{candidate_id,decision,code,promoted,effective_event_id}",
    ],
    "forbidden": ["labels", "label_sha256", "label_values", "labels_trace_seq",
                  "sample_ids", "features", "raw_predictions", "probabilities",
                  "per_sample", "seal_path", "file_path", "confusion_matrix",
                  "per_class_detail", "gate_block_labels", "locked_final"],
    "note": "只取聚合指标/支持数/触发与门控判定；不取原始标签、逐样本、门控块标签、锁定终测。",
}


def discover_t1_run(repo_root: Path, explicit: Optional[str] = None) -> Optional[Path]:
    if explicit:
        candidate = Path(explicit)
        if not candidate.is_absolute():
            candidate = repo_root / candidate
        return candidate.resolve() if candidate.is_dir() else None
    root = repo_root / T1_RUN_REL_ROOT
    if not root.is_dir():
        return None
    candidates = sorted([item for item in root.glob("gas-mlp-e0e2-*") if item.is_dir()])
    return candidates[-1] if candidates else None


def _read_json_file(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_path(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _t1_metrics_block(record: Mapping[str, Any]) -> Dict[str, Any]:
    block: Dict[str, Any] = {"n_samples": int(record.get("n_samples", 0))}
    if record.get("macro_f1_fixed6") is not None:
        block["eval/current/macro_f1"] = round(float(record["macro_f1_fixed6"]), 6)
    if record.get("accuracy") is not None:
        block["eval/current/accuracy"] = round(float(record["accuracy"]), 6)
    per_class: Dict[str, Any] = {}
    for key, label in (("class1", "1"), ("class4", "4")):
        raw = record.get(key)
        if not isinstance(raw, Mapping):
            continue
        item: Dict[str, Any] = {}
        if raw.get("support") is not None:
            item["support"] = int(raw["support"])
        if "recall" in raw:
            item["recall"] = (round(float(raw["recall"]), 6)
                              if raw.get("recall") is not None else None)
        if "precision" in raw:
            item["precision"] = (round(float(raw["precision"]), 6)
                                 if raw.get("precision") is not None else None)
        per_class["class/{}".format(label)] = item
    if per_class:
        block["per_class"] = per_class
    return block


def _t1_trigger_block(trigger: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "rule_id": str(trigger.get("rule_id", ""))[:64],
        "triggered": bool(trigger.get("triggered")),
        "code": str(trigger.get("code", ""))[:48],
        "reason": str(trigger.get("reason", ""))[:240],
    }


def _t1_metrics_id(event_id: str) -> str:
    return "ev-t1-{}-metrics".format(event_id)


def _t1_trigger_id(event_id: str) -> str:
    return "ev-t1-{}-trigger".format(event_id)


def _t1_gate_id(gate: Mapping[str, Any]) -> str:
    return "ev-t1-{}-gate-{}".format(gate.get("context_event_id"),
                                     gate.get("candidate_id"))


def load_t1_evidence(run_dir: Path) -> Dict[str, Any]:
    """从 T1 真实运行目录提取聚合证据（白名单字段），不读取原始标签/逐样本。"""
    run_dir = Path(run_dir)
    missing = [rel for rel in T1_REQUIRED_FILES if not (run_dir / rel).is_file()]
    if missing:
        raise ValueError("T1 运行缺少必需证据文件: {}".format(missing))
    result = _read_json_file(run_dir / "result.json")
    per_batch = _read_json_file(run_dir / "per_batch.json")
    gates = _read_json_file(run_dir / "evidence/gate_evaluations.json")
    triggers = _read_json_file(run_dir / "evidence/trigger_records.json")
    trainings = _read_json_file(run_dir / "evidence/training_records.json")
    promotions = _read_json_file(run_dir / "evidence/promotions.json")
    evidence_class = str(result.get("evidence_class", ""))
    if evidence_class != T1_EVIDENCE_CLASS:
        raise ValueError("T1 运行证据类别不是 {}: {}".format(T1_EVIDENCE_CLASS,
                                                             evidence_class))
    if not isinstance(per_batch, list) or len(per_batch) < 3:
        raise ValueError("T1 per_batch 事件数不足，无法重放决策链")

    files = {}
    for rel in T1_REQUIRED_FILES:
        path = run_dir / rel
        files[rel] = {"sha256": _sha256_path(path), "bytes": path.stat().st_size}
    for rel in ("config/plan_snapshot.json", "result.json"):
        path = run_dir / rel
        if path.is_file() and rel not in files:
            files[rel] = {"sha256": _sha256_path(path), "bytes": path.stat().st_size}

    candidate_gate_by_candidate: Dict[str, Dict[str, Any]] = {}
    for batch in per_batch:
        gate = batch.get("candidate_gate")
        if isinstance(gate, Mapping) and gate.get("candidate_id"):
            candidate_gate_by_candidate[str(gate["candidate_id"])] = dict(gate)

    gates_by_candidate: Dict[str, Dict[str, Any]] = {}
    for gate in gates:
        candidate_id = str(gate.get("candidate_id"))
        rule_result = gate.get("rule_result") or {}
        evidence_gate = candidate_gate_by_candidate.get(candidate_id) or {}
        conditions = {str(item.get("id")): item.get("actual")
                      for item in (rule_result.get("conditions") or [])
                      if isinstance(item, Mapping)}
        gates_by_candidate[candidate_id] = {
            "candidate_id": candidate_id,
            "evaluation_id": str(gate.get("evaluation_id")),
            "context_event_id": str(gate.get("context_event_id")),
            "context_role": str(gate.get("context_role")),
            "candidate_sha256": str(gate.get("candidate_sha256")),
            "decision": str(gate.get("decision")),
            "code": str(gate.get("code")),
            "rule_id": str(rule_result.get("rule_id", "")),
            "failed_conditions": [str(item) for item in
                                  (rule_result.get("failed_conditions") or [])],
            "delta_macro_f1": (float(evidence_gate["delta_macro_f1"])
                               if evidence_gate.get("delta_macro_f1") is not None
                               else conditions.get("delta_macro_f1")),
            "delta_recall_class1": (float(evidence_gate["delta_recall_class1"])
                                    if evidence_gate.get("delta_recall_class1") is not None
                                    else conditions.get("delta_recall_class1")),
            "delta_recall_class4": (float(evidence_gate["delta_recall_class4"])
                                    if evidence_gate.get("delta_recall_class4") is not None
                                    else conditions.get("delta_recall_class4")),
            "precision_class4": (float(evidence_gate["precision_class4"])
                                 if evidence_gate.get("precision_class4") is not None
                                 else conditions.get("precision_class4")),
            "candidate_macro_f1": (float(evidence_gate["candidate_macro_f1"])
                                   if evidence_gate.get("candidate_macro_f1") is not None
                                   else None),
            "parent_macro_f1": (float(evidence_gate["parent_macro_f1"])
                                if evidence_gate.get("parent_macro_f1") is not None
                                else None),
            "evidence_sha256": str(gate.get("evidence_sha256", "")),
        }

    training_by_candidate = {str(item.get("candidate_id")): dict(item)
                             for item in trainings if isinstance(item, Mapping)}
    promotions_by_candidate = {str(item.get("candidate_id")): dict(item)
                               for item in promotions if isinstance(item, Mapping)}

    events: Dict[str, Dict[str, Any]] = {}
    registry: Dict[str, Dict[str, Any]] = {}
    for batch in per_batch:
        event_id = str(batch["event_id"])
        trigger = _t1_trigger_block(batch.get("trigger") or {})
        metrics_e0 = _t1_metrics_block(batch.get("e0") or {})
        metrics_e2 = _t1_metrics_block(batch.get("e2") or {})
        gate = batch.get("candidate_gate")
        gate_summary = None
        if isinstance(gate, Mapping) and gate.get("candidate_id"):
            enriched = gates_by_candidate.get(str(gate["candidate_id"]), {})
            gate_summary = {
                "candidate_id": str(gate["candidate_id"]),
                "decision": str(gate.get("decision", enriched.get("decision", ""))),
                "code": str(gate.get("code", enriched.get("code", ""))),
                "failed_conditions": [str(item) for item in
                                      (gate.get("failed_conditions") or [])],
                "delta_macro_f1": gate.get("delta_macro_f1"),
                "delta_recall_class1": gate.get("delta_recall_class1"),
                "delta_recall_class4": gate.get("delta_recall_class4"),
                "precision_class4": gate.get("precision_class4"),
                "candidate_macro_f1": gate.get("candidate_macro_f1"),
                "parent_macro_f1": gate.get("parent_macro_f1"),
                "evaluation_id": enriched.get("evaluation_id"),
                "gate_context_event_id": enriched.get("context_event_id", event_id),
                "candidate_sha256": enriched.get("candidate_sha256"),
                "rule_id": enriched.get("rule_id"),
            }
        training = batch.get("candidate_training_after_event")
        training_summary = None
        if isinstance(training, Mapping):
            training_summary = {
                "candidate_id": str(training.get("candidate_id")),
                "after_event": str(training.get("after_event")),
                "gate_event_id": str(training.get("gate_event_id")),
                "fit_event_ids": [str(item) for item in
                                  (training.get("fit_event_ids") or [])],
                "n_fit_samples": int(training.get("n_fit_samples", 0)),
                "artifact_sha256": str(training.get("artifact_sha256", "")),
                "parent_sha256": str(training.get("parent_sha256", "")),
            }
        promotion = promotions_by_candidate.get(
            str((training_summary or {}).get("candidate_id") or ""))
        events[event_id] = {
            "event_id": event_id,
            "unit_id": str(batch.get("unit_id", "")),
            "arrival_order": int(batch.get("arrival_order", 0)),
            "n_samples": int(batch.get("n_samples", 0)),
            "metrics_e0": metrics_e0,
            "metrics_e2": metrics_e2,
            "trigger": trigger,
            "candidate_gate": gate_summary,
            "candidate_training": training_summary,
            "promotion": {key: promotion.get(key) for key in
                          ("candidate_id", "decision", "code", "promoted",
                           "effective_event_id")} if promotion else None,
        }
        registry[_t1_metrics_id(event_id)] = {
            "t1_run_id": str(result.get("run_id")),
            "t1_event_id": event_id,
            "kind": "aggregate_metrics",
            "aggregate": metrics_e2,
            "source": "per_batch.json#e2",
        }
        registry[_t1_trigger_id(event_id)] = {
            "t1_run_id": str(result.get("run_id")),
            "t1_event_id": event_id,
            "kind": "frozen_trigger_result",
            "aggregate": trigger,
            "source": "per_batch.json#trigger",
        }
        if gate_summary:
            gate_meta = gates_by_candidate.get(gate_summary["candidate_id"], {})
            registry[_t1_gate_id(gate_meta)] = {
                "t1_run_id": str(result.get("run_id")),
                "t1_event_id": str(gate_meta.get("context_event_id", event_id)),
                "kind": "gate_evaluation",
                "aggregate": {key: gate_meta.get(key) for key in
                              ("candidate_id", "evaluation_id", "decision", "code",
                               "failed_conditions", "delta_macro_f1",
                               "delta_recall_class1", "delta_recall_class4",
                               "precision_class4", "candidate_sha256", "rule_id")},
                "source": "evidence/gate_evaluations.json",
            }

    sealed_model = per_batch[0].get("sealed_model_sha256")
    if isinstance(sealed_model, Mapping):
        sealed_sha = str(sealed_model.get("E0") or sealed_model.get("E2")
                         or next(iter(sealed_model.values()), ""))
    else:
        sealed_sha = str(sealed_model or "")
    if sealed_sha and not sealed_sha.startswith("sha256:"):
        sealed_sha = "sha256:" + sealed_sha
    champion_sha = sealed_sha or "sha256:" + str(per_batch[0].get("event_id"))
    champion_macro = events[str(per_batch[0]["event_id"])]["metrics_e0"].get(
        "eval/current/macro_f1")
    return {
        "t1_run_dir": run_dir,
        "t1_run_id": str(result.get("run_id")),
        "t1_experiment_id": str(result.get("experiment_id")),
        "evidence_class": evidence_class,
        "plan_id": str(result.get("plan_id")),
        "plan_version": str(result.get("plan_version")),
        "files": files,
        "events": events,
        "event_order": [str(batch["event_id"]) for batch in per_batch],
        "gates_by_candidate": gates_by_candidate,
        "triggers": [_t1_trigger_block(item) for item in triggers
                     if isinstance(item, Mapping)],
        "trainings": [str(item.get("candidate_id")) for item in trainings
                      if isinstance(item, Mapping)],
        "promotions": [{"candidate_id": item.get("candidate_id"),
                        "decision": item.get("decision"),
                        "code": item.get("code"),
                        "promoted": item.get("promoted")}
                       for item in promotions if isinstance(item, Mapping)],
        "registry": registry,
        "champion": {"artifact_id": champion_sha, "macro_f1": champion_macro,
                     "frozen_at": T1_EVIDENCE_CLASS},
        "extraction_policy": dict(T1_EXTRACTION_POLICY),
    }


T1_CHAIN_SPECS: Dict[str, Dict[str, Any]] = {
    "t1-chain-1-batch3-trigger-gate-reject-keep": {
        "goal": ("读 T1 batch3 真实聚合证据→真实触发→按菜单选择头-only 预设（T1 已训练候选）"
                 "→真实门控 REJECT→KEEP；下一事件依据历史保持现役"),
        "scenarios": ["normal_update", "normal_after_reject"],
        "budget_overrides": {},
        "rounds": [
            {"event_id": "gas-mlp-dev-01",
             "gate_candidate": "e2-mlp-cand-gas-mlp-dev-01-1"},
            {"event_id": "gas-mlp-dev-02"},
        ],
        "expected": [
            {"final_action": "KEEP", "source": "MODEL",
             "reason_code": "CANDIDATE_GATE_REJECT", "gate_decision": "REJECT"},
            {"final_action": "KEEP", "source": "MODEL"},
        ],
        "require_gate_binding": True,
    },
    "t1-chain-2-delta-macro-positive-class1-violation": {
        "goal": ("读 T1 真实证据→候选2 门控 Δmacro_f1 为正但 Δrecall_class1 违规→"
                 "按冻结规则 REJECT→KEEP 并记录拒绝理由；下一事件保持现役"),
        "scenarios": ["normal_update", "normal_after_reject"],
        "budget_overrides": {},
        "rounds": [
            {"event_id": "gas-mlp-dev-02",
             "gate_candidate": "e2-mlp-cand-gas-mlp-dev-02-2"},
            {"event_id": "gas-mlp-dev-03"},
        ],
        "expected": [
            {"final_action": "KEEP", "source": "MODEL",
             "reason_code": "CANDIDATE_GATE_REJECT", "gate_decision": "REJECT"},
            {"final_action": "KEEP", "source": "MODEL"},
        ],
        "binding_assert": {
            "gate_delta_macro_f1_min": 0.15,
            "gate_required_failed_conditions": ["delta_recall_class1"],
        },
        "require_gate_binding": True,
    },
    "t1-chain-3-budget-exhausted-keep-champion": {
        "goal": ("读 T1 真实 BUDGET_EXHAUSTED 事件（候选预算 3/3 已用尽）→即使给出更新建议"
                 "也被守卫拒绝→按规则继续现役直至无后续评分事件"),
        "scenarios": ["normal_update", "normal", "normal"],
        "budget_overrides": {"max_candidates": 3, "max_provider_calls": 6,
                             "max_repair_calls": 0},
        "budget_preuse": {"candidates": 3},
        "rounds": [
            {"event_id": "gas-mlp-dev-04"},
            {"event_id": "gas-mlp-dev-05"},
            {"event_id": "gas-mlp-dev-06"},
        ],
        "expected": [
            {"final_action": "KEEP", "source": "RULE_FALLBACK",
             "reason_code": "NO_TRIGGER"},
            {"final_action": "KEEP", "source": "MODEL"},
            {"final_action": "KEEP", "source": "MODEL"},
        ],
        "expected_trigger_codes": ["BUDGET_EXHAUSTED", "BUDGET_EXHAUSTED",
                                   "NO_FUTURE_SCORING_EVENT"],
        "expected_candidates_remaining": [0, 0, 0],
        "require_gate_binding": False,
    },
}


class T1EvidenceExecutor:
    """把 T1 已真实执行的候选训练/门控结果作为外部执行结果重放（不重新训练）。"""

    def __init__(self, t1: Mapping[str, Any],
                 gate_plan: Mapping[int, str]) -> None:
        self.t1 = t1
        self.gate_plan = dict(gate_plan)
        self.gate_calls: List[Dict[str, Any]] = []

    def train_and_gate(self, proposal: Mapping[str, Any], preset: Mapping[str, Any],
                       round_index: int) -> Mapping[str, Any]:
        candidate_id = self.gate_plan.get(int(round_index))
        if not candidate_id:
            raise RuntimeError("round {} 未登记 T1 门控候选".format(round_index))
        gate = self.t1["gates_by_candidate"].get(candidate_id)
        if not gate:
            raise RuntimeError("T1 证据缺少候选门控: {}".format(candidate_id))
        self.gate_calls.append({"round_index": int(round_index),
                                "candidate_id": candidate_id,
                                "evaluation_id": gate["evaluation_id"]})
        return {
            "executed": True,
            "gate_decision": str(gate["decision"]),
            "candidate_artifact_id": "sha256:" + str(gate["candidate_sha256"]),
            "delta_macro_f1": gate.get("delta_macro_f1"),
            "effective_at_round": None,
            "note": ("T1 真实门控结果重放（未训练）：{} / {}；evaluation_id={}；"
                     "failed_conditions={}".format(
                         gate["decision"], gate["code"], gate["evaluation_id"],
                         gate.get("failed_conditions"))),
        }

    def rollback(self, proposal: Mapping[str, Any],
                 round_index: int) -> Mapping[str, Any]:
        raise RuntimeError("T1 证据链未包含真实回滚，不允许模拟回滚")


def run_t1_chain(bundle: DecisionBundle, chain_id: str, spec: Mapping[str, Any],
                 t1: Mapping[str, Any], out_dir: Path,
                 audit_path: Path) -> Dict[str, Any]:
    rounds = list(spec.get("rounds") or [])
    events = t1["events"]
    event_order = list(t1["event_order"])
    gate_plan: Dict[int, str] = {}
    for index, round_spec in enumerate(rounds, start=1):
        if round_spec.get("gate_candidate"):
            gate_plan[index] = str(round_spec["gate_candidate"])
    executor = T1EvidenceExecutor(t1, gate_plan)
    provider = MockProvider(scenarios=list(spec.get("scenarios") or []))
    audit_log = DecisionAuditLog(audit_path, run_id=chain_id,
                                 evidence_class=T1_EVIDENCE_CLASS)
    policy = DecisionPolicy(bundle, provider,
                            rule_policy=RulePolicy(MenuRegistry(bundle.menu)),
                            audit_log=audit_log,
                            evidence_class=T1_EVIDENCE_CLASS,
                            budget_overrides=spec.get("budget_overrides"))
    preuse = spec.get("budget_preuse") or {}
    for _ in range(int(preuse.get("candidates", 0))):
        policy.budget.consume_candidate()
    chain_dir = out_dir / "chains" / chain_id
    chain_dir.mkdir(parents=True, exist_ok=True)
    records: List[Dict[str, Any]] = []
    bindings: List[Dict[str, Any]] = []
    for index, round_spec in enumerate(rounds, start=1):
        event_id = str(round_spec["event_id"])
        event = events[event_id]
        raw_evidence: Dict[str, Any] = {
            "metrics": json.loads(json.dumps(event["metrics_e2"])),
            "trigger": json.loads(json.dumps(event["trigger"])),
        }
        gate_meta = None
        if round_spec.get("gate_candidate"):
            gate_meta = t1["gates_by_candidate"][str(round_spec["gate_candidate"])]
            delta = gate_meta.get("delta_macro_f1")
            raw_evidence["regression"] = {
                "detected": True,
                "metric": "eval/current/macro_f1",
                "delta": delta,
                "severe": bool(delta is not None and float(delta) <= -0.02),
            }
        visible_ids = [_t1_metrics_id(event_id), _t1_trigger_id(event_id)]
        if gate_meta is not None:
            visible_ids.append(_t1_gate_id(gate_meta))
        order = int(event["arrival_order"])
        gates_before = [gate for gate in t1["gates_by_candidate"].values()
                        if int(events.get(gate["context_event_id"], {}).get(
                            "arrival_order", 0)) <= order]
        gate_state = {
            "independent_validation_available": order < len(event_order),
            "gate_block_available": False,
            "gate_used_count": len(gates_before),
            "last_gate_decision": (gates_before[-1]["decision"] if gates_before else "NONE"),
        }
        fit_events = [item for item in event_order
                      if int(events[item]["arrival_order"]) <= order]
        record = policy.decide(
            raw_evidence,
            task="gas", round_index=index, event_id=event_id,
            allowed_actions=policy.menu.actions,
            allowed_presets=policy.menu.enabled_presets("gas"),
            visible_evidence_ids=visible_ids,
            gate=gate_state,
            data_scope={"fit_eligible_events": fit_events,
                        "forbidden_accesses": [],
                        "roles_allowed": ["init_fit", "dev_stream"]},
            champion=dict(t1["champion"]),
            verified_stable_artifacts=[{"artifact_id": t1["champion"]["artifact_id"],
                                        "reason": "T1 冻结初始 champion（A_SIMULATED）"}],
            executor=executor if gate_meta is not None else None,
            policy_note="决策输入为 T1 真实 A_SIMULATED 聚合证据；Provider 为 Mock（零网络）。",
        )
        t1_binding = {
            "chain_id": chain_id,
            "decision_id": record["decision_id"],
            "round_index": index,
            "t1_run_id": t1["t1_run_id"],
            "t1_evidence_class": t1["evidence_class"],
            "t1_event_id": event_id,
            "t1_unit_id": event.get("unit_id"),
            "trigger_evidence_id": _t1_trigger_id(event_id),
            "metrics_evidence_id": _t1_metrics_id(event_id),
            "gate_evidence_id": (_t1_gate_id(gate_meta) if gate_meta else None),
            "gate_evaluation_id": (gate_meta.get("evaluation_id")
                                   if gate_meta else None),
            "candidate_id": (gate_meta.get("candidate_id") if gate_meta else None),
            "candidate_artifact_sha256": (gate_meta.get("candidate_sha256")
                                          if gate_meta else None),
            "t1_trigger_code": event["trigger"]["code"],
            "decision_evidence_sha256": record["evidence"]["sha256"],
        }
        record["t1_binding"] = t1_binding
        bindings.append(t1_binding)
        write_json(chain_dir / "packs" / "round-{:02d}.json".format(index),
                   record.get("evidence_context", {}))
        write_json(chain_dir / "rounds" / "round-{:02d}.json".format(index),
                   {key: value for key, value in record.items()
                    if key != "evidence_context"})
        records.append(record)
    summary = {
        "chain_id": chain_id,
        "goal": spec.get("goal"),
        "evidence_class": T1_EVIDENCE_CLASS,
        "t1_run_id": t1["t1_run_id"],
        "rounds": [{
            "round_index": record["round_index"],
            "event_id": record["event_id"],
            "model_proposal": (record.get("model_proposal") or {}).get("action"),
            "applied_action": (record.get("applied_proposal") or {}).get("action"),
            "source": record["source"],
            "reason_code": record["reason_code"],
            "final_action": record.get("final_action"),
            "gate_decision": (record.get("execution") or {}).get("gate_decision"),
            "delta_macro_f1": (record.get("execution") or {}).get("delta_macro_f1"),
            "evidence_sha256": (record.get("evidence") or {}).get("sha256"),
            "t1_trigger_code": record["t1_binding"]["t1_trigger_code"],
            "t1_gate_evaluation_id": record["t1_binding"]["gate_evaluation_id"],
            "t1_candidate_id": record["t1_binding"]["candidate_id"],
            "candidates_remaining": (
                (record.get("evidence_context") or {}).get("budget") or {}
            ).get("candidates_remaining"),
        } for record in records],
        "provider_calls": provider.call_count,
        "provider_scenarios": [call.get("scenario") for call in provider.calls],
        "gate_replays": executor.gate_calls,
        "bindings": bindings,
    }
    write_json(chain_dir / "chain_summary.json", summary)
    return {"summary": summary, "records": records, "provider": provider,
            "executor": executor, "audit_records": list(audit_log.records),
            "bindings": bindings}


def build_t1_platform_receipts(bundle: DecisionBundle, chain_results: Mapping[str, Any],
                               platform_dir: Path) -> Dict[str, Any]:
    validator = PlatformReceiptValidator(
        bundle.platform_contract, mock_profile=bundle.mock_profile,
        formal_profile=bundle.formal_profile)
    receipts: List[Dict[str, Any]] = []
    validations: List[Dict[str, Any]] = []
    attempt = 0
    for chain_id, result in chain_results.items():
        for round_summary in result["summary"]["rounds"]:
            for phase in ("DECISION_SUBMIT", "ACK"):
                attempt += 1
                payload = {
                    "chain_id": chain_id,
                    "round_index": round_summary["round_index"],
                    "t1_event_id": round_summary["event_id"],
                    "decision_evidence_sha256": round_summary["evidence_sha256"],
                    "final_action": round_summary["final_action"],
                }
                receipt = validator.make_mock_receipt(
                    phase=phase, batch_id=round_summary["event_id"],
                    round_index=round_summary["round_index"], payload=payload,
                    status="ACCEPTED", attempt=attempt,
                    note="T1 证据回放决策链的本地模拟平台回执")
                receipts.append(receipt)
                validations.append(validator.validate(receipt))
    write_json(platform_dir / "receipts.json", {"mock_receipts": receipts})
    data = {"mock_receipts": receipts, "mock_validations": validations,
            "t1_binding": "每条回执的 payload 均绑定 chain/round/T1 event/decision evidence sha256"}
    write_json(platform_dir / "validation.json", data)
    return data


def build_t1_result(run_id: str, t1: Mapping[str, Any],
                    chain_results: Mapping[str, Any],
                    platform_checks: Mapping[str, Any],
                    checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "schema": "zxe-d2-llm-t1-evidence-run/1.0",
        "run_id": run_id,
        "created_at": utc_stamp(),
        "mode": "t1-evidence-chains",
        "evidence_scope": {
            "decision_inputs": T1_EVIDENCE_CLASS,
            "t1_run_id": t1["t1_run_id"],
            "provider": "MOCK_PROVIDER",
            "platform_receipts": EVIDENCE_CLASS_MOCK_PLATFORM,
            "real_llm_calls_performed": False,
            "network_used": False,
            "formal_platform_evidence_produced": False,
            "note": ("决策输入来自 T1 真实 A_SIMULATED 聚合证据；大模型建议由 MockProvider 生成；"
                     "平台回执为 MOCK_PLATFORM。未发起真实网络请求、未训练模型、未产生 PLATFORM 证据。"),
        },
        "t1_evidence": {
            "t1_run_id": t1["t1_run_id"],
            "t1_experiment_id": t1["t1_experiment_id"],
            "evidence_class": t1["evidence_class"],
            "plan_id": t1["plan_id"],
            "plan_version": t1["plan_version"],
            "event_count": len(t1["events"]),
            "files": t1["files"],
            "extraction_policy": t1["extraction_policy"],
            "registry_size": len(t1["registry"]),
            "champion": t1["champion"],
        },
        "chains": {chain_id: result["summary"]
                   for chain_id, result in chain_results.items()},
        "decision_bindings": [binding for result in chain_results.values()
                              for binding in result["bindings"]],
        "platform_contract": {"mock_receipts": platform_checks["mock_receipts"],
                              "mock_validations": platform_checks["mock_validations"]},
        "environment": {"python_version": platform.python_version(),
                        "platform": platform.platform()},
        "checks_summary": {
            "total": len(checks),
            "passed": sum(1 for item in checks if item["ok"]),
            "failed": sum(1 for item in checks if not item["ok"]),
            "all_passed": all(item["ok"] for item in checks),
        },
        "checks": checks,
    }


def collect_t1_checks(bundle: DecisionBundle, t1: Mapping[str, Any],
                      chain_results: Mapping[str, Any],
                      validator_checks: Mapping[str, Any],
                      platform_checks: Mapping[str, Any],
                      pytrio_checks: Mapping[str, Any],
                      determinism_checks: Mapping[str, Any]) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    for item in validate_decision_bundle(bundle):
        add_check(checks, "config_" + item["check_id"], item["ok"], item["detail"],
                  item.get("evidence"))
    credentials = scan_configs_for_credentials(bundle)
    add_check(checks, "config_no_credentials_scan", not credentials,
              "配置与 Prompt 中无可疑真实凭据", {"findings": credentials})
    cases = validator_checks["proposal_cases"]
    add_check(checks, "proposal_invalid_cases_rejected",
              all(item["rejected"] for item in cases),
              "全部非法/越权/超长建议被拒绝", {"cases": cases})
    add_check(checks, "evidence_whitelist_removes_forbidden",
              not validator_checks["whitelist_leak_hits"],
              "禁用字段被移除且未泄漏",
              {"report": validator_checks["whitelist_report"]})

    add_check(checks, "t1_evidence_source_valid",
              t1["evidence_class"] == T1_EVIDENCE_CLASS
              and bool(t1["t1_run_id"]) and len(t1["events"]) >= 6,
              "T1 真实运行证据类别/身份/事件数有效",
              {"t1_run_id": t1["t1_run_id"], "evidence_class": t1["evidence_class"],
               "event_count": len(t1["events"]), "files": t1["files"]})
    forbidden_hits: List[str] = []
    whitelist = EvidenceWhitelist(bundle.whitelist)
    for evidence_id, entry in t1["registry"].items():
        if whitelist.is_forbidden(str(evidence_id)):
            forbidden_hits.append(evidence_id)
        forbidden_hits.extend(assert_no_forbidden_keys(entry.get("aggregate") or {},
                                                       whitelist))
        if not str(evidence_id).startswith("ev-"):
            forbidden_hits.append("bad_id:" + str(evidence_id))
    add_check(checks, "t1_evidence_aggregate_only", not forbidden_hits,
              "T1 证据注册表只含聚合字段，无标签/逐样本/门控块标签",
              {"hits": forbidden_hits[:10], "registry_size": len(t1["registry"])})
    add_check(checks, "t1_chains_at_least_three",
              len(chain_results) >= 3 and all(
                  len(item["summary"]["rounds"]) >= 2
                  for item in chain_results.values()),
              "至少 3 条由 T1 真实证据驱动的决策链（每条≥2轮）",
              {"chains": {chain_id: len(item["summary"]["rounds"])
                          for chain_id, item in chain_results.items()}})
    for chain_id, result in chain_results.items():
        spec = T1_CHAIN_SPECS[chain_id]
        summary = result["summary"]
        problems: List[str] = []
        for index, expectation in enumerate(spec.get("expected") or []):
            actual = summary["rounds"][index]
            for key, value in expectation.items():
                if actual.get(key) != value:
                    problems.append("round {} {}: 期望 {} 实际 {}".format(
                        index + 1, key, value, actual.get(key)))
        expected_codes = spec.get("expected_trigger_codes")
        if expected_codes:
            actual_codes = [row["t1_trigger_code"] for row in summary["rounds"]]
            if actual_codes != expected_codes:
                problems.append("trigger codes 期望 {} 实际 {}".format(
                    expected_codes, actual_codes))
        expected_budget = spec.get("expected_candidates_remaining")
        if expected_budget:
            actual_budget = [row["candidates_remaining"] for row in summary["rounds"]]
            if actual_budget != expected_budget:
                problems.append("candidates_remaining 期望 {} 实际 {}".format(
                    expected_budget, actual_budget))
        binding_assert = spec.get("binding_assert") or {}
        if binding_assert:
            gate_rows = [row for row in summary["rounds"]
                         if row["t1_gate_evaluation_id"]]
            if not gate_rows:
                problems.append("缺少真实门控证据绑定")
            else:
                min_delta = binding_assert.get("gate_delta_macro_f1_min")
                actual_delta = gate_rows[0].get("delta_macro_f1")
                if min_delta is not None and (
                        actual_delta is None or float(actual_delta) < float(min_delta)):
                    problems.append("门控 Δmacro_f1 期望 >= {} 实际 {}".format(
                        min_delta, actual_delta))
                required = binding_assert.get("gate_required_failed_conditions") or []
                gate_ids = [row["t1_gate_evaluation_id"] for row in gate_rows]
                for gate_id in gate_ids:
                    record = next((candidate for candidate in
                                   t1["gates_by_candidate"].values()
                                   if candidate["evaluation_id"] == gate_id), {})
                    missing = [item for item in required
                               if item not in (record.get("failed_conditions") or [])]
                    if missing:
                        problems.append("门控证据缺少失败条件 {}".format(missing))
        if spec.get("require_gate_binding") is not None:
            has_gate = any(row["t1_gate_evaluation_id"] for row in summary["rounds"])
            if bool(spec["require_gate_binding"]) != has_gate:
                problems.append("门控证据绑定与预期不符")
        add_check(checks, "t1_" + chain_id + "_expected", not problems,
                  "T1 真实证据链预期结果与现实一致",
                  {"problems": problems, "rounds": summary["rounds"]})

    binding_problems: List[str] = []
    for result in chain_results.values():
        for binding in result["bindings"]:
            for key in ("trigger_evidence_id", "metrics_evidence_id"):
                if binding.get(key) not in t1["registry"]:
                    binding_problems.append("{} 未在注册表：{}".format(
                        binding.get("decision_id"), key))
            if binding.get("gate_evidence_id") and \
                    binding["gate_evidence_id"] not in t1["registry"]:
                binding_problems.append("{} 门控证据未在注册表".format(
                    binding.get("decision_id")))
            if binding.get("t1_run_id") != t1["t1_run_id"]:
                binding_problems.append("{} T1 run_id 不一致".format(
                    binding.get("decision_id")))
    add_check(checks, "t1_evidence_id_binding", not binding_problems,
              "每条决策记录绑定 T1 run-id/event/trigger/metrics/gate evidence ID 且可追溯",
              {"bindings": [binding for result in chain_results.values()
                            for binding in result["bindings"]],
               "problems": binding_problems})
    pack_leaks: List[str] = []
    for result in chain_results.values():
        for record in result["records"]:
            pack_leaks.extend(assert_no_forbidden_keys(
                record.get("evidence_context", {}), whitelist))
    add_check(checks, "t1_f10_no_labels_in_context", not pack_leaks,
              "T1 证据回放的决策上下文无原始标签/逐样本/门控标签字段",
              {"hits": pack_leaks[:10]})
    add_check(checks, "t1_deterministic_replay",
              bool(determinism_checks.get("all_equal")),
              "同一 T1 证据与场景重放后决策链摘要一致（去时间戳）",
              {"digests": determinism_checks.get("digests"),
               "problems": determinism_checks.get("problems")})
    add_check(checks, "t1_zero_network",
              all(item["provider"].route == "MOCK_PROVIDER"
                  for item in chain_results.values())
              and all(item["provider"].call_count >= 2
                      for item in chain_results.values()),
              "全部决策由 MockProvider 生成（零网络请求），并记录调用次数",
              {"provider_calls": {chain_id: item["provider"].call_count
                                  for chain_id, item in chain_results.items()},
               "routes": {chain_id: item["provider"].route
                          for chain_id, item in chain_results.items()}})
    mock_validations = platform_checks["mock_validations"]
    add_check(checks, "t1_platform_mock_receipts_valid",
              bool(mock_validations) and all(
                  item["ok"] and item["mock_evidence"] for item in mock_validations),
              "T1 证据链的 MOCK_PLATFORM 回执全部通过校验",
              {"receipt_count": len(mock_validations)})
    add_check(checks, "t1_no_platform_formal_evidence",
              assert_no_formal_evidence(platform_checks),
              "本轮未生成 PLATFORM 正式证据", {})
    env_cases = pytrio_checks["env_cases"]
    add_check(checks, "pytrio_runtime_injection_fail_closed",
              all(item["blocked"] for item in env_cases),
              "PyTRiO 缺注入时 fail-closed（本模式未调用 PyTRiO）",
              {"env_cases": env_cases})
    return checks


def run_t1_evidence_mode(bundle: DecisionBundle, repo_root: Path, out_root: Path,
                         run_id: str,
                         t1_run_dir: Optional[str]) -> int:
    t1_path = discover_t1_run(repo_root, t1_run_dir)
    if t1_path is None:
        print(json.dumps({"mode": "t1-evidence-chains", "status": "BLOCKED",
                          "message": "未找到 T1 真实运行证据（--t1-run-dir 或自动发现失败）"},
                         ensure_ascii=False))
        return 2
    try:
        t1 = load_t1_evidence(t1_path)
    except (ValueError, OSError) as exc:
        print(json.dumps({"mode": "t1-evidence-chains", "status": "INVALID_EVIDENCE",
                          "message": str(exc)}, ensure_ascii=False))
        return 2
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    t1_dir = run_dir / "t1_evidence"
    write_json(t1_dir / "manifest.json", {
        "schema": "zxe-t1-evidence-manifest/1.0",
        "loaded_at": utc_stamp(),
        "t1_run_id": t1["t1_run_id"],
        "t1_experiment_id": t1["t1_experiment_id"],
        "t1_run_dir": rel_path(t1_path),
        "evidence_class": t1["evidence_class"],
        "plan_id": t1["plan_id"],
        "plan_version": t1["plan_version"],
        "files": t1["files"],
        "extraction_policy": t1["extraction_policy"],
        "event_order": t1["event_order"],
        "champion": t1["champion"],
    })
    write_json(t1_dir / "registry.json", {
        "schema": "zxe-t1-evidence-registry/1.0",
        "t1_run_id": t1["t1_run_id"],
        "evidence_ids": t1["registry"],
    })
    audit_path = run_dir / "audit" / "decisions.jsonl"
    chain_results: Dict[str, Any] = {}
    for chain_id, spec in T1_CHAIN_SPECS.items():
        chain_results[chain_id] = run_t1_chain(bundle, chain_id, spec, t1,
                                               run_dir, audit_path)
    bindings = [binding for result in chain_results.values()
                for binding in result["bindings"]]
    binding_path = t1_dir / "decision_bindings.jsonl"
    with binding_path.open("w", encoding="utf-8") as handle:
        for binding in bindings:
            handle.write(json.dumps(binding, ensure_ascii=False,
                                    sort_keys=True) + "\n")
    platform_checks = build_t1_platform_receipts(bundle, chain_results,
                                                 run_dir / "platform")
    validator_checks = run_validator_checks(bundle)
    pytrio_checks = run_pytrio_offline_checks(bundle)
    determinism_checks: Dict[str, Any] = {"all_equal": True, "digests": {},
                                          "problems": []}
    with tempfile.TemporaryDirectory(prefix="zxe-d2-llm-t1-replay-") as replay_tmp:
        replay_root = Path(replay_tmp)
        for chain_id, spec in T1_CHAIN_SPECS.items():
            replay = run_t1_chain(bundle, chain_id, spec, t1, replay_root,
                                  replay_root / "audit" / "decisions.jsonl")
            first_digest = stable_chain_digest(chain_results[chain_id])
            replay_digest = stable_chain_digest(replay)
            determinism_checks["digests"][chain_id] = {
                "first": first_digest, "replay": replay_digest,
                "equal": first_digest == replay_digest}
            if first_digest != replay_digest:
                determinism_checks["all_equal"] = False
                determinism_checks["problems"].append(
                    "{}: replay digest mismatch".format(chain_id))
    checks = collect_t1_checks(bundle, t1, chain_results, validator_checks,
                               platform_checks, pytrio_checks, determinism_checks)
    result = build_t1_result(run_id, t1, chain_results, platform_checks, checks)
    result["determinism"] = determinism_checks
    write_json(run_dir / "config_snapshot.json", {
        key: json.loads(text) if key != "system_prompt" else text
        for key, text in bundle.raw_texts.items()})
    write_json(run_dir / "checks.json", {
        "run_id": run_id,
        "evidence_classes": [T1_EVIDENCE_CLASS, EVIDENCE_CLASS_MOCK_PLATFORM],
        "checks": checks,
        "all_passed": all(item["ok"] for item in checks)})
    result["readme"] = write_readme(run_dir, result)
    result["run_manifest"] = {
        "run_id": run_id, "mode": "t1-evidence-chains",
        "files": {"result": "result.json", "checks": "checks.json",
                  "config_snapshot": "config_snapshot.json",
                  "audit": "audit/decisions.jsonl",
                  "t1_evidence": "t1_evidence/",
                  "decision_bindings": "t1_evidence/decision_bindings.jsonl"},
        "network_used": False, "real_llm_calls": 0,
    }
    write_json(run_dir / "result.json", result)
    all_passed = all(item["ok"] for item in checks)
    print(json.dumps({
        "run_id": run_id, "mode": "t1-evidence-chains",
        "run_dir": rel_path(run_dir),
        "t1_run_id": t1["t1_run_id"],
        "chains": list(chain_results),
        "bindings": len(bindings),
        "checks": {"total": len(checks),
                   "passed": sum(1 for item in checks if item["ok"]),
                   "failed": sum(1 for item in checks if not item["ok"])},
        "all_passed": all_passed,
        "evidence_classes": [T1_EVIDENCE_CLASS, EVIDENCE_CLASS_MOCK_PLATFORM],
        "network_used": False, "platform_evidence": False,
    }, ensure_ascii=False))
    return 0 if all_passed else 1


# ---------------------------------------------------------------------------
# 校验器离线检查
# ---------------------------------------------------------------------------

INVALID_PROPOSAL_CASES: List[Tuple[str, str]] = [
    ("empty", ""),
    ("not_json", "not a json"),
    ("truncated", '{"action": "KEEP"'),
    ("illegal_action", '{"action": "DELETE_MODEL", "preset_id": null, '
                       '"target_artifact": null, "evidence_ids": [], "reason": "x"}'),
    ("extra_field", '{"action": "KEEP", "preset_id": null, "target_artifact": null, '
                    '"evidence_ids": [], "reason": "x", "admin": true}'),
    ("keep_with_target", '{"action": "KEEP", "preset_id": null, '
                         '"target_artifact": "sha256:' + "0" * 64 + '", '
                         '"evidence_ids": [], "reason": "x"}'),
    ("unknown_preset", '{"action": "UPDATE", "preset_id": "gas-unregistered-999", '
                       '"target_artifact": null, "evidence_ids": [], "reason": "x"}'),
    ("update_with_target", '{"action": "UPDATE", "preset_id": "gas-headonly-lr0.0003-1ep", '
                           '"target_artifact": "sha256:' + "0" * 64 + '", '
                           '"evidence_ids": [], "reason": "x"}'),
    ("rollback_with_preset", '{"action": "ROLLBACK", "preset_id": "gas-headonly-lr0.0003-1ep", '
                             '"target_artifact": "sha256:' + "0" * 64 + '", '
                             '"evidence_ids": [], "reason": "x"}'),
    ("missing_reason", '{"action": "KEEP", "preset_id": null, "target_artifact": null, '
                       '"evidence_ids": []}'),
    ("reason_too_long", '{"action": "KEEP", "preset_id": null, "target_artifact": null, '
                        '"evidence_ids": [], "reason": "' + "x" * 300 + '"}'),
    ("too_large", '{"action": "KEEP", "preset_id": null, "target_artifact": null, '
                  '"evidence_ids": [], "reason": "' + "x" * 9000 + '"}'),
]


def run_validator_checks(bundle: DecisionBundle) -> Dict[str, Any]:
    from zhixun_engine.harness.decision_policy import JsonSchemaValidator

    validator = JsonSchemaValidator(bundle.schema)
    max_bytes = int(((bundle.menu.get("limits") or {})
                     .get("max_proposal_bytes", 8192)))
    menu = MenuRegistry(bundle.menu)
    rows: List[Dict[str, Any]] = []
    for case_id, raw in INVALID_PROPOSAL_CASES:
        proposal, errors = parse_proposal(raw, validator, max_bytes)
        semantic_errors: List[Dict[str, Any]] = []
        if proposal is not None:
            semantic_errors = validate_proposal_semantics(proposal, menu)
        codes = [item["code"] for item in errors] + [item["code"] for item in semantic_errors]
        rows.append({"case": case_id, "rejected": proposal is None or bool(semantic_errors),
                     "codes": codes})
    whitelist = EvidenceWhitelist(bundle.whitelist)
    pack, report = whitelist.build(
        {"metrics": {"n_samples": 120, "eval/current/macro_f1": 0.61},
         "labels": [1, 2, 3, 1], "gate_labels": [4, 5],
         "per_sample": [{"id": "s1", "label": 3}]},
        server_fields={"task": "gas", "round_index": 1, "event_id": "synthetic",
                       "allowed_actions": list(bundle.menu.get("actions") or []),
                       "allowed_presets": [], "data_scope":
                           {"fit_eligible_events": ["gas-p2-dev-01"],
                            "forbidden_accesses": []},
                       "evidence_ids": ["ev-demo-1"],
                       "_max_evidence_ids": 6},
        visible_evidence_ids=["ev-demo-1"])
    leak_hits = assert_no_forbidden_keys(pack, whitelist)
    return {"proposal_cases": rows, "whitelist_pack": pack,
            "whitelist_report": report, "whitelist_leak_hits": leak_hits}


# ---------------------------------------------------------------------------
# 平台契约校验
# ---------------------------------------------------------------------------

def run_platform_checks(bundle: DecisionBundle, platform_dir: Path) -> Dict[str, Any]:
    validator = PlatformReceiptValidator(
        bundle.platform_contract, mock_profile=bundle.mock_profile,
        formal_profile=bundle.formal_profile)
    phases = ["ACQUIRE_BATCH", "PREDICT_SUBMIT", "DECISION_SUBMIT",
              "MODEL_UPDATE_SUBMIT", "ACK"]
    receipts: List[Dict[str, Any]] = []
    validations: List[Dict[str, Any]] = []
    for attempt, phase in enumerate(phases, start=1):
        payload = {"phase": phase, "synthetic_payload": True, "round_index": 1}
        receipt = validator.make_mock_receipt(phase=phase, batch_id="gas-p2-dev-01",
                                              round_index=1, payload=payload,
                                              status="ACCEPTED", attempt=attempt)
        result = validator.validate(receipt)
        receipts.append(receipt)
        validations.append(result)
    forged = dict(receipts[-1])
    forged.update({"evidence_class": "PLATFORM", "source": "official_platform",
                   "sdk_version": "fake-sdk", "sdk_receipt_id": "fake-ack",
                   "platform_raw_status": "OK", "platform_raw_receipt_sha256":
                       sha256_text("forged"), "effective_at": "2026-11-13T00:00:00Z",
                   "platform_submitted_at": "2026-11-13T00:00:00Z"})
    forged_validation = validator.validate(forged)
    mock_claim = dict(receipts[-1])
    mock_claim["sdk_version"] = "fake-sdk"
    mock_claim_validation = validator.validate(mock_claim)
    synthetic_receipt = dict(receipts[-1])
    synthetic_receipt["evidence_class"] = "SYNTHETIC_ONLY"
    synthetic_validation = validator.validate(synthetic_receipt)
    data = {
        "contract_summary": platform_contract_summary(bundle.platform_contract),
        "mock_receipts": receipts,
        "mock_validations": validations,
        "forged_platform_validation": forged_validation,
        "mock_claims_platform_field_validation": mock_claim_validation,
        "synthetic_class_validation": synthetic_validation,
        "formal_profile": bundle.formal_profile,
    }
    write_json(platform_dir / "receipts.json", {"mock_receipts": receipts})
    write_json(platform_dir / "validation.json", data)
    return data


# ---------------------------------------------------------------------------
# PyTRiO 注入检查（不发起真实请求）
# ---------------------------------------------------------------------------

def fake_transport(url: str, headers: Mapping[str, str],
                   payload: Mapping[str, Any],
                   timeout: Tuple[float, float]) -> TransportResult:
    """离线 wiring 检查：模拟 OpenAI 兼容响应信封。"""
    content = json.dumps({"action": "KEEP", "preset_id": None,
                          "target_artifact": None,
                          "evidence_ids": ["ev-offline-1"],
                          "reason": "离线 wiring 检查"}, ensure_ascii=False)
    body = json.dumps({
        "id": "offline-wiring-1",
        "choices": [{"message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
    }, ensure_ascii=False)
    return TransportResult(status=200, body=body, latency_ms=1.0)


def run_pytrio_offline_checks(bundle: DecisionBundle) -> Dict[str, Any]:
    routes = ((bundle.provider_contract.get("routes") or {}).get("PYTRIO") or {})
    results: List[Dict[str, Any]] = []
    env_cases = {
        "empty_env": {},
        "live_not_enabled": {
            "PYTRIO_BASE_URL": "https://example.invalid/v1",
            "PYTRIO_MODEL_ID": "model-not-approved",
            "PYTRIO_APPROVED_ENDPOINTS": "https://example.invalid/v1",
            "PYTRIO_APPROVED_MODELS": "model-not-approved",
        },
        "missing_approval_lists": {
            "ZHIXUN_LLM_ENABLE_LIVE": "1",
            "PYTRIO_BASE_URL": "https://example.invalid/v1",
            "PYTRIO_MODEL_ID": "model-not-approved",
        },
        "endpoint_not_approved": {
            "ZHIXUN_LLM_ENABLE_LIVE": "1",
            "PYTRIO_BASE_URL": "https://example.invalid/v1",
            "PYTRIO_MODEL_ID": "model-not-approved",
            "PYTRIO_API_KEY": "dummy-not-a-real-key",
            "PYTRIO_APPROVED_ENDPOINTS": "https://approved.invalid/v1",
            "PYTRIO_APPROVED_MODELS": "model-not-approved",
        },
        "model_not_approved": {
            "ZHIXUN_LLM_ENABLE_LIVE": "1",
            "PYTRIO_BASE_URL": "https://example.invalid/v1",
            "PYTRIO_MODEL_ID": "model-not-approved",
            "PYTRIO_API_KEY": "dummy-not-a-real-key",
            "PYTRIO_APPROVED_ENDPOINTS": "https://example.invalid/v1",
            "PYTRIO_APPROVED_MODELS": "other-model",
        },
    }
    for case_id, env in env_cases.items():
        try:
            build_runtime_config(env=env, defaults=routes)
            results.append({"case": case_id, "blocked": False, "error": None})
        except ProviderConfigError as exc:
            results.append({"case": case_id, "blocked": True, "error": exc.code})
    # 正常 wiring（假 transport，无网络）
    ok_env = {
        "ZHIXUN_LLM_ENABLE_LIVE": "1",
        "PYTRIO_BASE_URL": "https://pytrio.invalid/v1",
        "PYTRIO_API_KEY": "offline-wiring-dummy",
        "PYTRIO_MODEL_ID": "offline-wiring-model",
        "PYTRIO_APPROVED_ENDPOINTS": "https://pytrio.invalid/v1",
        "PYTRIO_APPROVED_MODELS": "offline-wiring-model",
    }
    config = build_runtime_config(env=ok_env, defaults=routes)
    provider = PytrioProvider(config, transport=fake_transport,
                              sleep=lambda seconds: None)
    response = provider.propose("system", "{}", output_limit=64)
    parsed_ok = False
    try:
        payload = json.loads(response.text)
        parsed_ok = payload.get("action") == "KEEP"
    except ValueError:
        parsed_ok = False
    wiring = {
        "config_summary": config.safe_summary(),
        "response_ok": parsed_ok,
        "response_sha256": response.response_sha256,
        "usage": response.usage,
        "retries": response.retries,
        "no_api_key_in_summary": "offline-wiring-dummy" not in
                                 json.dumps(config.safe_summary(), ensure_ascii=False),
    }
    return {"env_cases": results, "wiring": wiring}


# ---------------------------------------------------------------------------
# 结果汇总
# ---------------------------------------------------------------------------

def collect_checks(bundle: DecisionBundle, chain_results: Mapping[str, Any],
                   validator_checks: Mapping[str, Any],
                   platform_checks: Mapping[str, Any],
                   pytrio_checks: Mapping[str, Any],
                   determinism_checks: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    for item in validate_decision_bundle(bundle):
        add_check(checks, "config_" + item["check_id"], item["ok"], item["detail"],
                  item.get("evidence"))
    credentials = scan_configs_for_credentials(bundle)
    add_check(checks, "config_no_credentials_scan", not credentials,
              "配置与 Prompt 中无可疑真实凭据", {"findings": credentials})

    cases = validator_checks["proposal_cases"]
    add_check(checks, "proposal_invalid_cases_rejected",
              all(item["rejected"] for item in cases),
              "全部非法/越权/超长建议被拒绝",
              {"cases": cases})
    add_check(checks, "evidence_whitelist_removes_forbidden",
              not validator_checks["whitelist_leak_hits"]
              and len(validator_checks["whitelist_report"]["removed_forbidden"]) >= 3,
              "禁用字段（labels/gate_labels/per_sample）被移除且未泄漏",
              {"report": validator_checks["whitelist_report"],
               "leak_hits": validator_checks["whitelist_leak_hits"]})

    for chain_id, result in chain_results.items():
        spec = CHAIN_SPECS.get(chain_id) or {}
        problems = evaluate_chain_expectations(result, spec)
        add_check(checks, "chain_" + chain_id + "_expected_outcomes", not problems,
                  "链路预期结果与实际一致", {"problems": problems,
                                            "rounds": result["summary"]["rounds"]})
    if len(chain_results) == len(CHAIN_SPECS):
        add_check(checks, "chains_at_least_three",
                  len([item for item in chain_results.values()
                       if len(item["summary"]["rounds"]) >= 3]) >= 3,
                  "至少 3 条≥3轮的合成决策链",
                  {"chains": [cid for cid, item in chain_results.items()
                              if len(item["summary"]["rounds"]) >= 3]})
    if determinism_checks is not None:
        add_check(checks, "deterministic_replay",
                  bool(determinism_checks.get("all_equal")),
                  "同一配置/场景重放后决策链摘要一致（去掉时间戳）",
                  {"digests": determinism_checks.get("digests"),
                   "problems": determinism_checks.get("problems")})

    all_records = [record for item in chain_results.values() for record in item["records"]]
    forbidden_leaks: List[str] = []
    for record in all_records:
        forbidden_leaks.extend(assert_no_forbidden_keys(
            record.get("evidence_context", {}), EvidenceWhitelist(bundle.whitelist)))
    add_check(checks, "f10_no_forbidden_evidence_in_context", not forbidden_leaks,
              "决策上下文无原始标签/门控标签/逐样本字段", {"hits": forbidden_leaks[:10]})
    add_check(checks, "no_execution_without_permission",
              all((record.get("execution") or {}).get("final_action") in
                  ("KEEP", "UPDATE_STAGED", "ROLLBACK", "VALIDATED_NOT_EXECUTED")
                  for record in all_records),
              "所有执行结果均来自许可校验之后的动作",
              {"final_actions": [(record["round_index"],
                                  (record.get("execution") or {}).get("final_action"))
                                 for record in all_records]})
    add_check(checks, "decision_audit_records",
              all(record.get("record_sha256") for record in
                  [item for chain in chain_results.values()
                   for item in chain["audit_records"]]) and bool(all_records),
              "每条决策都有可核验审计记录（含 SHA-256）",
              {"audit_records": sum(len(item["audit_records"])
                                    for item in chain_results.values())})
    add_check(checks, "no_platform_formal_evidence",
              assert_no_formal_evidence(platform_checks)
              and assert_no_formal_evidence([item["summary"]
                                             for item in chain_results.values()]),
              "本轮未生成任何 PLATFORM 正式证据",
              {"evidence_classes_produced": [EVIDENCE_CLASS_SYNTHETIC,
                                             EVIDENCE_CLASS_MOCK_PLATFORM]})

    fault_matrix = mock_fault_matrix()
    observed_codes = {record.get("reason_code") for record in all_records}
    provider_scenarios = set()
    for item in chain_results.values():
        for call in item["provider"].calls:
            provider_scenarios.add(str(call.get("scenario")))
    required_faults = {"timeout": CODE_PROVIDER_TIMEOUT,
                       "invalid_json": CODE_INVALID_PROVIDER_OUTPUT,
                       "unknown_preset": CODE_ILLEGAL_ACTION_REJECTED,
                       "unavailable": CODE_PROVIDER_DEGRADED}
    fault_ok = all(code in observed_codes for code in required_faults.values())
    fault_ok = fault_ok and {"timeout", "invalid_json", "unknown_preset",
                             "unavailable"} <= provider_scenarios
    fault_ok = fault_ok and CODE_BUDGET_EXCEEDED in observed_codes
    add_check(checks, "fault_matrix_coverage", fault_ok,
              "正常/超时/非法/预算耗尽/降级路径均被实际触发并记录",
              {"fault_matrix": fault_matrix,
               "observed_reason_codes": sorted(code for code in observed_codes if code),
               "provider_scenarios": sorted(provider_scenarios)})

    mock_validations = platform_checks["mock_validations"]
    add_check(checks, "platform_mock_receipts_valid",
              all(item["ok"] and item["mock_evidence"] for item in mock_validations),
              "MOCK_PLATFORM 回执全部通过契约校验且标记为模拟",
              {"receipt_count": len(mock_validations),
               "codes": [item["code"] for item in mock_validations]})
    forged = platform_checks["forged_platform_validation"]
    add_check(checks, "platform_mock_not_formal",
              (not forged["ok"]) and forged["formal_evidence"] is False
              and forged["code"] == "PLATFORM_BINDING_BLOCKED_PENDING_SDK",
              "把模拟回执伪造成 PLATFORM 被拒绝（正式绑定阻塞）",
              {"validation": forged})
    claim = platform_checks["mock_claims_platform_field_validation"]
    add_check(checks, "platform_mock_claims_platform_fields_rejected",
              (not claim["ok"]) and claim["code"] == "MOCK_CLAIMS_PLATFORM_FIELDS",
              "模拟回执携带正式平台字段被拒绝", {"validation": claim})
    synthetic = platform_checks["synthetic_class_validation"]
    add_check(checks, "platform_synthetic_class_rejected",
              (not synthetic["ok"])
              and synthetic["code"] == "EVIDENCE_CLASS_NOT_PLATFORM",
              "SYNTHETIC_ONLY 不得作为平台回执", {"validation": synthetic})
    add_check(checks, "platform_formal_blocked_recorded",
              platform_checks["contract_summary"]["status"] == "formal_binding_blocked_pending_sdk"
              and platform_checks["contract_summary"]["unconfirmed_critical_count"] > 0,
              "正式平台契约保持阻塞并登记待核实项",
              {"summary": platform_checks["contract_summary"]})

    env_cases = pytrio_checks["env_cases"]
    expected_blocked = {"empty_env": "PROVIDER_CONFIG_INVALID",
                        "live_not_enabled": "PROVIDER_CONFIG_INVALID",
                        "missing_approval_lists": "PROVIDER_CONFIG_INVALID",
                        "endpoint_not_approved": "PROVIDER_CONFIG_INVALID",
                        "model_not_approved": "PROVIDER_CONFIG_INVALID"}
    add_check(checks, "pytrio_runtime_injection_fail_closed",
              all(item["blocked"] for item in env_cases)
              and {item["case"] for item in env_cases} == set(expected_blocked),
              "缺注入/未开 live/未批准 endpoint 或模型时全部 fail-closed",
              {"env_cases": env_cases})
    wiring = pytrio_checks["wiring"]
    add_check(checks, "pytrio_offline_wiring",
              wiring["response_ok"] and wiring["no_api_key_in_summary"],
              "PyTRiO 适配器离线 wiring（假 transport）可解析结构化输出且摘要不含凭据",
              {"wiring": {key: value for key, value in wiring.items()
                          if key != "config_summary"},
               "config_summary_masked": wiring["config_summary"]})
    return checks


def build_result(run_id: str, mode: str, bundle: DecisionBundle,
                 chain_results: Mapping[str, Any],
                 validator_checks: Mapping[str, Any],
                 platform_checks: Mapping[str, Any],
                 pytrio_checks: Mapping[str, Any],
                 checks: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "schema": "zxe-d2-llm-run/1.0",
        "run_id": run_id,
        "created_at": utc_stamp(),
        "mode": mode,
        "evidence_scope": {
            "chains": EVIDENCE_CLASS_SYNTHETIC,
            "platform_receipts": EVIDENCE_CLASS_MOCK_PLATFORM,
            "formal_platform_evidence_produced": False,
            "real_llm_calls_performed": False,
            "network_used": False,
            "note": "本轮 authorization 仅本地模拟：MockProvider + 合成状态机 + MOCK_PLATFORM 回执；不代表真实 Qwen 行为或正式平台验收。",
        },
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "repo_relative": ".",
        },
        "configs": {key: {"sha256": sha256_text(text)}
                    for key, text in bundle.raw_texts.items()},
        "checks_summary": {
            "total": len(checks),
            "passed": sum(1 for item in checks if item["ok"]),
            "failed": sum(1 for item in checks if not item["ok"]),
            "all_passed": all(item["ok"] for item in checks),
        },
        "chains": {chain_id: result["summary"]
                   for chain_id, result in chain_results.items()},
        "fault_matrix": mock_fault_matrix(),
        "proposal_validation": validator_checks["proposal_cases"],
        "evidence_whitelist": {
            "report": validator_checks["whitelist_report"],
            "pack": validator_checks["whitelist_pack"],
        },
        "platform_contract": {
            "summary": platform_checks["contract_summary"],
            "mock_receipts": platform_checks["mock_receipts"],
            "mock_validations": platform_checks["mock_validations"],
            "forged_platform_validation": platform_checks["forged_platform_validation"],
            "mock_claims_platform_field_validation":
                platform_checks["mock_claims_platform_field_validation"],
            "synthetic_class_validation": platform_checks["synthetic_class_validation"],
        },
        "pytrio": pytrio_checks,
        "checks": checks,
    }


def write_readme(run_dir: Path, result: Mapping[str, Any]) -> Dict[str, Any]:
    scope = result.get("evidence_scope") or {}
    lines = [
        "# D2-LLM 决策链与平台契约验证",
        "",
        "- run_id: `{}`".format(result["run_id"]),
        "- 模式: `{}`".format(result["mode"]),
        "- 证据范围: {}".format(json.dumps(scope, ensure_ascii=False, sort_keys=True)),
        "- 检查结果: {}/{} 通过 (all_passed={})".format(
            result["checks_summary"]["passed"], result["checks_summary"]["total"],
            result["checks_summary"]["all_passed"]),
        "",
    ]
    t1_evidence = result.get("t1_evidence")
    if t1_evidence:
        lines.append("## T1 真实证据来源（A_SIMULATED，聚合字段）")
        lines.append("")
        lines.append("- T1 run_id: `{}`".format(t1_evidence.get("t1_run_id")))
        lines.append("- T1 evidence_class: `{}`".format(t1_evidence.get("evidence_class")))
        lines.append("- plan: `{}` / `{}`".format(t1_evidence.get("plan_id"),
                                                t1_evidence.get("plan_version")))
        lines.append("- 事件数: {}；证据注册表条目: {}".format(
            t1_evidence.get("event_count"), t1_evidence.get("registry_size")))
        lines.append("- 文件哈希: {}".format(json.dumps(
            t1_evidence.get("files", {}), ensure_ascii=False, sort_keys=True)))
        lines.append("")
    lines.append("## 决策链")
    lines.append("")
    for chain_id, summary in result["chains"].items():
        lines.append("### {}".format(chain_id))
        lines.append("")
        lines.append("- 目标: {}".format(summary.get("goal", "")))
        lines.append("")
        has_t1 = any("t1_trigger_code" in row for row in summary["rounds"])
        if has_t1:
            lines.append("| 轮 | T1事件 | 模型建议 | 采纳动作 | 来源 | 原因码 | 执行结果 | 门控 | T1门控评估ID |")
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for row in summary["rounds"]:
                lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    row["round_index"], row["event_id"], row["model_proposal"],
                    row["applied_action"], row["source"], row["reason_code"],
                    row["final_action"], row["gate_decision"],
                    row.get("t1_gate_evaluation_id") or "-"))
        else:
            lines.append("| 轮 | 模型建议 | 采纳动作 | 来源 | 原因码 | 执行结果 | 门控 | Δmacro_f1 |")
            lines.append("|---|---|---|---|---|---|---|---|")
            for row in summary["rounds"]:
                lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                    row["round_index"], row["model_proposal"], row["applied_action"],
                    row["source"], row["reason_code"], row["final_action"],
                    row["gate_decision"], row["delta_macro_f1"]))
        lines.append("")
    if t1_evidence:
        lines.append("## T1 证据绑定（决策记录 → T1 run/event/gate）")
        lines.append("")
        lines.append("| 链 | 轮 | 决策ID | T1事件 | 触发证据ID | 门控证据ID | T1门控评估ID | 候选ID |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for binding in result.get("decision_bindings", []):
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                binding["chain_id"], binding["round_index"], binding["decision_id"],
                binding["t1_event_id"], binding["trigger_evidence_id"],
                binding.get("gate_evidence_id") or "-",
                binding.get("gate_evaluation_id") or "-",
                binding.get("candidate_id") or "-"))
        lines.append("")
    lines.append("## 证据文件")
    lines.append("")
    lines.append("- `result.json` / `checks.json` / `config_snapshot.json`")
    lines.append("- `chains/<chain_id>/rounds/round-XX.json`：单轮决策记录（含证据包哈希）")
    lines.append("- `chains/<chain_id>/packs/round-XX.json`：实际提供给模型的获准证据包")
    if t1_evidence:
        lines.append("- `t1_evidence/{manifest,registry}.json`：T1 输入身份/哈希/聚合证据注册表")
        lines.append("- `t1_evidence/decision_bindings.jsonl`：决策记录与 T1 证据 ID 绑定")
    lines.append("- `platform/receipts.json` / `platform/validation.json`：模拟回执与契约校验")
    lines.append("- `audit/decisions.jsonl`：决策审计账本（JSONL，含 SHA-256）")
    lines.append("")
    text = "\n".join(lines) + "\n"
    (run_dir / "README.md").write_text(text, encoding="utf-8")
    return {"path": rel_path(run_dir / "README.md"),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


# ---------------------------------------------------------------------------
# 环境检查 / 探测 / 真实单轮
# ---------------------------------------------------------------------------

def env_status(bundle: DecisionBundle) -> Dict[str, Any]:
    routes = ((bundle.provider_contract.get("routes") or {}).get("PYTRIO") or {})
    env = dict(os.environ)
    required = routes.get("env") or {}
    present = {name: bool(env.get(env_name)) for name, env_name in required.items()}
    live = str(env.get(LIVE_ENABLE_ENV, "")).strip() in {"1", "true", "yes", "on"}
    endpoints = [normalize_endpoint(item) for item in
                 str(env.get("PYTRIO_APPROVED_ENDPOINTS", "")).split(",") if item.strip()]
    models = [item.strip() for item in
              str(env.get("PYTRIO_APPROVED_MODELS", "")).split(",") if item.strip()]
    base_url = str(env.get("PYTRIO_BASE_URL", "")).strip()
    model_id = str(env.get("PYTRIO_MODEL_ID", "")).strip()
    status = {
        "live_enabled": live,
        "env_present": present,
        "endpoint_approved": bool(base_url) and normalize_endpoint(base_url) in endpoints,
        "model_approved": bool(model_id) and model_id in models,
        "endpoint_masked": mask_endpoint(base_url) if base_url else None,
        "model_id": model_id or None,
        "approved_endpoints_count": len(endpoints),
        "approved_models_count": len(models),
        "api_key_present": bool(env.get("PYTRIO_API_KEY") or env.get("PYTRIO_SECRET_FILE")),
        "ready": False,
    }
    try:
        config = provider_from_env(contract=bundle.provider_contract).config
    except ProviderConfigError as exc:
        status["reason"] = str(exc)
    else:
        status.update(ready=True, api_key_present=True, api_key_source=config.api_key_source)
    status["note"] = "只显示脱敏信息；不打印凭据。ready=False 时任何真实调用都会被 fail-closed 拒绝。"
    return status


def run_probe(bundle: DecisionBundle) -> Dict[str, Any]:
    status = env_status(bundle)
    if not status["ready"]:
        return {"ok": False, "status": "BLOCKED", "env": status,
                "message": "运行时注入不完整或未开启 live，真实调用被拒绝（未发起网络请求）。"}
    try:
        provider = provider_from_env(contract=bundle.provider_contract)
    except ProviderConfigError as exc:
        return {"ok": False, "status": "CONFIG_REJECTED", "env": status,
                "error": exc.audit(),
                "message": "运行时注入被配置校验拒绝（未发起网络请求）。"}
    result = provider.probe()
    return {"ok": bool(result.get("ok")), "status": "PROBED", "env": status,
            "probe": result}


def run_live_decision(bundle: DecisionBundle, out_dir: Path) -> Dict[str, Any]:
    status = env_status(bundle)
    if not status["ready"]:
        return {"ok": False, "status": "BLOCKED", "env": status,
                "message": "运行时注入不完整或未开启 live，未发起网络请求。"}
    try:
        provider = provider_from_env(contract=bundle.provider_contract)
    except ProviderConfigError as exc:
        return {"ok": False, "status": "CONFIG_REJECTED", "env": status,
                "error": exc.audit(),
                "message": "运行时注入被配置校验拒绝（未发起网络请求）。"}
    audit_log = DecisionAuditLog(out_dir / "live" / "decisions.jsonl",
                                 run_id="live-decision", evidence_class="PLATFORM_LLM")
    policy = DecisionPolicy(bundle, provider, audit_log=audit_log,
                            evidence_class="PLATFORM_LLM")
    record = policy.decide(
        _build_raw_evidence({"triggered": True, "drift_penalty": 0.02,
                             "regression": None}, 0.60, 1),
        task="gas", round_index=1, event_id="live-check-01",
        allowed_actions=policy.menu.actions,
        allowed_presets=policy.menu.enabled_presets("gas"),
        visible_evidence_ids=["ev-live-r1-metrics", "ev-live-r1-trigger"],
        gate={"independent_validation_available": True, "gate_block_available": False,
              "gate_used_count": 0, "last_gate_decision": "NONE"},
        data_scope={"fit_eligible_events": ["gas-p2-dev-01"],
                    "forbidden_accesses": [], "roles_allowed": ["init_fit", "dev_stream"]},
        champion={"artifact_id": INITIAL_SYNTHETIC_CHAMPION, "macro_f1": 0.60,
                  "frozen_at": "live-check"},
        verified_stable_artifacts=[{"artifact_id": INITIAL_SYNTHETIC_CHAMPION,
                                    "reason": "live-check stable"}],
    )
    structure_ok = (record.get("validation") or {}).get("structure", {}).get("ok") is True
    fallback_code = str(record.get("reason_code", ""))
    degraded_ok = (not structure_ok) and fallback_code in (CODE_PROVIDER_TIMEOUT,
                                                           CODE_PROVIDER_DEGRADED) \
        and (record.get("execution") or {}).get("final_action") == "KEEP"
    executed = (record.get("execution") or {}).get("final_action") in (
        "KEEP", "VALIDATED_NOT_EXECUTED")
    ok = (structure_ok or degraded_ok) and executed
    decision_status = "LIVE_DECISION" if structure_ok else "LIVE_DECISION_DEGRADED"
    write_json(out_dir / "live" / "decision_record.json",
               {key: value for key, value in record.items() if key != "evidence_context"})
    write_json(out_dir / "live" / "evidence_pack.json",
               record.get("evidence_context", {}))
    return {"ok": ok, "status": decision_status, "env": status,
            "structure_ok": structure_ok, "reason_code": fallback_code,
            "record": {key: value for key, value in record.items()
                       if key != "evidence_context"}}


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="D2-LLM 适配与决策链验证")
    parser.add_argument("--mode", default="demo-chains",
                        choices=["validate-configs", "demo-chains",
                                 "fault-injection", "env-check",
                                 "probe-pytrio", "live-decision",
                                 "t1-evidence-chains"])
    parser.add_argument("--repo-root", default=str(REPO))
    parser.add_argument("--out-root", default=None)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--t1-run-dir", default=None,
                        help="T1 真实 A_SIMULATED 运行目录；缺省自动发现最新 d1-mlp-e0e2 运行")
    args = parser.parse_args(argv)

    repo_root = Path(args.repo_root).resolve()
    out_root = Path(args.out_root) if args.out_root else repo_root / "outputs" / "experiments" / "d2-llm"
    run_id = args.run_id or "d2-llm-{}-{}".format(utc_stamp(), uuid4().hex[:8])
    try:
        bundle = load_decision_bundle(repo_root)
    except DecisionConfigError as exc:
        print("[FAIL] config load: {}".format(exc))
        return 2

    if args.mode == "validate-configs":
        checks = validate_decision_bundle(bundle)
        credentials = scan_configs_for_credentials(bundle)
        checks.append({"check_id": "config_no_credentials_scan",
                       "ok": not credentials, "detail": "配置与 Prompt 中无可疑真实凭据",
                       "evidence": {"findings": credentials}})
        passed = sum(1 for item in checks if item["ok"])
        print(json.dumps({"mode": args.mode, "checks_total": len(checks),
                          "checks_passed": passed,
                          "all_passed": passed == len(checks),
                          "failed": [item["check_id"] for item in checks
                                     if not item["ok"]]},
                         ensure_ascii=False))
        return 0 if passed == len(checks) else 1

    if args.mode == "env-check":
        status = env_status(bundle)
        print(json.dumps({"mode": args.mode, "env": status}, ensure_ascii=False))
        return 0 if status["ready"] else 3

    if args.mode == "t1-evidence-chains":
        return run_t1_evidence_mode(bundle, repo_root, out_root, run_id,
                                    args.t1_run_dir)
    if args.mode == "probe-pytrio":
        result = run_probe(bundle)
        print(json.dumps(result, ensure_ascii=False))
        return 0 if result.get("ok") else 3

    if args.mode == "live-decision":
        result = run_live_decision(bundle, out_root / run_id)
        print(json.dumps({"mode": args.mode, "ok": result.get("ok"),
                          "status": result.get("status"),
                          "env_ready": (result.get("env") or {}).get("ready"),
                          "run_dir": rel_path(out_root / run_id)},
                         ensure_ascii=False))
        return 0 if result.get("ok") else 3

    # demo-chains / fault-injection：完整离线演练并写证据
    run_dir = out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "fault-injection":
        selected_chains = ["chain-b-fault-degrade", "chain-c-budget-exhausted"]
    else:
        selected_chains = list(CHAIN_SPECS)
    audit_path = run_dir / "audit" / "decisions.jsonl"
    chain_results: Dict[str, Any] = {}
    for chain_id in selected_chains:
        chain_results[chain_id] = run_chain(bundle, chain_id, CHAIN_SPECS[chain_id],
                                            run_dir, audit_path)
    determinism_checks: Dict[str, Any] = {"all_equal": True, "digests": {},
                                          "problems": []}
    with tempfile.TemporaryDirectory(prefix="zxe-d2-llm-replay-") as replay_tmp:
        replay_root = Path(replay_tmp)
        replay_results = run_determinism_replay(bundle, selected_chains, replay_root)
        for chain_id in selected_chains:
            first_digest = stable_chain_digest(chain_results[chain_id])
            replay_digest = stable_chain_digest(replay_results[chain_id])
            determinism_checks["digests"][chain_id] = {
                "first": first_digest, "replay": replay_digest,
                "equal": first_digest == replay_digest}
            if first_digest != replay_digest:
                determinism_checks["all_equal"] = False
                determinism_checks["problems"].append(
                    "{}: replay digest mismatch".format(chain_id))
    validator_checks = run_validator_checks(bundle)
    platform_checks = run_platform_checks(bundle, run_dir / "platform")
    pytrio_checks = run_pytrio_offline_checks(bundle)
    checks = collect_checks(bundle, chain_results, validator_checks,
                            platform_checks, pytrio_checks, determinism_checks)
    result = build_result(run_id, args.mode, bundle, chain_results,
                          validator_checks, platform_checks, pytrio_checks, checks)
    result["determinism"] = determinism_checks
    write_json(run_dir / "config_snapshot.json", {
        key: json.loads(text) if key != "system_prompt" else text
        for key, text in bundle.raw_texts.items()})
    write_json(run_dir / "checks.json", {"run_id": run_id,
                                         "evidence_classes": [EVIDENCE_CLASS_SYNTHETIC,
                                                              EVIDENCE_CLASS_MOCK_PLATFORM],
                                         "checks": checks,
                                         "all_passed": all(item["ok"] for item in checks)})
    result["readme"] = write_readme(run_dir, result)
    result["run_manifest"] = {
        "run_id": run_id,
        "mode": args.mode,
        "files": {
            "result": "result.json",
            "checks": "checks.json",
            "config_snapshot": "config_snapshot.json",
            "audit": "audit/decisions.jsonl",
        },
        "network_used": False,
        "real_llm_calls": 0,
    }
    write_json(run_dir / "result.json", result)
    all_passed = all(item["ok"] for item in checks)
    print(json.dumps({
        "run_id": run_id,
        "mode": args.mode,
        "run_dir": rel_path(run_dir),
        "checks": {"total": len(checks), "passed": sum(1 for item in checks if item["ok"]),
                   "failed": sum(1 for item in checks if not item["ok"])},
        "all_passed": all_passed,
        "evidence_classes": [EVIDENCE_CLASS_SYNTHETIC, EVIDENCE_CLASS_MOCK_PLATFORM],
        "formal_platform_evidence": False,
    }, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
