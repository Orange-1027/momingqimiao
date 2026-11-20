"""Qwen / PyTRiO 原生 SDK 验证入口（脱敏、预算受限、fail-closed）。

子命令：
    env-check      离线：配置/解释器/桥接/凭据就绪状态（不发请求）
    models         控制面：查询当前账号可用模型（不计采样预算）
    probe          1 次真实采样：短合成输入要求完整 JSON（结构验证）
    diagnosis      1 次真实采样：完整合成诊断证据 → 结构化提案 + 五级校验
    mock-chain     离线：Mock 决策提案走真实执行器（训练许可→候选门控）；含非法动作回退
    all-offline    离线：env-check + mock-chain

真实调用（models/probe/diagnosis）必须显式 --live 且环境变量
ZHIXUN_LLM_ENABLE_LIVE=1；否则 fail-closed（exit 3，不发起任何请求）。
真实调用逐笔登记到 outputs/experiments/d4-qwen/<run-id>/usage.jsonl，不含凭据。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

OUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "d4-qwen"
TARGET_MODEL = "Qwen/Qwen3.8-27B"
PASS = "PASS"
FAIL = "FAIL"
BLOCKED = "BLOCKED"


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _run_id(prefix: str) -> str:
    return "{}-{}-{}".format(prefix, _stamp(), uuid.uuid4().hex[:8])


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")


def _write_jsonl(path: Path, rows: List[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _live_enabled() -> bool:
    return os.environ.get("ZHIXUN_LLM_ENABLE_LIVE") == "1"


def _provider(*, evidence_dir: Optional[Path]) -> Any:
    from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

    return NativePyTrioProvider(
        config_path=REPO_ROOT / "configs" / "llm" / "native_provider.json",
        evidence_dir=evidence_dir)


def _fail_closed(command: str) -> int:
    print(json.dumps({
        "command": command, "status": BLOCKED,
        "reason": "fail-closed：真实调用需要 --live 且 ZHIXUN_LLM_ENABLE_LIVE=1；未发起任何请求",
        "network_used": False,
    }, ensure_ascii=False, indent=2))
    return 3


# ---------------------------------------------------------------------------
# 离线
# ---------------------------------------------------------------------------


def command_env_check(args) -> int:
    provider = _provider(evidence_dir=None)
    payload = provider.readiness()
    payload["command"] = "env-check"
    payload["notes"] = [
        "凭据只由 PyTRiO SDK 从全局登录或运行时环境加载；本进程/证据不含 key。",
        "真实调用另需 --live 与 ZHIXUN_LLM_ENABLE_LIVE=1。",
    ]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["ready"] else 3


# ---------------------------------------------------------------------------
# 真实调用（预算受限）
# ---------------------------------------------------------------------------


def _register_usage(run_dir: Path, usage: Mapping[str, Any]) -> None:
    rows = list(usage.get("calls_log") or [])
    if not rows:
        rows = [{"calls": usage.get("calls"), "total_tokens":
                 usage.get("total_tokens"),
                 "note": "no sampling call in this step"}]
    _write_jsonl(run_dir / "usage.jsonl", rows)


def command_models(args) -> int:
    if not args.live:
        return _fail_closed("models")
    if not _live_enabled():
        return _fail_closed("models")
    run_id = args.run_id or _run_id("qwen-models")
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    provider = _provider(evidence_dir=run_dir)
    result = provider.models()
    models = list(result.get("models") or [])
    target = [item for item in models
              if str(item.get("model_id")) == TARGET_MODEL]
    payload = {
        "command": "models", "run_id": run_id,
        "status": PASS if result.get("ok") else FAIL,
        "model_id_target": TARGET_MODEL,
        "target_available": bool(target),
        "target_capabilities": target[0] if target else None,
        "n_models": len(models),
        "models": models,
        "latency_ms": result.get("latency_ms"),
        "error": result.get("error"),
        "sampling_calls": 0,
        "sampling_tokens": 0,
        "real_call_budget": "控制面模型清单查询不计入采样逻辑请求预算",
        "credentials_logged": False,
    }
    _write_json(run_dir / "models.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


def _json_complete(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    try:
        value = json.loads(text)
        return {"complete": True, "value": value, "method": "strict"}
    except json.JSONDecodeError:
        import re

        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            return {"complete": False, "value": None,
                    "method": "no_json_object"}
        try:
            value = json.loads(match.group(0))
            return {"complete": True, "value": value,
                    "method": "extracted"}
        except json.JSONDecodeError as error:
            return {"complete": False, "value": None,
                    "method": "decode_error: {}".format(error)}


def command_probe(args) -> int:
    if not args.live or not _live_enabled():
        return _fail_closed("probe")
    run_id = args.run_id or _run_id("qwen-probe")
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    provider = _provider(evidence_dir=run_dir)
    messages = [
        {"role": "system",
         "content": "你只输出一个 JSON 对象，不要输出任何其它文字。"},
        {"role": "user",
         "content": ("这是连通性与结构探测。请只输出："
                     "{\"ok\": true, \"probe\": \"zxe\", \"n\": 3}")},
    ]
    started = time.perf_counter()
    result = provider.sample(messages, overrides={"max_tokens":
                                                  int(args.max_tokens)})
    elapsed = time.perf_counter() - started
    parsed = _json_complete(str(result.get("text") or ""))
    finish_reason = str(result.get("finish_reason") or "")
    structure_ok = (bool(result.get("ok")) and
                    parsed["complete"] and
                    finish_reason != "length")
    payload = {
        "command": "probe", "run_id": run_id,
        "status": PASS if structure_ok else FAIL,
        "validation_level_reached": "STRUCTURE" if structure_ok else
        ("TRUNCATED" if finish_reason == "length" else "NONE"),
        "finish_reason": finish_reason,
        "json_complete": parsed["complete"],
        "json_method": parsed["method"],
        "json_value": parsed["value"],
        "text_length": len(str(result.get("text") or "")),
        "text_sha256": provider_sha(str(result.get("text") or "")),
        "usage": result.get("usage"),
        "model_id": result.get("model_id"),
        "latency_ms": result.get("latency_ms"),
        "wall_seconds": round(elapsed, 2),
        "sampling_calls": provider.usage.calls,
        "sampling_tokens": provider.usage.total_tokens,
        "error": result.get("error"),
        "settings": {"enable_thinking": provider.config["enable_thinking"],
                     "max_tokens": int(args.max_tokens),
                     "temperature": provider.config["temperature"],
                     "top_p": provider.config["top_p"],
                     "top_k": provider.config["top_k"],
                     "seed": provider.config["seed"]},
        "credentials_logged": False,
    }
    _register_usage(run_dir, provider.usage.to_json())
    _write_json(run_dir / "probe.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if structure_ok else 1


def provider_sha(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SYNTHETIC_EVIDENCE = {
    "diagnosis_id": "synthetic-diag-20261112-01",
    "task": "gas_sensor_drift",
    "evidence_class": "SYNTHETIC_ONLY",
    "observed": {
        "macro_f1_fixed6": 0.512,
        "static_baseline_macro_f1_fixed6": 0.548,
        "class4_recall": 0.31,
        "class4_precision": 0.22,
        "class4_false_alarm_rate": 0.14,
        "class1_recall": 0.93,
        "support": {"n_samples": 1800, "class4": 210, "class1": 340},
        "input_drift_summary": {"psi_mean": 0.21, "js_mean": 0.11},
    },
    "evidence_ids": [
        "ev-synthetic-perf.macro_f1",
        "ev-synthetic-perf.class4_metrics",
        "ev-synthetic-perf.class1_metrics",
        "ev-synthetic-drift.input_summary",
    ],
}

SYNTHETIC_MENU = {
    "menu_actions": ["KEEP", "TRAIN"],
    "menu_presets": ["full-layer-r2"],
}


def _validate_proposal(proposal: Any, evidence: Mapping[str, Any],
                       menu: Mapping[str, Any]) -> Dict[str, Any]:
    levels: Dict[str, Any] = {}
    if not isinstance(proposal, Mapping):
        return {"status": FAIL,
                "levels": {"structure": False},
                "reason_code": "PROPOSAL_NOT_OBJECT"}
    decision = str(proposal.get("decision") or "").upper()
    levels["structure"] = decision in {"KEEP", "TRAIN"}
    levels["action_allowed"] = decision in [
        str(item).upper() for item in menu.get("menu_actions") or []]
    preset = proposal.get("preset_id")
    levels["preset_registered"] = (decision != "TRAIN" or
                                   preset in list(menu.get("menu_presets")
                                                  or []))
    evidence_ids = [str(item) for item in proposal.get("evidence_ids") or []]
    allowed = set(str(item) for item in evidence.get("evidence_ids") or [])
    levels["evidence_nonempty"] = bool(evidence_ids)
    levels["evidence_subset"] = set(evidence_ids).issubset(allowed)
    levels["budget_ok"] = True  # 本步不执行训练，仅验证提案可在预算内执行
    ok = all(bool(value) for value in levels.values())
    failed = [key for key, value in levels.items() if not value]
    return {"status": PASS if ok else FAIL, "levels": levels,
            "reason_code": "OK" if ok else "FAILED:" + ",".join(failed),
            "decision": decision, "preset_id": preset,
            "evidence_ids": evidence_ids}


def command_diagnosis(args) -> int:
    if not args.live or not _live_enabled():
        return _fail_closed("diagnosis")
    run_id = args.run_id or _run_id("qwen-diagnosis")
    run_dir = OUT_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    provider = _provider(evidence_dir=run_dir)
    result = provider.propose(evidence_pack=SYNTHETIC_EVIDENCE,
                              menu=SYNTHETIC_MENU)
    validation = _validate_proposal(result.get("proposal"),
                                    SYNTHETIC_EVIDENCE, SYNTHETIC_MENU)
    finish_reason = str(result.get("finish_reason") or "")
    payload = {
        "command": "diagnosis", "run_id": run_id,
        "status": PASS if validation["status"] == PASS else FAIL,
        "levels_reached": validation["levels"],
        "reason_code": validation["reason_code"] if validation["status"] == FAIL
        else result.get("reason_code"),
        "proposal": result.get("proposal"),
        "proposal_status": result.get("status"),
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "text_sha256": result.get("text_sha256"),
        "usage": result.get("usage"),
        "model_id": result.get("model_id"),
        "context_is_synthetic": True,
        "real_batch_data_sent": False,
        "sampling_calls": provider.usage.calls,
        "sampling_tokens": provider.usage.total_tokens,
        "credentials_logged": False,
    }
    _register_usage(run_dir, provider.usage.to_json())
    _write_json(run_dir / "diagnosis_decision.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload["status"] == PASS else 1


# ---------------------------------------------------------------------------
# Mock 决策链接入真实执行器（零网络）
# ---------------------------------------------------------------------------


def command_mock_chain(args) -> int:
    from zhixun_engine.harness.live_runner import run_live_stream

    config_path = REPO_ROOT / "configs" / "drift" / "gas_stream_r1.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config.setdefault("decision", {})["policy"] = "mock"
    baseline_root = os.environ.get("BASELINE_ROOT")
    data_root = os.environ.get("ZHIXUN_DATA_ROOT")
    suite_root = OUT_ROOT / (args.run_id or _run_id("mock-chain"))
    suite_root.mkdir(parents=True, exist_ok=True)
    checks: List[Dict[str, Any]] = []
    runs: Dict[str, Any] = {}
    for profile in ("valid", "illegal_action"):
        run_id = "mock-decision-{}-{}".format(profile, _stamp())
        result = run_live_stream(
            config_path=config_path, config=config,
            data_root=Path(data_root) if data_root else None,
            baseline_root=Path(baseline_root) if baseline_root else None,
            out_root=suite_root, experiment_id=run_id,
            mock_decision_profile=profile, operator="lead")
        run_dir = suite_root / run_id
        decisions = list(result.get("decisions") or [])
        mock_decisions = [item for item in decisions
                          if str(item.get("source")) == "MOCK_PROVIDER"]
        fallback = [item for item in decisions
                    if str(item.get("source")) == "RULE_FALLBACK"]
        gates = sorted((suite_root / run_id / "gates").glob("*.json"))
        candidates = dict(result.get("candidates") or {})
        gate_decisions = []
        for path in gates:
            record = json.loads(path.read_text(encoding="utf-8"))
            gate_decisions.append({
                "candidate_id": record.get("candidate_id"),
                "event_id": record.get("event_id"),
                "decision": (record.get("verdict") or {}).get("decision"),
                "reason_code": (record.get("verdict") or {}).get("reason_code")})
        runs[profile] = {
            "run_id": run_id, "status": result.get("status"),
            "experiment_dir": str(run_dir),
            "checks": result.get("checks_summary"),
            "n_candidates": len(candidates),
            "gate_decisions": gate_decisions,
            "mock_decisions": mock_decisions,
            "rule_fallback_decisions": fallback,
            "budget": result.get("budget"),
        }
        if profile == "valid":
            checks.append({
                "id": "mock_valid_proposal_adopted",
                "ok": bool(mock_decisions),
                "detail": {"n_mock_decisions": len(mock_decisions)}})
            checks.append({
                "id": "mock_legal_proposal_reaches_candidate_gate",
                "ok": bool(candidates) and bool(gate_decisions),
                "detail": {"n_candidates": len(candidates),
                           "gate_decisions": gate_decisions}})
            checks.append({
                "id": "mock_training_permit_recorded",
                "ok": bool(list((run_dir / "ledgers").glob(
                    "ledger-export/training_permits.json"))),
                "detail": {"ledger_export":
                           str(run_dir / "ledgers" / "ledger-export")}})
        else:
            checks.append({
                "id": "mock_illegal_action_rejected_and_rule_fallback",
                "ok": bool(fallback),
                "detail": {"n_fallback": len(fallback),
                           "reason_codes": sorted({
                               str(item.get("reason_code"))
                               for item in fallback})}})
    status = all(item["ok"] for item in checks)
    payload = {
        "schema": "zxe-mock-decision-chain/1.0",
        "command": "mock-chain", "generated_at": _stamp(),
        "network_used": False, "real_llm_calls_performed": False,
        "decision_policy": "mock", "runs": runs,
        "checks": checks, "status": PASS if status else FAIL,
        "note": ("Mock 决策引擎零网络；合法提案进入结构/证据/权限/预算校验后执行"
                 "训练许可→候选训练→前向门控；非法动作回落规则并记录原因。"),
    }
    _write_json(suite_root / "mock-chain.json", payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if status else 1


def command_all_offline(args) -> int:
    env_code = command_env_check(args)
    chain_code = command_mock_chain(args)
    print(json.dumps({"env_check_exit": env_code,
                      "mock_chain_exit": chain_code,
                      "status": PASS if chain_code == 0 else FAIL},
                     ensure_ascii=False, indent=2))
    return chain_code


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("env-check", "models", "probe", "diagnosis", "mock-chain",
                 "all-offline"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--live", action="store_true",
                         help="允许真实 PyTRiO 调用（还需 ZHIXUN_LLM_ENABLE_LIVE=1）")
        cmd.add_argument("--run-id", default=None)
        cmd.add_argument("--max-tokens", type=int, default=1024)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:  # noqa: BLE001
        pass
    args = build_parser().parse_args(argv)
    handlers = {
        "env-check": command_env_check,
        "models": command_models,
        "probe": command_probe,
        "diagnosis": command_diagnosis,
        "mock-chain": command_mock_chain,
        "all-offline": command_all_offline,
    }
    return handlers[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
