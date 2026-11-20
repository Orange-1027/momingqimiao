"""对照旧/新 Qwen 合成决策 run（syn5-qwen-r5 vs syn5-qwen-r5-ev2）。

只读两个 run 目录，输出逐事件决策/提案/usage、证据包 token 与 opportunity_cost、
合成 E2 均值、候选/晋升/预算、checks 全量对照；不发起任何 Qwen 调用。

用法（仓库根目录）：
  ./.venv/Scripts/python.exe -X utf8 scripts/run_qwen_round5_ev2_compare.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "d5r5-qwen"
DEFAULT_OLD = DEFAULT_OUT_ROOT / "syn5-qwen-r5"
DEFAULT_NEW = DEFAULT_OUT_ROOT / "syn5-qwen-r5-ev2"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _decision(run: Path, event_id: str) -> Dict[str, Any]:
    path = run / "decisions" / "{}.json".format(event_id)
    if not path.is_file():
        return {}
    record = _read_json(path)
    return {"decision": record.get("decision"), "source": record.get("source"),
            "reason_code": record.get("reason_code"),
            "reason": record.get("reason"),
            "preset_id": record.get("preset_id")}


def _proposal(run: Path, event_id: str) -> Dict[str, Any]:
    path = run / "decisions" / "{}-qwen-proposal.json".format(event_id)
    if not path.is_file():
        return {}
    doc = _read_json(path)
    call = dict(doc.get("call") or {})
    pack = dict(doc.get("evidence_pack") or {})
    proposal = dict(call.get("proposal") or {})
    return {
        "pack_id": pack.get("pack_id"),
        "pack_token_estimate": call.get("pack_token_estimate"),
        "pack_token_recomputed": pack.get("_token_estimate"),
        "schema": pack.get("schema"),
        "opportunity_cost": pack.get("opportunity_cost"),
        "budget_remaining": pack.get("budget_remaining"),
        "status": call.get("status"), "reason_code": call.get("reason_code"),
        "latency_s": call.get("latency_s"),
        "prompt_tokens": (call.get("usage") or {}).get("prompt_tokens"),
        "output_tokens": (call.get("usage") or {}).get("output_tokens"),
        "total_tokens": (call.get("usage") or {}).get("total_tokens"),
        "model_id": call.get("model_id"),
        "proposal": {"decision": proposal.get("decision"),
                     "preset_id": proposal.get("preset_id"),
                     "risk": proposal.get("risk"),
                     "expected_gain": proposal.get("expected_gain"),
                     "reason": proposal.get("reason"),
                     "evidence_ids": proposal.get("evidence_ids")},
    }


def _guard(run: Path, event_id: str) -> Dict[str, Any]:
    path = run / "decisions" / "{}-qwen-guard.json".format(event_id)
    if not path.is_file():
        return {}
    record = _read_json(path)
    return {"reason_code": record.get("reason_code"),
            "reason": record.get("reason"), "network_used":
                record.get("network_used")}


def _normalized_pack(pack: Mapping[str, Any]) -> Dict[str, Any]:
    """去掉 run 间天然不同、与本实验无关的字段（时间戳 sha/pack_id/预算计数）。"""
    normalized = json.loads(json.dumps(dict(pack)))
    for key in ("schema", "pack_id", "opportunity_cost", "_token_estimate"):
        normalized.pop(key, None)
    diagnosis = dict(normalized.get("diagnosis") or {})
    diagnosis.pop("diagnosis_sha256", None)
    normalized["diagnosis"] = diagnosis
    budget = dict(normalized.get("budget_remaining") or {})
    for key in ("qwen_calls_used", "qwen_tokens_used"):
        budget.pop(key, None)
    normalized["budget_remaining"] = budget
    return normalized


def _pack_comparison(old: Path, new: Path) -> Dict[str, Any]:
    """旧/new 逐事件证据包对照：除 v2 新字段/schema/token 生成器差异外内容是否一致。"""
    rows: Dict[str, Any] = {}
    for event_id in [str(item.get("event_id"))
                     for item in (_read_json(old / "result.json").get(
                         "per_event") or [])]:
        old_path = old / "decisions" / "{}-qwen-proposal.json".format(event_id)
        new_path = new / "decisions" / "{}-qwen-proposal.json".format(event_id)
        if not (old_path.is_file() and new_path.is_file()):
            continue
        old_pack = _read_json(old_path)["evidence_pack"]
        new_pack = _read_json(new_path)["evidence_pack"]
        old_norm = _normalized_pack(old_pack)
        new_norm = _normalized_pack(new_pack)
        differing = sorted(key for key in set(old_norm) | set(new_norm)
                           if old_norm.get(key) != new_norm.get(key))
        rows[event_id] = {
            "old_pack_token_estimate": old_pack.get("_token_estimate"),
            "new_pack_token_estimate": new_pack.get("_token_estimate"),
            "content_identical_except_v2": not differing,
            "differing_sections": differing,
            "old_schema": old_pack.get("schema"),
            "new_schema": new_pack.get("schema"),
            "new_opportunity_cost": new_pack.get("opportunity_cost"),
            "old_event_history_rows": len(old_pack.get("event_history")
                                           or []),
            "new_event_history_rows": len(new_pack.get("event_history")
                                           or []),
            "old_top_confusions": len(((old_pack.get("performance") or {})
                                       .get("misclassification") or {})
                                      .get("top_confusions") or []),
            "new_top_confusions": len(((new_pack.get("performance") or {})
                                       .get("misclassification") or {})
                                      .get("top_confusions") or []),
        }
    return rows


def summarize_run(run: Path) -> Dict[str, Any]:
    result = _read_json(run / "result.json")
    checks = _read_json(run / "checks.json")
    events = [str(item.get("event_id"))
              for item in result.get("per_event") or []]
    llm = dict(result.get("llm") or {})
    usage = dict(llm.get("usage") or {})
    return {
        "run_dir": str(run),
        "run_id": result.get("run_id"),
        "status": result.get("status"),
        "config_sha256": result.get("config_sha256"),
        "evidence_class": result.get("evidence_class"),
        "source": result.get("source"),
        "events": events,
        "decisions": {event_id: _decision(run, event_id)
                      for event_id in events},
        "proposals": {event_id: _proposal(run, event_id)
                      for event_id in events},
        "guards": {event_id: _guard(run, event_id) for event_id in events},
        "qwen_calls": _read_jsonl(run / "decisions" / "qwen_calls.jsonl"),
        "llm": {
            "logical_calls": llm.get("logical_calls"),
            "provider_usage": usage,
            "real_evidence_authorized": llm.get("real_evidence_authorized"),
            "authorization": llm.get("authorization"),
            "guard_reason_codes": sorted({
                str(item.get("reason_code"))
                for item in llm.get("guard_blocks") or []}),
        },
        "aggregation": result.get("aggregation"),
        "verdict": result.get("verdict"),
        "candidates": {
            candidate_id: {"status": value.get("status"),
                           "gate_decision": value.get("gate_decision"),
                           "effective_event_id":
                               value.get("effective_event_id"),
                           "trained_after_event":
                               value.get("trained_after_event")}
            for candidate_id, value in
            (result.get("candidates") or {}).items()},
        "promotions": result.get("promotions"),
        "budget": result.get("budget"),
        "checks": {"status": checks.get("status"),
                   "total": len(checks.get("checks") or []),
                   "passed": sum(1 for item in checks.get("checks") or []
                                 if item.get("ok")),
                   "failed": [item.get("id") for item in
                              checks.get("checks") or []
                              if not item.get("ok")]},
        "resources": result.get("resources"),
        "semantic_digest": result.get("semantic_digest"),
    }


def compare_runs(old: Path, new: Optional[Path]) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "schema": "zxe-qwen-evidence-v2-compare/1.0",
        "old_run": str(old),
        "old": summarize_run(old),
        "new_run": None if new is None else str(new),
        "new": None,
        "delta": None,
    }
    if new is not None and (new / "result.json").is_file():
        payload["new"] = summarize_run(new)
        payload["pack_comparison"] = _pack_comparison(old, new)
        old_events = payload["old"]["events"]
        new_events = payload["new"]["events"]
        payload["delta"] = {
            "event_sets_equal": old_events == new_events,
            "decisions": {
                event_id: {
                    "old": (payload["old"]["decisions"].get(event_id)
                            or {}).get("decision"),
                    "new": (payload["new"]["decisions"].get(event_id)
                            or {}).get("decision"),
                } for event_id in old_events},
            "E2_mean": {
                "old": (payload["old"]["aggregation"] or {}).get("E2_mean"),
                "new": (payload["new"]["aggregation"] or {}).get("E2_mean"),
            },
            "verdict": {
                "old": (payload["old"]["verdict"] or {}).get("status"),
                "new": (payload["new"]["verdict"] or {}).get("status"),
            },
            "qwen_calls": {"old": (payload["old"]["llm"]["provider_usage"]
                                   or {}).get("calls"),
                           "new": (payload["new"]["llm"]["provider_usage"]
                                   or {}).get("calls")},
            "qwen_tokens": {"old": (payload["old"]["llm"]["provider_usage"]
                                    or {}).get("total_tokens"),
                            "new": (payload["new"]["llm"]["provider_usage"]
                                    or {}).get("total_tokens")},
            "checks": {"old": payload["old"]["checks"],
                       "new": payload["new"]["checks"]},
        }
    return payload


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", default=str(DEFAULT_OLD))
    parser.add_argument("--new", default=str(DEFAULT_NEW))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_ROOT
                                                / "ev2-compare"))
    args = parser.parse_args(argv)
    new = Path(args.new) if args.new else None
    payload = compare_runs(Path(args.old), new)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps({
        "old": payload["old"]["run_id"],
        "new": None if payload["new"] is None
        else payload["new"]["run_id"],
        "new_status": None if payload["new"] is None
        else payload["new"]["status"],
        "delta": payload["delta"],
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
