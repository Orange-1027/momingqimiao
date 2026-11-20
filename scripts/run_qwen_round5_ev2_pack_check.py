"""Qwen 证据包 v2 离线 token/字段核验（零网络、零真实调用）。

目的（task-5 前置要求）：在**不发起任何真实 Qwen 调用**的前提下，用旧 run
``outputs/experiments/d5r5-qwen/syn5-qwen-r5`` 逐事件已落盘的 evidence_pack 精确复现
「v2 = 旧证据包（字段不变）+ ``opportunity_cost`` + schema 2.0」，并调用生产代码
``LiveQwenDecisionEngine._fit_pack`` 量出实际 ``pack_token_estimate``，确认 ≤900。

做法：
1. 读旧 run 的 ``decisions/<event>-qwen-proposal.json``（内含旧证据包原文）与
   ``state/state.json``（事件清单/评分行数/预算计数）；
2. 用生产代码 ``_opportunity_cost`` 按决策时点已知信息重建新字段（事件 k 决策时
   history 行数=k、预算用旧包自身 ``budget_remaining`` 回填）；
3. 旧包去掉 ``_token_estimate`` → 加 ``opportunity_cost`` → schema 改 2.0 → ``_fit_pack``；
4. 打印每事件：旧/新 pack_token_estimate、是否触发压缩、压缩后保留的事件历史行数、
   门控/生效/future/cand_left 数值；结果写 JSON。

用法（仓库根目录）：
  ./.venv/Scripts/python.exe -X utf8 scripts/run_qwen_round5_ev2_pack_check.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from zhixun_engine.adapters.llm.live_decision import (  # noqa: E402
    EVIDENCE_SCHEMA,
    LiveQwenDecisionEngine,
    estimate_tokens,
)
from zhixun_engine.harness.live_stream import StreamEvent  # noqa: E402

DEFAULT_CONFIG = (REPO_ROOT / "configs" / "drift"
                  / "synthetic_qwen_r5_budget.json")
DEFAULT_OLD_RUN = (REPO_ROOT / "outputs" / "experiments" / "d5r5-qwen"
                   / "syn5-qwen-r5")
DEFAULT_OUT = (REPO_ROOT / "outputs" / "experiments" / "d5r5-qwen"
               / "evidence-v2-pack-check")


class _NoProvider:
    """_fit_pack / build_evidence_pack 不需要 provider。"""


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _event_from_state(item: Mapping[str, Any]) -> StreamEvent:
    return StreamEvent(
        event_id=str(item["event_id"]), unit_id=str(item.get("unit_id") or ""),
        arrival_order=int(item.get("arrival_order") or item.get("order") or 0),
        role=str(item.get("role") or "dev_stream"), meta={})


def _history_rows(state: Mapping[str, Any], order: int) -> List[Dict[str, Any]]:
    rows = [item for item in state.get("score_rows") or []
            if int(item.get("arrival_order") or 0) <= order]
    rows.sort(key=lambda item: int(item.get("arrival_order") or 0))
    return rows


def _budget_from_old_pack(pack: Mapping[str, Any]) -> Dict[str, Any]:
    """按旧证据包 budget_remaining 反推 _opportunity_cost 需要的 live_budget 计数。"""
    budget = dict(pack.get("budget_remaining") or {})
    return {
        "limits": {"max_total_candidates": budget.get("candidates_limit"),
                   "max_promotions": budget.get("promotions_limit"),
                   "max_rollbacks": budget.get("rollbacks_limit")},
        "used": {"candidates": int(budget.get("candidates_used") or 0),
                 "promotions": int(budget.get("promotions_used") or 0),
                 "rollbacks": int(budget.get("rollbacks_used") or 0)},
    }


def check_event(engine: LiveQwenDecisionEngine, *, old_pack: Mapping[str, Any],
                state: Mapping[str, Any], config: Mapping[str, Any],
                order: int) -> Dict[str, Any]:
    events = list(config.get("events") or [])
    event = _event_from_state(next(
        item for item in events
        if int(item.get("order") or 0) == order))
    history = _history_rows(state, order)
    live_budget = _budget_from_old_pack(old_pack)
    cost = engine._opportunity_cost(event=event, history=history,
                                    live_budget=live_budget)
    pack = json.loads(json.dumps(old_pack))
    old_estimate = pack.pop("_token_estimate")
    pack["schema"] = EVIDENCE_SCHEMA
    pack["opportunity_cost"] = cost
    pre_fit = estimate_tokens(pack)
    fitted = engine._fit_pack(pack)
    performance = dict(fitted.get("performance") or {})
    misclassification = dict(performance.get("misclassification") or {})
    return {
        "event_id": str(event.event_id),
        "event_index": int(event.arrival_order),
        "old_pack_token_estimate": old_estimate,
        "new_pack_token_estimate": fitted.get("_token_estimate"),
        "new_pack_tokens_with_marker": estimate_tokens(fitted),
        "pre_fit_token_estimate": pre_fit,
        "compressed": fitted.get("_token_estimate") != pre_fit,
        "event_history_rows_after_fit": len(fitted.get("event_history") or []),
        "top_confusions_after_fit": len(misclassification.get("top_confusions")
                                        or []),
        "schema": fitted.get("schema"),
        "opportunity_cost": cost,
        "legacy_fields_kept": sorted(
            key for key in ("performance", "input_drift", "trigger_hint",
                            "diagnosis", "event_history", "candidate_history",
                            "budget_remaining", "menu", "evidence_ids")
            if key in fitted),
    }


def main(argv: Any = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--old-run", default=str(DEFAULT_OLD_RUN))
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT))
    parser.add_argument("--max-evidence-tokens", type=int, default=900)
    args = parser.parse_args(argv)

    config = _read_json(Path(args.config))
    old_run = Path(args.old_run)
    state = _read_json(old_run / "state" / "state.json")
    engine = LiveQwenDecisionEngine(
        config=config, provider=_NoProvider(),
        max_evidence_tokens=args.max_evidence_tokens,
        live_enabled=False, real_evidence_authorized=False)
    records: List[Dict[str, Any]] = []
    for event in sorted(config.get("events") or [],
                        key=lambda item: int(item.get("order") or 0)):
        order = int(event.get("order") or 0)
        proposal_path = (old_run / "decisions"
                         / "{}-qwen-proposal.json".format(event["event_id"]))
        if not proposal_path.is_file():
            continue
        old_pack = _read_json(proposal_path)["evidence_pack"]
        records.append(check_event(engine, old_pack=old_pack, state=state,
                                   config=config, order=order))
    ok = bool(records) and all(
        int(record["new_pack_token_estimate"] or 0) <= args.max_evidence_tokens
        for record in records)
    payload = {
        "schema": "zxe-qwen-evidence-v2-pack-check/1.0",
        "config_path": str(Path(args.config)),
        "old_run": str(old_run),
        "evidence_schema": EVIDENCE_SCHEMA,
        "max_evidence_tokens": args.max_evidence_tokens,
        "status": "PASS" if ok else "FAIL",
        "events": records,
        "note": ("离线核验：旧证据包字段不变 + opportunity_cost + schema 2.0，"
                 "经生产 _fit_pack 后的 pack_token_estimate 均 ≤900；"
                 "未发起任何真实 Qwen 调用。"),
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pack_check.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
