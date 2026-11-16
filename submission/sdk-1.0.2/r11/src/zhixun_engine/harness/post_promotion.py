"""晋升后评分归属：按封存中的模型哈希，把每个事件的实际 E1 评分归到对应晋升。

原则：
- 实际评分只能来自该事件当时封存的现役预测 + 账本 metrics(kind=champion) 记录，
  不能用最终冠军事后重算后冒充；
- 影子评分（决策事件上的候选 vs 现役）与事后反事实（旧现役在后续事件上的重算）
  分别保留字段，不混入 actual；
- 每条 actual 记录引用 seal_id / model_sha256 / 账本 metric_id 便于回归核验。

被运行时（forward_shadow）与更正脚本共用。
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional


def _load_ledger_metrics(exp_dir: Path, arm_id: str, kind: str) -> Dict[str, Dict[str, Any]]:
    db = exp_dir / "ledgers" / "ledger.sqlite"
    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT metric_id,event_id,payload_json FROM metrics "
            "WHERE arm_id=? AND kind=?", (arm_id, kind)).fetchall()
    finally:
        conn.close()
    result: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        payload = json.loads(row["payload_json"])
        result[row["event_id"]] = {"metric_id": row["metric_id"], "payload": payload}
    return result


def _load_arm_seals(exp_dir: Path, arm_id: str) -> List[Dict[str, Any]]:
    directory = exp_dir / "seals" / arm_id
    records: List[Dict[str, Any]] = []
    if not directory.is_dir():
        return records
    for path in sorted(directory.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_path"] = str(path)
        payload["_file_sha256"] = _sha256_file(path)
        records.append(payload)
    return records


def _sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def attribute_post_promotion(exp_dir: Path, result: Optional[Mapping[str, Any]] = None,
                             arm_id: str = "arm-E1") -> Dict[str, Any]:
    """从 result + seals + ledger 生成按模型哈希归属的晋升后评分。"""
    exp_dir = Path(exp_dir)
    if result is None:
        result = json.loads((exp_dir / "result.json").read_text(encoding="utf-8"))
    events = {event["event_id"]: event for event in result["events"]}
    seals = _load_arm_seals(exp_dir, arm_id)
    e1_metrics = _load_ledger_metrics(exp_dir, arm_id, "champion")
    e0_metrics = _load_ledger_metrics(exp_dir, "arm-E0", "champion")
    promoted = [item for item in result.get("promotions", []) if item.get("promoted")]
    corrected: List[Dict[str, Any]] = []
    problems: List[str] = []
    for promotion in promoted:
        candidate_id = promotion["candidate_id"]
        target_event_id = promotion["target_event_id"]
        new_sha = promotion["new_champion_sha256"]
        target_order = int(events[target_event_id]["arrival_order"])
        attributed: List[Dict[str, Any]] = []
        for seal in seals:
            event_id = seal["event_id"]
            if event_id not in events:
                continue
            event = events[event_id]
            if int(event["arrival_order"]) < target_order:
                continue
            if seal.get("model_sha256") != new_sha:
                continue
            metric = e1_metrics.get(event_id)
            if metric is None:
                problems.append("{}: 封存模型={} 但账本缺少 champion 评分".format(
                    event_id, new_sha[:12]))
                continue
            macro = metric["payload"].get("eval/current/macro_f1")
            e0 = e0_metrics.get(event_id, {}).get("payload", {}).get(
                "eval/current/macro_f1")
            attributed.append({
                "event_id": event_id,
                "arrival_order": int(event["arrival_order"]),
                "unit_id": event.get("unit_id"),
                "seal_id": seal.get("seal_id"),
                "seal_path": seal.get("_path"),
                "seal_file_sha256": seal.get("_file_sha256"),
                "sealed_model_sha256": seal.get("model_sha256"),
                "n_samples": int(metric["payload"].get("n_samples", 0)),
                "metric_id": metric["metric_id"],
                "metric_source": "ledger.metrics[arm={},kind=champion]".format(arm_id),
                "e1_actual_macro_f1": macro,
                "e0_frozen_macro_f1": e0,
                "actual_gain_vs_e0": ((macro - e0) if (macro is not None and e0 is not None)
                                      else None),
                "actual_source": "sealed_prediction+ledger_metric",
            })
        if not attributed:
            problems.append("晋升 {} 未归属到任何实际评分事件".format(candidate_id))
        shadow = [item for item in result.get("candidate_shadow_metrics", [])
                  if item.get("candidate_id") == candidate_id
                  and item.get("event_id") == promotion.get("decision_event_id")]
        corrected.append({
            "candidate_id": candidate_id,
            "decision_event_id": promotion.get("decision_event_id"),
            "promotion_target_event": target_event_id,
            "decision_gain_same_batch": promotion.get("decision_gain_same_batch"),
            "new_champion_sha256": new_sha,
            "attribution_rule": "seal.model_sha256 == 晋升后冠军哈希 且 事件order>=目标事件order",
            "actual_scoring": sorted(attributed, key=lambda item: item["arrival_order"]),
            "decision_shadow_scoring": shadow,
            "counterfactual_previous_champion": None,
            "counterfactual_note": ("事后反事实需由调用方用旧现役制品在标签释放后重算；"
                                    "与actual_scoring分开保存，不参与实际评分汇总。"),
        })
    return {
        "schema": "zxe-post-promotion-attribution/1.0",
        "experiment_id": result.get("experiment_id"),
        "source": "seals + ledger.sqlite + result promotions",
        "rule": "按封存模型哈希归属；actual 取当时封存的现役预测与账本 champion 分数",
        "promotions": corrected,
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
    }
