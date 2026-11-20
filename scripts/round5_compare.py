"""第五轮（r5）统一对照表生成器（只读 run 产物；Lead 阶段四使用）。

读取每个任务 r5 运行与对应 r4 冻结基线运行，输出配对对照表（JSON + Markdown）：
- 主指标均值（逐事件主指标的算术平均，与 r4 报告口径一致）；
- 逐事件 E0/E2 与 delta；
- 候选/晋升/回滚、训练步数、wall/训练/推理秒、峰值 RSS；
- status / checks / evidence_class / semantic_digest（可比对复现一致性）。

用法::

    ./.venv/Scripts/python.exe -X utf8 scripts/round5_compare.py `
      --pair A --r5 outputs/experiments/d5r5-gas/gas-r5-xxx `
               --r4 outputs/experiments/d5-gas/gas-stream-r4-20261112T141426Z `
      --pair B --r5 ... --r4 outputs/experiments/d5-bearing/bearing-stream-r4-... `
      --pair C --r5 ... --r4 outputs/experiments/d5-engine/engine-stream-r4-... `
      --out outputs/experiments/d5r5-lead/compare
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "zxe-round5-compare/1.0"
TASK_NAMES = {"A": "气体 Macro-F1(fixed6)", "B": "轴承 RMSE(min)",
              "C": "发动机 RMSE(cycles)"}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _promotion_brief(promotion: Any) -> Any:
    if not isinstance(promotion, Mapping):
        return promotion
    return {
        "candidate_id": promotion.get("candidate_id"),
        "decided_event_id": promotion.get("decided_event_id"),
        "effective_event_id": promotion.get("effective_event_id"),
    }


def _load_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    result = _read_json(run_dir / "result.json")
    per_event_path = run_dir / "per_event.json"
    per_event = (_read_json(per_event_path).get("per_event")
                 if per_event_path.is_file() else [])
    resources = dict(result.get("resources") or {})
    return {
        "run_id": result.get("run_id"),
        "run_dir": str(run_dir),
        "task_key": result.get("task_key"),
        "evidence_class": result.get("evidence_class"),
        "status": result.get("status"),
        "verdict": result.get("verdict"),
        "checks": result.get("checks"),
        "semantic_digest": result.get("semantic_digest"),
        "config_sha256": result.get("config_sha256"),
        "promotions": list(result.get("promotions") or []),
        "rollbacks": list(result.get("rollbacks") or []),
        "budget": dict(result.get("budget") or {}),
        "resources": resources,
        "per_event": [
            {
                "event_id": item.get("event_id"),
                "unit_id": item.get("unit_id"),
                "n_samples": item.get("n_samples"),
                "judgeable": item.get("judgeable"),
                "E0": item.get("E0_primary"),
                "E2": item.get("E2_primary"),
                "decision": item.get("decision"),
                "decision_source": item.get("decision_source"),
                "reason_code": item.get("reason_code"),
                "model_sha": item.get("E2_model_sha256"),
                "promotion": _promotion_brief(item.get("promotion")),
            }
            for item in per_event
        ],
    }


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def _summary(run: Mapping[str, Any]) -> Dict[str, Any]:
    events = list(run.get("per_event") or [])
    e0 = _mean([item.get("E0") for item in events])
    e2 = _mean([item.get("E2") for item in events])
    delta = (e2 - e0) if (e0 is not None and e2 is not None) else None

    def _pooled(key: str) -> Optional[float]:
        pairs = [(float(item[key]), int(item.get("n_samples") or 0))
                 for item in events if item.get(key) is not None]
        total = sum(n for _, n in pairs)
        if not total:
            return None
        return sum(value * n for value, n in pairs) / total

    resources = dict(run.get("resources") or {})
    checks = run.get("checks")
    if isinstance(checks, list):
        failed = [item.get("id") for item in checks
                  if not item.get("ok", True)]
        checks_summary: Any = {"total": len(checks), "failed": failed}
    else:
        checks_summary = checks
    return {
        "n_events": len(events),
        "E0_mean": e0,
        "E2_mean": e2,
        "E0_pooled": _pooled("E0"),
        "E2_pooled": _pooled("E2"),
        "delta_E2_minus_E0": delta,
        "worst_event_E2": min(
            (item.get("E2") for item in events
             if item.get("E2") is not None), default=None),
        "n_promotions": len(run.get("promotions") or []),
        "n_rollbacks": len(run.get("rollbacks") or []),
        "n_candidates": int(resources.get("n_candidates_used", 0) or 0),
        "n_train_steps": int(resources.get("n_train_steps", 0) or 0),
        "wall_seconds": resources.get("wall_seconds"),
        "training_seconds": resources.get("training_seconds"),
        "inference_seconds": resources.get("inference_seconds"),
        "peak_rss_mib": resources.get("peak_rss_mib"),
        "qwen_calls": resources.get("qwen_calls", 0),
        "cloud_writes": resources.get("cloud_writes", 0),
        "gpu_seconds": resources.get("gpu_seconds", 0),
        "checks": checks_summary,
    }


def _compare_pair(task: str, r5_run: Mapping[str, Any],
                  r4_run: Mapping[str, Any]) -> Dict[str, Any]:
    r5 = _summary(r5_run)
    r4 = _summary(r4_run)
    sign = 1.0 if task.upper() in ("A",) else -1.0
    abs_gain = None
    rel_gain = None
    if r5["E2_mean"] is not None and r4["E2_mean"] is not None:
        abs_gain = r5["E2_mean"] - r4["E2_mean"]
        if task.upper() == "A":
            rel_gain = abs_gain / r4["E2_mean"] if r4["E2_mean"] else None
        else:
            rel_gain = abs_gain / r4["E2_mean"] if r4["E2_mean"] else None
    per_event = []
    r4_events = {item["event_id"]: item
                 for item in (r4_run.get("per_event") or [])}
    for item in r5_run.get("per_event") or []:
        base = r4_events.get(item.get("event_id")) or {}
        per_event.append({
            "event_id": item.get("event_id"),
            "E0": item.get("E0"),
            "E2": item.get("E2"),
            "r4_E2": base.get("E2"),
            "delta_vs_r4": (
                (item.get("E2") - base.get("E2"))
                if base.get("E2") is not None
                and item.get("E2") is not None else None),
            "decision": item.get("decision"),
            "reason_code": item.get("reason_code"),
            "promotion": item.get("promotion"),
        })
    return {
        "task": task.upper(),
        "metric": TASK_NAMES.get(task.upper()),
        "r5": r5,
        "r4": r4,
        "abs_gain_vs_r4": abs_gain,
        "rel_gain_vs_r4": rel_gain,
        "direction": "higher_better" if task.upper() == "A"
                     else "lower_better",
        "per_event": per_event,
        "r5_status": r5_run.get("status"),
        "r5_checks": r5.get("checks"),
        "r5_evidence_class": r5_run.get("evidence_class"),
        "r5_semantic_digest": r5_run.get("semantic_digest"),
        "r4_semantic_digest": r4_run.get("semantic_digest"),
        "r5_config_sha256": r5_run.get("config_sha256"),
        "r5_run_dir": r5_run.get("run_dir"),
        "r4_run_dir": r4_run.get("run_dir"),
    }


def _fmt(value: Any, digits: int = 6) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return ("{:.%df}" % digits).format(value)
    return str(value)


def render_markdown(pairs: Sequence[Mapping[str, Any]]) -> str:
    lines = ["# 第五轮 r5 vs 第四轮 r4 统一对照", "",
             "> 只读 run 产物；配对口径=逐事件主指标算术平均（与 r4 报告一致）。",
             ""]
    lines.append("| 任务 | 指标 | r4 E2 均值 | r5 E2 均值 | Δ | 相对Δ | 判定 |")
    lines.append("|---|---|---:|---:|---:|---:|---|")
    for pair in pairs:
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            pair["task"], pair["metric"],
            _fmt(pair["r4"]["E2_mean"]), _fmt(pair["r5"]["E2_mean"]),
            _fmt(pair["abs_gain_vs_r4"]),
            ("{:+.4%}".format(pair["rel_gain_vs_r4"])
             if pair.get("rel_gain_vs_r4") is not None else "—"),
            "PASS/COMPLETED" if pair.get("r5_status") == "COMPLETED"
            else str(pair.get("r5_status"))))
    lines.append("")
    for pair in pairs:
        lines.append("## {}（{}）".format(pair["task"], pair["metric"]))
        lines.append("")
        lines.append("| 事件 | E0 | E2 | r4 E2 | Δ vs r4 | 决策 | 晋升 |")
        lines.append("|---|---:|---:|---:|---:|---|---|")
        for item in pair["per_event"]:
            lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
                item["event_id"], _fmt(item["E0"]),
                _fmt(item["E2"]), _fmt(item["r4_E2"]),
                _fmt(item["delta_vs_r4"]), item["decision"],
                item["promotion"]))
        lines.append("")
        r5 = pair["r5"]
        lines.append(
            "汇总：晋升 {} / 回滚 {} / 候选 {} / 训练步 {}；"
            "wall {} s、训练 {} s、推理 {} s、峰值 RSS {} MiB；"
            "evidence_class={}；checks={}；semantic_digest={}".format(
                r5["n_promotions"], r5["n_rollbacks"], r5["n_candidates"],
                r5["n_train_steps"], _fmt(r5["wall_seconds"], 2),
                _fmt(r5["training_seconds"], 2),
                _fmt(r5["inference_seconds"], 2),
                _fmt(r5["peak_rss_mib"], 2),
                pair.get("r5_evidence_class"), pair.get("r5_checks"),
                pair.get("r5_semantic_digest")))
        lines.append("")
        lines.append("运行目录：`{}`；r4 基线：`{}`".format(
            pair.get("r5_run_dir"), pair.get("r4_run_dir")))
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", action="append", default=[],
                        help="任务键，可重复：A/B/C（与 --r5/--r4 顺序一一对应）")
    parser.add_argument("--r5", action="append", default=[],
                        help="r5 运行目录，可重复")
    parser.add_argument("--r4", action="append", default=[],
                        help="r4 冻结基线运行目录，可重复")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if not (len(args.task) == len(args.r5) == len(args.r4)):
        raise SystemExit("--task/--r5/--r4 数量必须一致")
    built: List[Dict[str, Any]] = []
    for task, r5_dir, r4_dir in zip(args.task, args.r5, args.r4):
        built.append(_compare_pair(task.upper(),
                                   _load_run(Path(r5_dir)),
                                   _load_run(Path(r4_dir))))
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"schema": SCHEMA, "pairs": built}
    (out_dir / "compare.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "compare.md").write_text(render_markdown(built),
                                        encoding="utf-8")
    print(json.dumps({"out": str(out_dir),
                      "tasks": [item["task"] for item in built],
                      "E2_means": {item["task"]: item["r5"]["E2_mean"]
                                   for item in built}},
                     ensure_ascii=False))
    return 0


def _flatten(groups: Sequence[Sequence[str]]) -> List[str]:
    flat: List[str] = []
    for group in groups:
        flat.extend(list(group))
    return flat


if __name__ == "__main__":
    sys.exit(main())
