"""第四轮集成对照器（只读 run 产物）。

用途：
1. 从统一 ``stream`` 运行目录读取 ``result.json`` / ``per_event.json`` /
   ``checks.json``，统一抽取逐事件指标、决策、候选、晋升、预算、资源与
   锁定数据打开计数；
2. 在同一配置（同一数据流 / 候选菜单 / 预算）下比较两次运行的逐事件决策
   （rule / mock / qwen）差异、生效时点与指标变化；
3. 生成 markdown 对照表与 JSON，供 ``docs/round4-report.md`` 与交付索引引用。

本脚本不训练、不写云端、不修改任何既有运行产物；只读源运行、只写
``--out`` 指定目录。

命令示例（仓库根）::

    ./.venv/Scripts/python.exe -X utf8 scripts/round4_compare.py `
      --task A --run rule=outputs/experiments/d5-final/gas-rule-... `
      --run qwen_synth=outputs/experiments/d5-final/gas-qwen-... `
      --out outputs/experiments/d5-final/compare-gas

"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "zxe-round4-compare/1.0"

PRIMARY_HIGHER_IS_BETTER = {"macro_f1", "accuracy", "f1"}
LOCKED_UNITS = {
    "A": ["gas.batch9", "gas.batch10"],
    "B": ["bearing.40Hz10kN.Bearing3_5", "Bearing3_5"],
    "C": ["test_FD001", "test_FD002", "test_FD003", "test_FD004",
          "RUL_FD001", "RUL_FD002", "RUL_FD003", "RUL_FD004"],
}


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _event_display(row: Mapping[str, Any]) -> Dict[str, Any]:
    display = dict(row.get("E2_display") or {})
    if not display:
        display = dict(row.get("static_display") or {})
    return display


def _status_of_checks(result: Mapping[str, Any]) -> Dict[str, Any]:
    checks = list(result.get("checks") or [])
    failed = [item for item in checks if not item.get("ok")]
    return {
        "total": len(checks),
        "passed": len(checks) - len(failed),
        "failed": [item.get("id") for item in failed],
        "status": "PASS" if not failed else "FAIL",
    }


def _locked_opens(audit: Mapping[str, Any], task_key: str) -> Dict[str, int]:
    """统计锁定数据在文件访问审计中的打开次数（应为 0）。"""

    names = LOCKED_UNITS.get(task_key.upper(), [])
    per_unit = dict(audit.get("per_unit") or {})
    out: Dict[str, int] = {}
    payload = json.dumps(audit, ensure_ascii=False)
    for name in names:
        if name not in payload:
            out[name] = 0
            continue
        opened = 0
        for key, value in per_unit.items():
            if name in str(key):
                opened += int((value or {}).get("opens_total", 0) or 0)
        if name not in per_unit:
            # 兜底：清单出现但无打开记录时也按 0 处理并标记来源
            opened += 0
        out[name] = opened
    return out


def _raw_paths_opened(audit: Mapping[str, Any]) -> List[str]:
    paths: List[str] = []
    per_unit = dict(audit.get("per_unit") or {})
    for value in per_unit.values():
        path = (value or {}).get("path")
        if path:
            paths.append(str(path))
    return paths


def summarize_run(run_dir: Path) -> Dict[str, Any]:
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise SystemExit("运行目录不存在: {}".format(run_dir))
    result = _read_json(run_dir / "result.json")
    per_event_path = run_dir / "per_event.json"
    per_event = (_read_json(per_event_path).get("per_event") if
                 per_event_path.is_file() else result.get("per_event")) or []
    task_key = str(result.get("task_key") or "")
    primary_metric = None
    rows: List[Dict[str, Any]] = []
    for row in per_event:
        display = _event_display(row)
        primary_metric = primary_metric or display.get("metric")
        rows.append({
            "event_id": row.get("event_id"),
            "unit_id": row.get("unit_id"),
            "arrival_order": row.get("arrival_order"),
            "n_samples": row.get("n_samples"),
            "judgeable": row.get("judgeable"),
            "E0": row.get("E0_primary"),
            "E2": row.get("E2_primary"),
            "delta": row.get("delta_primary"),
            "candidate": (row.get("candidate_metrics") or {})
            .get(display.get("metric")) if row.get("candidate_metrics") else None,
            "decision": row.get("decision"),
            "decision_source": row.get("decision_source"),
            "reason_code": row.get("reason_code"),
            "promotion": row.get("promotion"),
            "monitor_verdict": row.get("monitor_verdict"),
            "metric": display.get("metric"),
            "display": display,
        })
    metric = str(primary_metric or ("rmse" if task_key in ("B", "C") else
                                    "macro_f1_fixed6"))
    higher_better = metric in PRIMARY_HIGHER_IS_BETTER
    scored = [row for row in rows
              if row.get("E2") is not None and row.get("E0") is not None]
    mean_e0 = (sum(float(row["E0"]) for row in scored) / len(scored)
               if scored else None)
    mean_e2 = (sum(float(row["E2"]) for row in scored) / len(scored)
               if scored else None)
    best = max(scored, key=lambda row: float(row["E2"])) if scored and \
        higher_better else (min(scored, key=lambda row: float(row["E2"]))
                            if scored else None)
    worst = (min(scored, key=lambda row: float(row["E2"])) if scored and
             higher_better else (max(scored, key=lambda row: float(row["E2"]))
                                 if scored else None))
    audit = dict(result.get("audit") or {})
    return {
        "run_id": result.get("run_id"),
        "run_dir": str(run_dir),
        "task_key": task_key,
        "config_id": result.get("config_id"),
        "config_path": result.get("config_path"),
        "config_sha256": result.get("config_sha256"),
        "status": result.get("status"),
        "evidence_class": result.get("evidence_class"),
        "evidence_scope": result.get("evidence_scope"),
        "decision_policy": ((result.get("runtime_notes") or {})
                            .get("decision_policy")),
        "metric": metric,
        "higher_is_better": higher_better,
        "mean_E0": mean_e0,
        "mean_E2": mean_e2,
        "mean_delta": (None if mean_e0 is None or mean_e2 is None
                       else mean_e2 - mean_e0),
        "best_event": best.get("event_id") if best else None,
        "worst_event": worst.get("event_id") if worst else None,
        "per_event": rows,
        "promotions": result.get("promotions") or [],
        "rollbacks": result.get("rollbacks") or [],
        "candidates": result.get("candidates") or {},
        "budget": result.get("budget") or {},
        "decisions": result.get("decisions") or [],
        "checks": _status_of_checks(result),
        "locked_opens": _locked_opens(audit, task_key),
        "audit_paths": _raw_paths_opened(audit),
        "resources": result.get("resources") or {},
        "verdict": result.get("verdict") or {},
    }


def _decision_key(row: Mapping[str, Any]) -> Tuple[Any, Any, Any]:
    return (row.get("decision"), row.get("decision_source"),
            (row.get("promotion") or {}).get("candidate_id")
            if row.get("promotion") else None)


def compare_runs(base: Mapping[str, Any],
                 other: Mapping[str, Any]) -> Dict[str, Any]:
    base_rows = {row["event_id"]: row for row in base["per_event"]}
    other_rows = {row["event_id"]: row for row in other["per_event"]}
    event_ids = [row["event_id"] for row in base["per_event"]]
    diffs: List[Dict[str, Any]] = []
    for event_id in event_ids:
        left = base_rows.get(event_id)
        right = other_rows.get(event_id)
        if left is None or right is None:
            continue
        changed = _decision_key(left) != _decision_key(right)
        effective = None
        if changed:
            effective = {
                "base": {
                    "decision": left.get("decision"),
                    "source": left.get("decision_source"),
                    "promotion": left.get("promotion"),
                },
                "other": {
                    "decision": right.get("decision"),
                    "source": right.get("decision_source"),
                    "promotion": right.get("promotion"),
                },
            }
        diffs.append({
            "event_id": event_id,
            "n_samples": left.get("n_samples"),
            "changed": changed,
            "policy": effective,
            "base_E2": left.get("E2"),
            "other_E2": right.get("E2"),
            "delta_E2": (None if left.get("E2") is None or
                         right.get("E2") is None else
                         right["E2"] - left["E2"]),
        })
    changed_events = [item for item in diffs if item["changed"]]
    return {
        "base_run_id": base.get("run_id"),
        "other_run_id": other.get("run_id"),
        "n_events": len(diffs),
        "n_decision_changes": len(changed_events),
        "decision_changes": changed_events,
        "metric": base.get("metric"),
        "base_mean_E2": base.get("mean_E2"),
        "other_mean_E2": other.get("mean_E2"),
        "mean_delta_E2": (None if base.get("mean_E2") is None or
                          other.get("mean_E2") is None else
                          other["mean_E2"] - base["mean_E2"]),
    }


def _fmt(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "-"
    return ("{:.%df}" % digits).format(float(value))


def render_markdown(summaries: Sequence[Mapping[str, Any]],
                    comparisons: Sequence[Mapping[str, Any]],
                    task_key: str) -> str:
    lines = ["# 第四轮对照（{}）".format(task_key), "",
             "> 只读 run 产物生成；指标口径以各 run 的 result.json 为准。", ""]
    lines.append("## 1. 运行汇总")
    lines.append("")
    lines.append("| 运行 | 决策策略 | 状态 | 指标 | E0 均值 | E2 均值 | 均值变化 | "
                 "checks | 锁定打开 |")
    lines.append("|---|---|---|---|---:|---:|---:|---|---|")
    for summary in summaries:
        locked = sum(int(v) for v in (summary.get("locked_opens") or {}).values())
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {}/{} | {} |".format(
            summary.get("run_id"), summary.get("decision_policy"),
            summary.get("status"), summary.get("metric"),
            _fmt(summary.get("mean_E0")), _fmt(summary.get("mean_E2")),
            _fmt(summary.get("mean_delta")),
            (summary.get("checks") or {}).get("passed"),
            (summary.get("checks") or {}).get("total"), locked))
    for summary in summaries:
        lines.append("")
        lines.append("### {} 逐事件".format(summary.get("run_id")))
        lines.append("")
        lines.append("| 事件 | 样本 | E0 | E2 | Δ | 决策 | 来源 | 原因码 | 生效候选 |")
        lines.append("|---|---:|---:|---:|---:|---|---|---|---|")
        for row in summary.get("per_event") or []:
            promo = row.get("promotion") or {}
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                row.get("event_id"), row.get("n_samples"), _fmt(row.get("E0")),
                _fmt(row.get("E2")), _fmt(row.get("delta")), row.get("decision"),
                row.get("decision_source"), row.get("reason_code"),
                promo.get("candidate_id") if promo else "-"))
        resources = summary.get("resources") or {}
        lines.append("")
        lines.append("成本：墙钟 {} s、训练 {} s、推理 {} s、候选 {}、步数 {}、"
                     "Qwen calls {} / tokens {}。".format(
                         resources.get("wall_seconds"),
                         resources.get("training_seconds"),
                         resources.get("inference_seconds"),
                         resources.get("n_candidates_used"),
                         resources.get("n_train_steps"),
                         resources.get("qwen_calls"),
                         resources.get("qwen_tokens")))
    if comparisons:
        lines.append("")
        lines.append("## 2. 决策差异（base → other）")
        lines.append("")
        for comparison in comparisons:
            lines.append("- {} → {}：{} 个事件中 {} 个决策变化，均值变化 {}".format(
                comparison.get("base_run_id"), comparison.get("other_run_id"),
                comparison.get("n_events"), comparison.get("n_decision_changes"),
                _fmt(comparison.get("mean_delta_E2"))))
            for item in comparison.get("decision_changes") or []:
                policy = item.get("policy") or {}
                lines.append("  - {}: {} → {}（ΔE2 {}）".format(
                    item.get("event_id"),
                    policy.get("base", {}).get("decision"),
                    policy.get("other", {}).get("decision"),
                    _fmt(item.get("delta_E2"))))
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True, choices=["A", "B", "C"])
    parser.add_argument("--run", action="append", default=[],
                        help="label=run_dir（第一个作为 base）")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--compare-all", action="store_true",
                        help="base 与其余每个运行分别比较（默认只比第一对）")
    args = parser.parse_args(argv)

    labelled: List[Tuple[str, Path]] = []
    for item in args.run:
        label, sep, path = item.partition("=")
        if not sep:
            raise SystemExit("--run 需要 label=path: {}".format(item))
        labelled.append((label, Path(path)))
    if not labelled:
        raise SystemExit("至少一个 --run")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for label, path in labelled:
        summary = summarize_run(path)
        summary["label"] = label
        summaries.append(summary)
    comparisons = []
    if len(summaries) >= 2:
        if args.compare_all:
            for other in summaries[1:]:
                comparisons.append(compare_runs(summaries[0], other))
        else:
            comparisons.append(compare_runs(summaries[0], summaries[1]))

    payload = {"schema": SCHEMA, "task_key": args.task,
               "runs": summaries, "comparisons": comparisons}
    (out_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown = render_markdown(summaries, comparisons, args.task)
    (out_dir / "comparison.md").write_text(markdown, encoding="utf-8")
    print(json.dumps({
        "out": str(out_dir),
        "runs": [summary.get("run_id") for summary in summaries],
        "comparisons": len(comparisons),
        "status": "OK",
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
