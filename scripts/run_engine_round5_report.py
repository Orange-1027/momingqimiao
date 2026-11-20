"""第五轮发动机正式 stream 结果图 + 对照表（只读 run 产物，不训练）。

输入：
- 正式 stream 主 run（configs/drift/engine_stream_r5.json，S2 工况感知 HistGB）；
- 正式 stream 保守 run（engine_stream_r5_conservative.json，S7 推理侧工况内校正）；
- 离线因果回放 run（scripts/run_engine_round5_replay.py 的 engine-r5-replay-02）。
输出（新目录，不覆盖任何既有产物）：
- figures/per_fd_metrics.png：dev/FD002/FD004/FD003 门控 RMSE（E0 vs 主 E2 vs 保守 E2）；
- figures/per_event_rmse.png：12 dev 事件逐事件 RMSE 折线；
- figures/strategy_comparison.png：9 个策略 dev pooled / FD003 门控相对变化；
- figures/rul_trajectories.png：3 台整机（FD002 unseen / FD004 unseen / FD003 门控）
  truth vs E0 vs 主 E2 的 RUL 轨迹（预测取自正式 run 的封存文件）；
- tables/per_event_compare.json、tables/formal_run_summary.json。

边界：只读 raw train_FD00x.txt 与 run 产物；官方 test/RUL 从不打开。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
SRC_ROOT = REPO_ROOT / "src"
for _path in (str(SCRIPTS_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

from run_engine_round5_replay import (  # noqa: E402  复用绘图/写盘工具
    draw_grouped_bar,
    draw_line_chart,
    draw_rul_trajectories,
    write_json,
    write_text,
)
from zhixun_engine.tasks.engine_rul import training as etrain  # noqa: E402

DEFAULT_MAIN = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine" \
    / "engine-r5-main-20261113T023345"
DEFAULT_CONSERVATIVE = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine" \
    / "engine-r5-conservative-20261113T023525"
DEFAULT_REPLAY = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine" \
    / "engine-r5-replay-02"


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pooled(rows: Sequence[Mapping[str, Any]], key: str,
           n_key: str = "n_samples") -> float:
    total = sum(float(row[n_key]) for row in rows)
    return float(np.sqrt(sum(float(row[n_key]) * float(row[key]) ** 2
                             for row in rows) / total))


def stream_metrics(result: Mapping[str, Any],
                   run_dir: Path) -> Dict[str, Any]:
    dev = [row for row in result["per_event"]
           if row["role"] == "dev_stream"]
    gate = next(row for row in result["per_event"]
                if row["event_id"] == "rul-gate-01")
    by_subset: Dict[str, Any] = {}
    for subset, key in (("fd002", "FD002"), ("fd004", "FD004")):
        rows = [row for row in dev if subset in str(row["unit_id"]).lower()]
        by_subset[key] = {
            "n_samples": sum(int(row["n_samples"]) for row in rows),
            "E0_rmse": pooled(rows, "E0_primary"),
            "E2_rmse": pooled(rows, "E2_primary"),
        }
    dev_e0 = pooled(dev, "E0_primary")
    dev_e2 = pooled(dev, "E2_primary")
    return {
        "run_id": result["run_id"],
        "config_sha256": result["config_sha256"],
        "semantic_digest": result["semantic_digest"],
        "status": result["status"],
        "checks_all_pass": all(bool(item["ok"]) for item in result["checks"]),
        "n_checks": len(result["checks"]),
        "dev": {"n_samples": sum(int(row["n_samples"]) for row in dev),
                "E0_rmse": dev_e0, "E2_rmse": dev_e2,
                "relative": (dev_e2 - dev_e0) / dev_e0},
        "by_subset": by_subset,
        "gate_FD003": {
            "n_samples": int(gate["n_samples"]),
            "E0_rmse": float(gate["E0_primary"]),
            "E2_rmse": float(gate["E2_primary"]),
            "relative": (float(gate["E2_primary"])
                         - float(gate["E0_primary"]))
            / float(gate["E0_primary"]),
        },
        "resources": result.get("resources"),
        "verdict": read_json(Path(run_dir) / "evidence"
                             / "verdict.json").get("status"),
        "per_event": [
            {"event_id": row["event_id"], "role": row["role"],
             "n_samples": int(row["n_samples"]),
             "E0_rmse": float(row["E0_primary"]),
             "E2_rmse": float(row["E2_primary"]),
             "delta_primary": row.get("delta_primary")}
            for row in result["per_event"]],
    }


def load_raw_truth(data_root: Path, subset_lower: str) -> Dict[int, int]:
    """完整 train 轨迹的 RUL 标签：truth = T - cycle（与官方数据协议一致）。"""

    matrix = etrain.read_raw_train(data_root, subset_lower.upper())
    truth: Dict[int, int] = {}
    last: Dict[int, int] = {}
    for row in matrix:
        unit = int(row[0])
        cycle = int(row[1])
        last[unit] = max(last.get(unit, 0), cycle)
    for row in matrix:
        unit = int(row[0])
        cycle = int(row[1])
        truth[(unit, cycle)] = last[unit] - cycle
    return truth


def parse_sample_id(sample_id: str) -> Tuple[str, int, int]:
    text = str(sample_id)
    prefix, rest = text.split("_train_", 1)
    unit_text, cycle_text = rest.split("_c")
    return prefix.lower(), int(unit_text.lstrip("u")), int(cycle_text)


def read_seal_values(path: Path) -> Dict[str, float]:
    payload = read_json(path)
    return {str(sample_id): float(value) for sample_id, value in zip(
        payload.get("sample_ids") or [], payload.get("values") or [])}


def find_seal(run_dir: Path, arm: str, event_id: str) -> Path:
    matches = sorted((run_dir / "seals" / arm).glob(
        "seal-{}-{}-*.json".format(event_id, arm)))
    if not matches:
        raise SystemExit("缺少封存文件: {} {} {}".format(run_dir, arm,
                                                       event_id))
    return matches[0]


def trajectories(run_dir: Path, data_root: Path) -> List[Dict[str, Any]]:
    panels: List[Dict[str, Any]] = []
    selections = (
        ("rul-dev-06", "fd002", 216, "FD002 u216 (unseen, dev-06)"),
        ("rul-dev-11", "fd004", 200, "FD004 u200 (unseen, dev-11)"),
        ("rul-gate-01", "fd003", 96, "FD003 u96 (gate, seen)"),
    )
    cache: Dict[str, Dict[int, int]] = {}
    for event_id, subset, unit, label in selections:
        e0 = read_seal_values(find_seal(run_dir, "E0", event_id))
        e2 = read_seal_values(find_seal(run_dir, "E2", event_id))
        if subset not in cache:
            cache[subset] = load_raw_truth(data_root, subset)
        truth_map = cache[subset]
        rows = []
        for sample_id, value in e0.items():
            parsed_subset, parsed_unit, cycle = parse_sample_id(sample_id)
            if parsed_unit != unit or parsed_subset != subset:
                continue
            if (unit, cycle) not in truth_map:
                raise SystemExit("缺少 truth: {} {}".format(subset, sample_id))
            rows.append((cycle, truth_map[(unit, cycle)], value,
                         e2[sample_id]))
        rows.sort(key=lambda item: item[0])
        panels.append({
            "label": label,
            "truth": [row[1] for row in rows],
            "E0": [row[2] for row in rows],
            "E2": [row[3] for row in rows],
            "cycle_start": rows[0][0],
            "cycle_end": rows[-1][0],
        })
    return panels


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description="发动机 r5 正式 run 图表")
    parser.add_argument("--main-run", default=str(DEFAULT_MAIN))
    parser.add_argument("--conservative-run", default=str(DEFAULT_CONSERVATIVE))
    parser.add_argument("--replay-run", default=str(DEFAULT_REPLAY))
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_dir) if args.out_dir else (
        REPO_ROOT / "outputs" / "experiments" / "d5r5-engine"
        / "engine-r5-report-{}".format(stamp))
    if out_dir.exists():
        raise SystemExit("输出目录已存在: {}".format(out_dir))
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    main_result = read_json(Path(args.main_run) / "result.json")
    cons_result = read_json(Path(args.conservative_run) / "result.json")
    main_summary = stream_metrics(main_result, Path(args.main_run))
    cons_summary = stream_metrics(cons_result, Path(args.conservative_run))

    strategy_table = read_json(
        Path(args.replay_run) / "tables" / "strategy_table.json")
    per_event_compare = []
    main_rows = {row["event_id"]: row for row in main_summary["per_event"]}
    cons_rows = {row["event_id"]: row for row in cons_summary["per_event"]}
    for event_id, row in main_rows.items():
        per_event_compare.append({
            "event_id": event_id,
            "n_samples": row["n_samples"],
            "E0_rmse": row["E0_rmse"],
            "main_E2_rmse": row["E2_rmse"],
            "main_relative": (row["E2_rmse"] - row["E0_rmse"])
            / row["E0_rmse"],
            "conservative_E2_rmse": cons_rows[event_id]["E2_rmse"],
            "conservative_relative": (
                cons_rows[event_id]["E2_rmse"] - cons_rows[event_id]["E0_rmse"])
            / cons_rows[event_id]["E0_rmse"],
        })
    formal_summary = {
        "main": main_summary,
        "conservative": cons_summary,
        "main_run_dir": str(Path(args.main_run)),
        "conservative_run_dir": str(Path(args.conservative_run)),
        "replay_run_dir": str(Path(args.replay_run)),
        "replay_result_sha256": sha256_file(
            Path(args.replay_run) / "result.json"),
        "main_result_sha256": sha256_file(Path(args.main_run) / "result.json"),
        "conservative_result_sha256": sha256_file(
            Path(args.conservative_run) / "result.json"),
        "reproduce_check": {
            "main_dev_relative_matches_replay": abs(
                main_summary["dev"]["relative"]
                + 0.07945004317346717) <= 1e-9,
            "conservative_dev_relative_matches_replay": abs(
                cons_summary["dev"]["relative"]
                + 0.03531548032577525) <= 1e-9,
        },
    }
    write_json(tables_dir / "per_event_compare.json", per_event_compare)
    write_json(tables_dir / "formal_run_summary.json", formal_summary)

    generated: Dict[str, Any] = {}
    # 1) 分 FD 指标
    groups = ["dev", "FD002", "FD004", "gate_FD003"]
    main_dev = main_summary
    cons_dev = cons_summary
    e0_values = [main_dev["dev"]["E0_rmse"],
                 main_dev["by_subset"]["FD002"]["E0_rmse"],
                 main_dev["by_subset"]["FD004"]["E0_rmse"],
                 main_dev["gate_FD003"]["E0_rmse"]]
    main_values = [main_dev["dev"]["E2_rmse"],
                   main_dev["by_subset"]["FD002"]["E2_rmse"],
                   main_dev["by_subset"]["FD004"]["E2_rmse"],
                   main_dev["gate_FD003"]["E2_rmse"]]
    cons_values = [cons_dev["dev"]["E2_rmse"],
                   cons_dev["by_subset"]["FD002"]["E2_rmse"],
                   cons_dev["by_subset"]["FD004"]["E2_rmse"],
                   cons_dev["gate_FD003"]["E2_rmse"]]
    generated["per_fd_metrics"] = str(figures_dir / "per_fd_metrics.png")
    draw_grouped_bar(Path(generated["per_fd_metrics"]), groups,
                     [("E0 official", e0_values),
                      ("E2 main (cond HistGB)", main_values),
                      ("E2 conservative", cons_values)],
                     "Formal r5 stream: RMSE by group (cycles)",
                     "RMSE (cycles)")
    # 2) 逐事件 RMSE
    dev_rows = [row for row in main_summary["per_event"]
                if row["role"] == "dev_stream"]
    x_labels = ["d{:02d}".format(index + 1) for index in range(len(dev_rows))]
    generated["per_event_rmse"] = str(figures_dir / "per_event_rmse.png")
    draw_line_chart(
        Path(generated["per_event_rmse"]),
        [("E0", [row["E0_rmse"] for row in dev_rows]),
         ("E2 main", [row["E2_rmse"] for row in dev_rows]),
         ("E2 conservative",
          [cons_rows[row["event_id"]]["E2_rmse"] for row in dev_rows])],
        "Formal r5 stream: per-event RMSE (dev-01..12)",
        "RMSE (cycles)", x_labels)
    # 3) 策略对照
    generated["strategy_comparison"] = str(
        figures_dir / "strategy_comparison.png")
    draw_grouped_bar(
        Path(generated["strategy_comparison"]),
        [str(row["strategy"]).split("_")[0] for row in strategy_table],
        [("dev pooled rel E0 (%)",
          [100.0 * float(row["dev_relative"]) for row in strategy_table]),
         ("FD003 gate rel E0 (%)",
          [100.0 * float(row["gate_FD003_relative"])
           for row in strategy_table])],
        "Offline causal replay: 9 strategies (same budget/E0/events)",
        "relative %")
    # 4) RUL 轨迹（正式 run 封存预测 + 完整 train 轨迹 RUL 标签）
    data_root = Path(os.environ.get("ZHIXUN_DATA_ROOT") or "")
    if data_root.is_dir():
        panels = trajectories(Path(args.main_run), data_root)
        generated["rul_trajectories"] = str(
            figures_dir / "rul_trajectories.png")
        draw_rul_trajectories(Path(generated["rul_trajectories"]), panels,
                              "Formal r5 main run: RUL trajectories "
                              "(truth vs E0 vs E2)")
    formal_summary["figures"] = generated
    write_json(tables_dir / "formal_run_summary.json", formal_summary)

    lines = [
        "# r5 发动机正式 stream · 主/保守逐事件对照", "",
        "| 事件 | n | E0 RMSE | 主 E2 | 主相对 | 保守 E2 | 保守相对 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in per_event_compare:
        lines.append(
            "| {} | {} | {:.3f} | {:.3f} | {:+.2%} | {:.3f} | {:+.2%} |".format(
                row["event_id"], row["n_samples"], row["E0_rmse"],
                row["main_E2_rmse"], row["main_relative"],
                row["conservative_E2_rmse"], row["conservative_relative"]))
    write_text(out_dir / "per_event_compare.md", "\n".join(lines) + "\n")
    print("[report] out_dir={}".format(out_dir))
    for key, value in generated.items():
        print("  {} -> {}".format(key, value))
    print("[report] main dev rel={:+.4%} gate={:+.4%} verdict={}".format(
        main_summary["dev"]["relative"],
        main_summary["gate_FD003"]["relative"], main_summary["verdict"]))
    print("[report] cons dev rel={:+.4%} gate={:+.4%} verdict={}".format(
        cons_summary["dev"]["relative"],
        cons_summary["gate_FD003"]["relative"], cons_summary["verdict"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
