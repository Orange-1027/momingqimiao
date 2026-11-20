#!/usr/bin/env python
"""r5 主结果图：正式 stream（r5）vs r4 对照臂的逐批 E0/E2、逐批 Δ、乙醛指标。

只读 ``result.json`` / ``per_event.json``（两个正式 run），输出 PNG 到
``outputs/experiments/d5r5-gas/figures/``。图中文字用英文（DejaVu Sans），避免中文字体缺失。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "outputs" / "experiments" / "d5r5-gas"
FIG_DIR = OUT_ROOT / "figures"
RUN_R5 = OUT_ROOT / "gas-r5-20261112T181651Z"
RUN_R4 = OUT_ROOT / "gas-r4-control-20261112T181742Z"


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return matplotlib, plt


def load_run(run_dir: Path) -> Dict[str, Any]:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    per_event = json.loads((run_dir / "per_event.json").read_text(
        encoding="utf-8"))
    rows = per_event["per_event"]
    return {
        "run_id": run_dir.name,
        "result": result,
        "events": [row["event_id"] for row in rows],
        "labels": ["b{}".format(index + 3) for index in range(len(rows))],
        "E0": [row["E0_primary"] for row in rows],
        "E2": [row["E2_primary"] for row in rows],
        "E2_display": [row.get("E2_display") or {} for row in rows],
        "decisions": [(row.get("decision"), row.get("reason_code"))
                      for row in rows],
        "promotions": [row.get("promotion") for row in rows],
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(FIG_DIR))
    args = parser.parse_args(argv)
    fig_dir = Path(args.out_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    r5 = load_run(RUN_R5)
    r4 = load_run(RUN_R4)
    matplotlib, plt = _setup_matplotlib()
    labels = r5["labels"]

    # 1) 逐批 E0/E2（r5）+ r4 E2 参照
    fig, axis = plt.subplots(figsize=(9.5, 4.6))
    positions = list(range(len(labels)))
    width = 0.36
    axis.bar([p - width / 2 for p in positions], r5["E0"], width,
             label="r5 E0 (retrained M0, static)", color="#8c8c8c")
    axis.bar([p + width / 2 for p in positions], r5["E2"], width,
             label="r5 E2 (adaptive)", color="#4c72b0")
    axis.plot(positions, r4["E2"], marker="o", color="#c44e52", linewidth=1.5,
              label="r4 E2 (official M0, reference)")
    axis.set_xticks(positions, labels)
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("macro-F1 (fixed six classes)")
    axis.set_title("Gas stream: per-batch E0/E2 (r5 formal vs r4 control)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "main_per_batch_e0_e2_vs_r4.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    # 2) 逐批 Δ(E2-E0) 与 r4 Δ
    fig, axis = plt.subplots(figsize=(9.5, 4.2))
    r5_delta = [e2 - e0 for e2, e0 in zip(r5["E2"], r5["E0"])]
    r4_delta = [e2 - e0 for e2, e0 in zip(r4["E2"], r4["E0"])]
    axis.bar([p - 0.19 for p in positions], r5_delta, 0.38, label="r5 E2-E0")
    axis.bar([p + 0.19 for p in positions], r4_delta, 0.38, label="r4 E2-E0")
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Delta macro-F1")
    axis.set_title("Per-batch adaptive gain over static arm (E2-E0)")
    axis.grid(axis="y", alpha=0.3)
    axis.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "main_per_batch_delta.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    # 3) 乙醛（class4）recall / precision 逐批 r4 vs r5
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    for axis, metric in zip(axes, ("class4_recall", "class4_precision")):
        values_r5 = [float(d.get(metric) or 0.0) for d in r5["E2_display"]]
        values_r4 = [float(d.get(metric) or 0.0) for d in r4["E2_display"]]
        axis.plot(positions, values_r4, marker="o", label="r4 E2")
        axis.plot(positions, values_r5, marker="s", label="r5 E2")
        axis.set_xticks(positions, labels)
        axis.set_ylim(-0.02, 1.02)
        axis.set_title("Acetaldehyde {}".format(metric.replace("_", " ")))
        axis.grid(alpha=0.3)
        axis.legend(fontsize=8)
    fig.tight_layout()
    path = fig_dir / "main_acetaldehyde_metrics.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)

    print("FIG_DIR=" + str(fig_dir))
    print("r5 E2", [round(v, 6) for v in r5["E2"]],
          "mean", round(sum(r5["E2"]) / len(r5["E2"]), 6))
    print("r4 E2", [round(v, 6) for v in r4["E2"]],
          "mean", round(sum(r4["E2"]) / len(r4["E2"]), 6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
