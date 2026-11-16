"""第五轮（r5）跨任务图表生成器（Lead 阶段四；只读 run 产物）。

生成（PNG，Agg 后端，英文标签避免中文字体缺失）：
1. fig_cross_task.png：三任务逐事件 r4 vs r5 主指标（气体 Macro-F1 / 轴承 RMSE /
   发动机 RMSE，后者按 FD002/FD004 着色）。
2. fig_gas_class_f1.png：气体逐批逐类 F1（r4 vs r5）。
3. fig_gas_confusion.png：气体 r5 batch6/7/8 的 E2 混淆矩阵。
4. fig_bearing_devices.png：轴承逐设备 r4 vs r5 RMSE 与高估率。
5. fig_engine_fd.png：发动机 FD002/FD004/FD003 分组 r4 vs r5 RMSE。

用法::

    ./.venv/Scripts/python.exe -X utf8 scripts/round5_figures.py `
      --gas-r5 <dir> --gas-r4 <dir> --bearing-r5 <dir> --bearing-r4 <dir> `
      --engine-r5 <dir> --engine-r4 <dir> --out outputs/experiments/d5r5-lead/figures
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load(run_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    if not run_dir:
        return None
    path = Path(run_dir) / "per_event.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _f1(item: Mapping[str, Any]) -> Optional[float]:
    support = item.get("support") or 0
    predicted = item.get("predicted_support") or 0
    precision = item.get("precision") or 0.0
    recall = item.get("recall") or 0.0
    if not support and not predicted:
        return None
    if not support or not predicted:
        return 0.0
    if precision + recall <= 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def fig_cross_task(gas: Any, bearing: Any, engine: Any,
                   out_dir: Path) -> Optional[Path]:
    panels = []
    if gas:
        panels.append(("Gas: Macro-F1 (higher better)", gas, "gas"))
    if bearing:
        panels.append(("Bearing: RMSE minutes (lower better)", bearing, "bearing"))
    if engine:
        panels.append(("Engine: RMSE cycles (lower better)", engine, "engine"))
    if not panels:
        return None
    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.6))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, run, kind) in zip(axes, panels):
        events = run.get("per_event") or []
        labels = [str(item.get("event_id") or item.get("unit_id"))
                  for item in events]
        e0 = [item.get("E0_primary") for item in events]
        e2 = [item.get("E2_primary") for item in events]
        idx = np.arange(len(labels))
        width = 0.38
        ax.bar(idx - width / 2, e0, width, label="E0", color="#9aa5b1")
        colors = []
        for item in events:
            if kind == "engine":
                uid = str(item.get("unit_id") or "")
                colors.append("#e07a5f" if "FD004" in uid else "#3d7ea6")
            else:
                colors.append("#3d7ea6")
        ax.bar(idx + width / 2, e2, width, label="E2", color=colors)
        ax.set_xticks(idx)
        ax.set_xticklabels([label.replace("-stream", "").replace("gas-mlp-", "b")
                            .replace("bearing-", "").replace("rul-", "")
                            for label in labels],
                           rotation=45, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "fig_cross_task.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def fig_gas_class_f1(gas_r5: Any, gas_r4: Any,
                     out_dir: Path) -> Optional[Path]:
    if not gas_r5:
        return None
    classes = ["1", "2", "3", "4", "5", "6"]
    names = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone",
             "Toluene"]
    batches = [item.get("event_id") for item in gas_r5.get("per_event") or []]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.6), sharey=True)
    r4_map = {item.get("event_id"): item
              for item in (gas_r4 or {}).get("per_event") or []}
    for ax, batch in zip(axes.ravel(), batches):
        item = next(entry for entry in gas_r5["per_event"]
                    if entry.get("event_id") == batch)
        r5f1 = [_f1((item.get("E2_metrics") or {}).get("classes", {})
                    .get(cls, {})) for cls in classes]
        r4item = r4_map.get(batch) or {}
        r4f1 = [_f1((r4item.get("E2_metrics") or {}).get("classes", {})
                    .get(cls, {})) for cls in classes]
        idx = np.arange(len(classes))
        ax.bar(idx - 0.2, [value or 0.0 for value in r4f1], 0.4,
               label="r4 E2", color="#9aa5b1")
        ax.bar(idx + 0.2, [value or 0.0 for value in r5f1], 0.4,
               label="r5 E2", color="#3d7ea6")
        ax.set_xticks(idx)
        ax.set_xticklabels([name[:5] for name in names], rotation=35,
                           ha="right", fontsize=7)
        ax.set_title(str(batch), fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=0.25)
        if batch == batches[0]:
            ax.legend(fontsize=7)
    fig.suptitle("Gas per-class F1 by batch (E2 arm)", fontsize=11)
    fig.tight_layout()
    path = out_dir / "fig_gas_class_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_gas_confusion(gas_r5: Any, out_dir: Path) -> Optional[Path]:
    if not gas_r5:
        return None
    targets = [item for item in gas_r5.get("per_event") or []
               if str(item.get("unit_id")) in
               ("gas.batch6", "gas.batch7", "gas.batch8")]
    if not targets:
        return None
    names = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone",
             "Toluene"]
    fig, axes = plt.subplots(1, len(targets), figsize=(5.2 * len(targets), 4.6))
    if len(targets) == 1:
        axes = [axes]
    for ax, item in zip(axes, targets):
        matrix = np.asarray((item.get("E2_metrics") or {})
                            .get("confusion_matrix") or [], dtype=float)
        support = matrix.sum(axis=1, keepdims=True)
        norm = np.divide(matrix, np.maximum(support, 1e-9))
        image = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(names)))
        ax.set_yticks(range(len(names)))
        ax.set_xticklabels([name[:5] for name in names], rotation=35,
                           ha="right", fontsize=7)
        ax.set_yticklabels([name[:5] for name in names], fontsize=7)
        ax.set_title("{} E2 confusion\n(n={})".format(
            item.get("unit_id"), item.get("n_samples")), fontsize=9)
        ax.set_xlabel("predicted", fontsize=8)
        ax.set_ylabel("true", fontsize=8)
        for row in range(matrix.shape[0]):
            for col in range(matrix.shape[1]):
                value = matrix[row, col]
                if value:
                    ax.text(col, row, int(value), ha="center", va="center",
                            fontsize=6,
                            color="white" if norm[row, col] > 0.5 else "black")
    fig.colorbar(image, ax=list(axes), fraction=0.025, pad=0.02)
    fig.suptitle("Gas E2 confusion matrices (row-normalised)", fontsize=11)
    path = out_dir / "fig_gas_confusion.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def fig_bearing_devices(bearing_r5: Any, bearing_r4: Any,
                        out_dir: Path) -> Optional[Path]:
    if not bearing_r5:
        return None
    events = bearing_r5.get("per_event") or []
    labels = [str(item.get("unit_id") or "").split(".")[-1]
              for item in events]
    r4_map = {item.get("unit_id"): item
              for item in (bearing_r4 or {}).get("per_event") or []}
    r5_rmse = [item.get("E2_primary") for item in events]
    r4_rmse = [(r4_map.get(item.get("unit_id")) or {}).get("E2_primary")
               for item in events]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    idx = np.arange(len(labels))
    axes[0].bar(idx - 0.2, [value or 0 for value in r4_rmse], 0.4,
                label="r4 E2", color="#9aa5b1")
    axes[0].bar(idx + 0.2, [value or 0 for value in r5_rmse], 0.4,
                label="r5 E2", color="#3d7ea6")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(labels, rotation=0, fontsize=8)
    axes[0].set_ylabel("RMSE (minutes)")
    axes[0].set_title("Bearing per-device RMSE", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    r5_rate = [(item.get("E2_metrics") or {}).get("overestimate_rate")
               for item in events]
    r4_rate = [((r4_map.get(item.get("unit_id")) or {}).get("E2_metrics") or {})
               .get("overestimate_rate") for item in events]
    axes[1].bar(idx - 0.2, [value or 0 for value in r4_rate], 0.4,
                label="r4 E2", color="#9aa5b1")
    axes[1].bar(idx + 0.2, [value or 0 for value in r5_rate], 0.4,
                label="r5 E2", color="#e07a5f")
    axes[1].set_xticks(idx)
    axes[1].set_xticklabels(labels, fontsize=8)
    axes[1].set_ylabel("overestimate rate")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("Bearing overestimate rate", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "fig_bearing_devices.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def fig_engine_fd(engine_r5: Any, engine_r4: Any,
                  out_dir: Path) -> Optional[Path]:
    if not engine_r5:
        return None

    def _group(run: Any) -> Dict[str, List[float]]:
        out: Dict[str, List[float]] = {}
        for item in (run or {}).get("per_event") or []:
            unit = str(item.get("unit_id") or "")
            fd = "FD003" if "FD003" in unit else (
                "FD004" if "FD004" in unit else "FD002")
            out.setdefault(fd, []).append(item.get("E2_primary"))
        return out

    r5 = _group(engine_r5)
    r4 = _group(engine_r4)
    groups = [fd for fd in ("FD002", "FD004", "FD003") if fd in r5]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
    idx = np.arange(len(groups))
    r5_means = [float(np.mean([v for v in r5[fd] if v is not None]))
                for fd in groups]
    r4_means = [float(np.mean([v for v in r4.get(fd, []) if v is not None]))
                if r4.get(fd) else 0.0 for fd in groups]
    axes[0].bar(idx - 0.2, r4_means, 0.4, label="r4 E2", color="#9aa5b1")
    axes[0].bar(idx + 0.2, r5_means, 0.4, label="r5 E2", color="#3d7ea6")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels(groups)
    axes[0].set_ylabel("mean RMSE (cycles)")
    axes[0].set_title("Engine per-FD mean RMSE", fontsize=10)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)
    events = engine_r5.get("per_event") or []
    labels = [str(item.get("event_id") or "").replace("rul-", "")
              for item in events]
    values = [item.get("E2_primary") or 0.0 for item in events]
    axes[1].bar(range(len(values)), values, color="#3d7ea6")
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    axes[1].set_ylabel("RMSE (cycles)")
    axes[1].set_title("Engine per-event RMSE (r5 E2)", fontsize=10)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "fig_engine_fd.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gas-r5", "gas-r4", "bearing-r5", "bearing-r4",
                 "engine-r5", "engine-r4"):
        parser.add_argument("--" + name, default=None)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(list(argv) if argv is not None else None)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    gas_r5 = _load(args.gas_r5)
    gas_r4 = _load(args.gas_r4)
    bearing_r5 = _load(args.bearing_r5)
    bearing_r4 = _load(args.bearing_r4)
    engine_r5 = _load(args.engine_r5)
    engine_r4 = _load(args.engine_r4)
    produced: List[str] = []
    for path in (
        fig_cross_task(gas_r5, bearing_r5, engine_r5, out_dir),
        fig_gas_class_f1(gas_r5, gas_r4, out_dir),
        fig_gas_confusion(gas_r5, out_dir),
        fig_bearing_devices(bearing_r5, bearing_r4, out_dir),
        fig_engine_fd(engine_r5, engine_r4, out_dir),
    ):
        if path is not None:
            produced.append(str(path))
    print(json.dumps({"out": str(out_dir), "figures": produced},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
