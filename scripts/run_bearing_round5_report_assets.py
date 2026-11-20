"""第五轮轴承报告图（主结果 / 双报告 LOO / 特征消融 / OOD / Arm-B）。

只读取运行产物（已封存的 stream / LOO / B2B3B4 / B1 目录），不改写任何 run：
- ``bearing-stream-r5-fixed-*``：E0 vs E2 五事件、promotion 记录；
- ``loo-r5-*``：in-domain 折 vs out-of-domain 折（"不宣称跨工况"的双报告图）；
- ``b2b3b4-features-*``：特征消融、OOD 分数、Arm-B 反事实；
- ``b1-failure-analysis-*``：复制逐设备 RMSE / RUL 轨迹 / 逐工况 / 逐阶段图。

用法：
    .venv\\Scripts\\python.exe -X utf8 scripts\\run_bearing_round5_report_assets.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "d5r5-bearing"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def latest(prefix: str) -> Optional[Path]:
    candidates = sorted([item for item in OUT_ROOT.glob(prefix + "*") if item.is_dir()])
    return candidates[-1] if candidates else None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream-run", default=None)
    parser.add_argument("--loo-run", default=None)
    parser.add_argument("--features-run", default=None)
    parser.add_argument("--b1-run", default=None)
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    args = parser.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    stream_dir = Path(args.stream_run) if args.stream_run else latest(
        "bearing-stream-r5-fixed-")
    loo_dir = Path(args.loo_run) if args.loo_run else latest("loo-r5-")
    features_dir = Path(args.features_run) if args.features_run else latest(
        "b2b3b4-features-")
    b1_dir = Path(args.b1_run) if args.b1_run else latest("b1-failure-analysis-")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = Path(args.out_root) / "r5-report-assets-{}".format(stamp)
    figures = out_dir / "figures"
    figures.mkdir(parents=True)
    manifest: Dict[str, Any] = {"generated_at": utc_now(), "figures": {}}

    def save(fig, name: str) -> None:
        path = figures / name
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        manifest["figures"][name] = str(path.relative_to(REPO_ROOT))

    # ---- Fig 5: stream E0 vs E2 五事件 ----
    if stream_dir and (stream_dir / "result.json").is_file():
        result = read_json(stream_dir / "result.json")
        per_event = result["aggregation"]["per_event"]
        labels = [row["event_id"].replace("bearing-", "") for row in per_event]
        e0 = [row["E0_rmse"] for row in per_event]
        e2 = [row["E2_rmse"] for row in per_event]
        positions = np.arange(len(labels))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.bar(positions - 0.2, e0, width=0.38, label="E0 static (official ckpt)")
        ax.bar(positions + 0.2, e2, width=0.38, label="E2 adaptive (promoted cand)")
        for index, (base, candidate) in enumerate(zip(e0, e2)):
            if abs(candidate - base) > 1e-9:
                ax.annotate("{:+.1%}".format((candidate - base) / base),
                            (positions[index], max(base, candidate)),
                            textcoords="offset points", xytext=(0, 4),
                            ha="center", fontsize=9, color="tab:red")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_ylabel("RMSE (minutes)")
        verdict = result.get("verdict", {}).get("status")
        aggregation = result.get("aggregation", {})
        ax.set_title(
            "r5 stream ({}): E0 {:.2f} -> E2 {:.2f} min, mean Δ {:+.2%}".format(
                verdict, aggregation.get("E0_mean_rmse", float("nan")),
                aggregation.get("E2_mean_rmse", float("nan")),
                aggregation.get("mean_relative_delta", 0.0)))
        ax.legend()
        save(fig, "fig5_stream_e0_vs_e2.png")
        manifest["stream_run"] = str(stream_dir.relative_to(REPO_ROOT))
        manifest["promotions"] = read_json(stream_dir / "state/state.json").get(
            "promotions")

    # ---- Fig 6: LOO 双报告（in-domain vs out-of-domain） ----
    if loo_dir and (loo_dir / "result.json").is_file():
        report = read_json(loo_dir / "result.json")
        candidate = report["candidates"]["affine-scale-calib-v1"]
        in_rows = candidate["folds"]
        out_rows = candidate["out_of_domain_folds"]
        labels = [row["unit_id"] for row in in_rows] + \
                 [row["unit_id"] for row in out_rows]
        values = [row["delta"]["rmse_relative"] for row in in_rows] + \
                 [row["delta"]["rmse_relative"] for row in out_rows]
        colors = ["tab:green"] * len(in_rows) + ["tab:red"] * len(out_rows)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        positions = np.arange(len(labels))
        ax.bar(positions, values, color=colors)
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axhline(0.02, color="tab:orange", linestyle="--", linewidth=0.9,
                   label="+2% worst-device limit (frozen)")
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_ylabel("candidate ΔRMSE (relative)")
        ax.set_title(
            "r5 LOO dual report: in-domain folds (green, evidence) vs "
            "out-of-domain 40Hz (red, NOT a cross-condition claim)")
        for index, value in enumerate(values):
            ax.annotate("{:+.1%}".format(value), (positions[index], value),
                        textcoords="offset points",
                        xytext=(0, 4 if value >= 0 else -12), ha="center",
                        fontsize=8)
        ax.legend()
        save(fig, "fig6_loo_dual_report.png")
        manifest["loo_run"] = str(loo_dir.relative_to(REPO_ROOT))
        manifest["affine_scale"] = candidate["affine_scale"]

    # ---- Fig 7/8/9: features / OOD / Arm-B ----
    if features_dir and (features_dir / "result.json").is_file():
        features = read_json(features_dir / "result.json")
        ablation = features["b2_ablation"]
        keys = list(ablation)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
        ax = axes[0]
        means = [ablation[key]["mean_rmse_relative"] for key in keys]
        worst = [ablation[key]["worst_fold_rmse_relative"] for key in keys]
        positions = np.arange(len(keys))
        ax.bar(positions - 0.2, means, width=0.38, label="mean ΔRMSE")
        ax.bar(positions + 0.2, worst, width=0.38, label="worst-unit ΔRMSE")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axhline(0.02, color="tab:orange", linestyle="--", linewidth=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels([key.replace("_", "\n") for key in keys], fontsize=7)
        ax.set_ylabel("ΔRMSE (relative)")
        ax.set_title("B2 feature ablation (residual Ridge, S1=775 rows)")
        ax.legend()
        ax = axes[1]
        temporal = features["b4_temporal"]
        t_keys = list(temporal)
        means = [temporal[key]["mean_rmse_relative"] for key in t_keys]
        worst = [temporal[key]["worst_fold_rmse_relative"] for key in t_keys]
        positions = np.arange(len(t_keys))
        ax.bar(positions - 0.2, means, width=0.38, label="mean ΔRMSE")
        ax.bar(positions + 0.2, worst, width=0.38, label="worst-unit ΔRMSE")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.axhline(0.02, color="tab:orange", linestyle="--", linewidth=0.9)
        ax.set_xticks(positions)
        ax.set_xticklabels([key.replace("_", "\n") for key in t_keys], fontsize=7)
        ax.set_title("B4 causal rolling-window features")
        ax.legend()
        save(fig, "fig7_feature_temporal_ablation.png")

        ood = features["b3_ood"]
        units = list(ood["units"])
        fig, ax = plt.subplots(figsize=(10, 4.5))
        euclidean = [ood["units"][unit]["euclidean"]["mean"] for unit in units]
        iforest = [ood["units"][unit]["iforest"]["mean"] for unit in units]
        positions = np.arange(len(units))
        ax.bar(positions - 0.2, euclidean, width=0.38, label="z-euclidean (mean)")
        ax.bar(positions + 0.2, iforest, width=0.38, label="IsolationForest (mean)")
        ax.set_xticks(positions)
        ax.set_xticklabels([unit + ("\n(40Hz)" if ood["units"][unit]["condition"]
                                    == "40Hz10kN" else "") for unit in units],
                           fontsize=8)
        ax.set_title("B3 OOD scores vs fit pool (in-domain vs out-of-domain)")
        ax.legend()
        save(fig, "fig8_ood_scores.png")

        arm_b = features["arm_b_offline"]
        rows = arm_b["gate_device_counterfactual"]
        fig, ax = plt.subplots(figsize=(8, 4.3))
        labels = [row["event_id"].replace("bearing-", "") for row in rows]
        positions = np.arange(len(rows))
        ax.bar(positions - 0.2, [row["arm_a_relative"] for row in rows],
               width=0.38, label="Arm-A (r3 roles, a≈0.818)")
        ax.bar(positions + 0.2, [row["arm_b_relative"] for row in rows],
               width=0.38, label="Arm-B (6-unit init_fit, a≈1.013)")
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels)
        ax.set_ylabel("counterfactual ΔRMSE on gate devices")
        ax.set_title("Arm-B role extension: safety fix, gain goes to zero")
        ax.legend()
        save(fig, "fig9_arm_b_counterfactual.png")
        manifest["features_run"] = str(features_dir.relative_to(REPO_ROOT))

    # ---- 复制 B1 图 ----
    if b1_dir and (b1_dir / "figures").is_dir():
        for source in sorted((b1_dir / "figures").glob("*.png")):
            target = figures / source.name
            shutil.copy2(source, target)
            manifest["figures"][source.name] = str(target.relative_to(REPO_ROOT))
        manifest["b1_run"] = str(b1_dir.relative_to(REPO_ROOT))

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("assets dir:", out_dir)
    print(json.dumps(manifest["figures"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
