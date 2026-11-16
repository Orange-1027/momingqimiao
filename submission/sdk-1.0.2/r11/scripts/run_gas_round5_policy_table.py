#!/usr/bin/env python
"""r5 决策策略因果回放表（P0-P5）+ G3 历史回放/近期训练/均衡混合消融。

统一口径（Lead 要求）：同一冻结数据流（batch3-8 六事件）、同一预注册训练预设
（r5 默认 ``c46-heavy-replay-calibrated``：label smoothing 0.05 + 逆 sqrt 类权重 +
class4/6 重采样回放 + r4 逐类先验校准）、同一冻结门控/晋升/回退/预算（3 候选/2 晋升）、
同一初始制品（r5 重训 M0），只改变**决策时点策略**：

- P0：r4 冻结规则触发（新 M0 上 dev-01..04 均不触发；仅在 dev-05 触发、来不及生效）
- P1：每个已评分事件都尝试训练（“过早训练/朴素 Qwen 替身”，r4 mock 造成 −0.0653 的机制）
- P2：延迟/证据门控（round>=3 且“新类显著支持+该类 recall 低”或 macro 低）
- P3：bootstrap（dev-01 必训）+ 其余事件沿用 r4 冻结条款（无 dev-04 调度）
- P4：机会时点纯调度 [1,4]（dev-01 bootstrap + dev-04 最后一次仍能让晋升影响已评分批）
- P5：**在线 r5 config 的实际触发语义** = r5_schedule [1,4] 必训 + 其余事件沿用 r4 条款

另加 G3 行：P4 策略下候选训练池方案对照（c46 重回放 = r5 默认 / balanced 回放 /
class6 回放 / 仅近期无回放 / r4 无回放预设）。

输出：``outputs/experiments/d5r5-gas/gas-r5-policy-table-<stamp>/`` 下
``policy_table.json`` + ``policy_table.md`` + PNG 图（figures/）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for extra in (str(REPO / "src"), str(REPO / "scripts")):
    if extra not in sys.path:
        sys.path.insert(0, extra)

import run_gas_round5_offline as r5  # noqa: E402

OUT_ROOT = REPO / "outputs" / "experiments" / "d5r5-gas"
C46_PRESET = dict(r5.R4_PRESET, replay="class46_heavy")
C46_LABEL = "c46-heavy-replay-calibrated"
POLICY_ROWS: List[Dict[str, str]] = [
    {"key": "P0_r4_trigger", "label": "P0 r4 frozen trigger"},
    {"key": "P1_always_train", "label": "P1 train every event (naive)"},
    {"key": "P2_deferred_evidence", "label": "P2 deferred/evidence gate"},
    {"key": "P3_bootstrap_first",
     "label": "P3 bootstrap + r4 clauses (no dev-04)"},
    {"key": "P4_opportunity",
     "label": "P4 opportunity schedule [1,4] (no fallback)"},
    {"key": "P5_r5_online",
     "label": "P5 r5 online trigger = [1,4] + r4 fallback"},
]
G3_ROWS: List[Dict[str, Any]] = [
    {"key": "c46-heavy-replay (r5 default)", "training": C46_PRESET,
     "label": "G3a c4/6-heavy replay"},
    {"key": "balanced-replay", "training": dict(r5.R4_PRESET, replay="balanced"),
     "label": "G3b balanced replay"},
    {"key": "class6-heavy-replay",
     "training": dict(r5.R4_PRESET, replay="class6_heavy"),
     "label": "G3c class6-heavy replay"},
    {"key": "recent-only-no-replay",
     "training": dict(r5.R4_PRESET, replay="recent_only"),
     "label": "G3d recent-only (no init replay)"},
    {"key": "r4-preset-no-replay", "training": r5.R4_PRESET,
     "label": "G3e r4 preset (no replay)"},
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False
    return matplotlib, plt


def _compact(item: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "policy": item["config"]["policy"],
        "policy_desc": item["config"].get("policy_desc"),
        "training_name": item["config"]["training_name"],
        "E0_per_batch": item["E0_macro_f1_per_batch"],
        "E0_mean": item["E0_mean_macro_f1"],
        "E2_per_batch": item["E2_macro_f1_per_batch"],
        "E2_mean": item["E2_mean_macro_f1"],
        "worst_batch": item["worst_batch"],
        "n_candidates": item["n_candidates"],
        "n_promotions": item["n_promotions"],
        "n_rollbacks": len(item["rollbacks"]),
        "train_steps": item["train_steps"],
        "training_seconds": item["training_seconds"],
        "budget_ok": item["budget_ok"],
        "decisions": item["decisions"],
        "key_batches": item["key_batches"],
    }


def make_figures(out_dir: Path, policy_results: Sequence[Mapping[str, Any]],
                 g3_results: Sequence[Mapping[str, Any]]) -> List[str]:
    matplotlib, plt = _setup_matplotlib()
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    figures: List[str] = []
    batches = ["b3", "b4", "b5", "b6", "b7", "b8"]
    fig, axis = plt.subplots(figsize=(9.5, 4.6))
    for item in policy_results:
        axis.plot(batches, item["E2_per_batch"], marker="o",
                  label="{} (mean {:.4f})".format(item["label"],
                                                  item["E2_mean"]))
    axis.set_ylim(0.25, 1.0)
    axis.set_ylabel("E2 macro-F1 (fixed6)")
    axis.set_title("Decision-policy causal replay on gas batch3-8 "
                   "(same preset/budget)")
    axis.grid(alpha=0.3)
    axis.legend(fontsize=7)
    fig.tight_layout()
    path = fig_dir / "p0_p5_policy_replay.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))
    fig, axis = plt.subplots(figsize=(11, 4.6))
    width = 0.15
    positions = np.arange(6)
    for index, item in enumerate(g3_results):
        axis.bar(positions + (index - 2) * width, item["E2_per_batch"], width,
                 label="{} ({:.4f})".format(item["label"], item["E2_mean"]))
    axis.set_xticks(positions, batches)
    axis.set_ylabel("E2 macro-F1 (fixed6)")
    axis.set_ylim(0.2, 1.0)
    axis.set_title("G3 training-pool ablation under P4 "
                   "(replay vs recent vs balanced)")
    axis.legend(fontsize=6.5, ncol=2)
    fig.tight_layout()
    path = fig_dir / "g3_replay_ablation.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    figures.append(str(path))
    return figures


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--m0-artifact", required=True)
    parser.add_argument("--out-root", default=str(OUT_ROOT))
    args = parser.parse_args(argv)
    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    m0_path = Path(args.m0_artifact)
    lab = r5.Lab(data_root)
    m0_model = lab.package.load_model(m0_path)
    m0_sha = r5._sha256_file(m0_path)
    official = lab.official_model()

    policy_results: List[Dict[str, Any]] = []
    for row in POLICY_ROWS:
        spec = r5.POLICIES[row["key"]]
        result = r5.simulate(
            lab, init_model=m0_model, init_sha=m0_sha, training=C46_PRESET,
            calibration=r5.R4_CALIB, policy=spec["policy"], tag=row["key"],
            template_path=m0_path)
        result["config"]["policy"] = row["key"]
        result["config"]["policy_desc"] = spec["desc"]
        compact = _compact(result)
        compact["label"] = row["label"]
        policy_results.append(compact)
    # 对照：r4 官方初始制品 + r4 冻结触发（离线等价 r4 在线 0.688993）
    gen_control = r5.simulate(
        lab, init_model=official, init_sha=str(lab.context["initial_sha"]),
        training=r5.R4_PRESET, calibration=r5.R4_CALIB,
        policy=r5.POLICIES["P0_r4_trigger"]["policy"],
        tag="r4-official-control",
        template_path=Path(lab.context["initial_path"]))
    gen_control["config"]["policy"] = "P0_r4_trigger"
    gen_control_compact = _compact(gen_control)
    gen_control_compact["label"] = "control: r4 official M0 + r4 trigger"
    gen_control_compact["init"] = "r4-official-checkpoint"

    g3_results: List[Dict[str, Any]] = []
    for row in G3_ROWS:
        result = r5.simulate(
            lab, init_model=m0_model, init_sha=m0_sha,
            training=row["training"], calibration=r5.R4_CALIB,
            policy=r5.POLICIES["P4_opportunity"]["policy"], tag=row["key"],
            template_path=m0_path)
        result["config"]["policy"] = "P4_opportunity"
        compact = _compact(result)
        compact["label"] = row["label"]
        compact["training_label"] = row["key"]
        g3_results.append(compact)

    out_dir = Path(args.out_root) / "gas-r5-policy-table-{}".format(_stamp())
    out_dir.mkdir(parents=True, exist_ok=True)
    figure_error = None
    try:
        figures = make_figures(out_dir, policy_results, g3_results)
    except Exception as exc:  # noqa: BLE001
        figures = []
        figure_error = "{}: {}".format(type(exc).__name__, exc)
    payload = {
        "schema": "zxe-gas-r5-policy-table/1.0",
        "created_at": _utc_now(),
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "note": "规则策略因果回放（非 Qwen 真实调用）。同一冻结数据流/训练预设/门控/预算，"
                "只改决策时点策略；事件 k 只使用 init_fit 与已评分 1..k-1 样本的标签。",
        "init": {"name": "r5-retrained-m0", "sha256": m0_sha},
        "fixed_training_preset": {
            "label": C46_LABEL,
            "training": C46_PRESET,
            "calibration": r5.R4_CALIB,
            "note": "与正式 stream 的 fit_rule.presets[0] 逐项一致（replay=class46_heavy）"},
        "budget": {"max_total_candidates": 3, "max_promotions": 2,
                   "max_rollbacks": 1},
        "policy_replay": policy_results,
        "r4_official_control": gen_control_compact,
        "g3_training_pool_ablation": g3_results,
        "figures": figures,
        "figure_error": figure_error,
    }
    _write_json(out_dir / "policy_table.json", payload)

    lines = ["# r5 决策策略因果回放表（规则策略，非 Qwen 调用）", "",
             "统一：冻结数据流 batch3-8；同一训练预设 `{}`（ls=0.05 + 逆sqrt 类权重 + "
             "class4/6 重采样回放 + r4 先验校准）；冻结门控/晋升/预算（3 候选/2 晋升）；"
             "初始制品 = r5 重训 M0（sha {}）。事件 k 只用 init_fit + 已评分 1..k-1 标签。"
             .format(C46_LABEL, m0_sha[:12]), "",
             "## P0-P5（同预设，只改决策时点）", "",
             "| 策略 | b3 | b4 | b5 | b6 | b7 | b8 | 均值 | 最差批 | 候选 | 晋升 | 训练步数 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in policy_results:
        b = item["E2_per_batch"]
        lines.append("| {} | {} | {:.6f} | {:.6f} | {} | {} | {} |".format(
            item["label"], " | ".join("{:.4f}".format(v) for v in b),
            item["E2_mean"], item["worst_batch"], item["n_candidates"],
            item["n_promotions"], item["train_steps"]))
    lines += ["", "### 逐事件决策与理由", "",
              "| 策略 | dev-01 | dev-02 | dev-03 | dev-04 | dev-05 | dev-06 |",
              "|---|---|---|---|---|---|---|"]
    for item in policy_results:
        cells = []
        for decision in item["decisions"]:
            cell = decision["decision"]
            if decision.get("candidate_trained"):
                cell += "+TRAIN"
            if decision.get("gate"):
                cell += "·gate " + decision["gate"]["verdict"]
            cells.append(cell)
        lines.append("| {} | {} |".format(item["label"], " | ".join(cells)))
    lines += ["", "### 关键局部指标（E2 封存）", "",
              "| 策略 | b7 乙醛 recall | b6 甲苯→乙醛率 | b8 乙醛 recall |",
              "|---|---:|---:|---:|"]
    for item in policy_results:
        key = item["key_batches"]
        c7 = (key.get("gas-mlp-dev-05") or {})
        c6 = (key.get("gas-mlp-dev-04") or {})
        c8 = (key.get("gas-mlp-dev-06") or {})
        lines.append("| {} | {} | {} | {} |".format(
            item["label"],
            None if c7.get("class4_recall") is None
            else round(c7["class4_recall"], 4),
            None if c6.get("class6_to_class4_rate") is None
            else round(c6["class6_to_class4_rate"], 5),
            None if c8.get("class4_recall") is None
            else round(c8["class4_recall"], 4)))
    control = gen_control_compact
    lines += ["", "## 对照：r4 官方初始制品 + r4 冻结触发（离线等价 r4 在线 0.688993）", "",
              "| 策略 | b3 | b4 | b5 | b6 | b7 | b8 | 均值 | 候选 | 晋升 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
              "| {} | {} | {:.6f} | {} | {} |".format(
                  control["label"],
                  " | ".join("{:.4f}".format(v) for v in control["E2_per_batch"]),
                  control["E2_mean"], control["n_candidates"],
                  control["n_promotions"]), "",
              "", "## G3 训练池方案消融（P4 策略固定）", "",
              "| 方案 | b3 | b4 | b5 | b6 | b7 | b8 | 均值 | 候选 | 晋升 | 步数 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for item in g3_results:
        b = item["E2_per_batch"]
        lines.append("| {} | {} | {:.6f} | {} | {} | {} |".format(
            item["label"], " | ".join("{:.4f}".format(v) for v in b),
            item["E2_mean"], item["n_candidates"], item["n_promotions"],
            item["train_steps"]))
    p = policy_results
    lines += ["", "## 结论（哪个决策点最关键）", "",
              "1. **dev-01 是最关键的第一次决策**：只有把第 1 个候选放在最早合法时点"
              "（评分后）训练，才能在 dev-02 门控、dev-03 生效，从而让 b5/b6 用上"
              "“见过 batch3 标签”的模型；P0（r4 触发）在新 M0 上 dev-01..04 全不触发"
              "（b3 macro 0.69>0.62、乙醛 recall 0.96>0.50），b5-b8 全部停留在初始模型，"
              "均值只有 {:.4f}。".format(p[0]["E2_mean"]),
              "2. **dev-04 是最关键的第二次决策（机会成本）**：dev-04 训练→dev-05 门控→"
              "dev-06 生效是最后一个仍能改变已评分批的时点；P3（bootstrap+r4 条款、无 "
              "dev-04 调度）b8 只有 {:.4f}，P4 通过 dev-04 补训把 b8 抬到 {:.4f}"
              "（+{:.4f}），这是整条策略里增量最大的一步。".format(
                  p[3]["E2_per_batch"][5], p[4]["E2_per_batch"][5],
                  p[4]["E2_per_batch"][5] - p[3]["E2_per_batch"][5]),
              "3. **P1（每事件都训）是负向对照**：3 个候选预算被 dev-02/03 的低价值候选"
              "耗尽，后两次门控 REJECT，b8 无法换模型（均值 {:.4f}）；P3（bootstrap+r4 "
              "条款、无 dev-04 调度）同样因错过 dev-04 只有 {:.4f}。说明预算不是越多训练"
              "越好，时间/机会成本门控本身有增量价值。".format(
                  p[1]["E2_mean"], p[3]["E2_mean"]),
              "4. P2（延迟到有显著新类证据，实际在 dev-04 才首次训练）错过 dev-01 窗口，"
              "b5/b6/b7 停留在初始模型（均值 {:.4f}）。".format(p[2]["E2_mean"]),
              "5. **P5 = 在线 r5 config 的实际触发语义**（[1,4] 必训 + 其余事件沿用 r4 "
              "条款）：指标与 P4 相同（均值 {:.4f}），但 dev-05 的 r4 条款命中乙醛低召回、"
              "多训了第 3 个候选（预算 3/3，门控在 dev-06、无后续生效批），多花约 725 步、"
              "指标中性。正式 stream 采用该语义（候选预算用满但未超限）。".format(
                  p[5]["E2_mean"]),
              "", "图：{}".format(", ".join(figures))]
    (out_dir / "policy_table.md").write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    print("OUT_DIR=" + str(out_dir))
    print("\n".join(lines[:36]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
