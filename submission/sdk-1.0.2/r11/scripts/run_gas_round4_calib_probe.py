#!/usr/bin/env python
"""r4 校准探针：在已训练候选上扫描"先验/类6校准"参数，检查门控/触发的可达性。

只读 batch1..8（同离线回放约束）；不写运行证据，仅写 ``outputs/experiments/d5-gas``
下的探针 JSON，供 r4 预注册选择参数。

用途（关键）：
- 冻结触发规则要求 dev-04(batch6) 上 E2 的 recall_c4<=0.50 / macro_f1<=0.62 /
  precision_c1<=0.60 之一命中才会训练第 3 个候选；校准后的召回复仇者会使前两者失效。
- 本探针扫描 class4 校准强度（tau4 压低）与 class6 额外增益（k6），评估能否在
  batch6 达到 recall_c4<=0.50 且 macro_f1 仍高（其余批不塌）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import run_gas_round4_offline as off  # noqa: E402

from zhixun_engine.tasks.gas import mlp_head_strategy  # noqa: E402
from zhixun_engine.tasks.gas import mlp_head  # noqa: E402

OUT_ROOT = REPO / "outputs" / "experiments" / "d5-gas"
LABELS = (1, 2, 3, 4, 5, 6)


def _prior(y: np.ndarray) -> np.ndarray:
    return np.bincount(y, minlength=6).astype(np.float64) / len(y)


def calibrate(p: np.ndarray, prior: np.ndarray, boost: np.ndarray) -> np.ndarray:
    logp = np.log(np.maximum(p, 1e-300)) + np.log(np.maximum(boost, 1e-12))[None, :]
    logp -= logp.max(axis=1, keepdims=True)
    q = np.exp(logp)
    return q / q.sum(axis=1, keepdims=True)


def prior_boost(prior: np.ndarray, tau: float,
                per_class_tau: Optional[Mapping[str, float]] = None,
                extra: Optional[Mapping[str, float]] = None) -> np.ndarray:
    boost = np.power(np.maximum(prior, 1e-12), -float(tau))
    for key, value in (per_class_tau or {}).items():
        boost[int(key) - 1] = float(np.power(max(prior[int(key) - 1], 1e-12),
                                             -float(value)))
    for key, value in (extra or {}).items():
        boost[int(key) - 1] *= float(value)
    return boost


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--tag", default="calib-probe")
    args = parser.parse_args(argv)

    import os
    plan_path = off.PLAN_PATH.resolve()
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    data_root = Path(args.data_root or os.environ.get("ZHIXUN_DATA_ROOT", ""))
    context = mlp_head_strategy.build_official_context(
        REPO, plan, REPO / ".venv-d01" / "Scripts" / "python.exe",
        use_worker=False)
    package = context["package"]
    initial_path = Path(context["initial_path"])
    source = mlp_head_strategy.OfflineGasFileSource(plan, data_root)
    pool = off.CausalPool(source.load())
    events = {index: pool.event(index) for index in range(1, 7)}
    rows1, _ = pool.pool(1)
    x1, y1 = off._arrays(rows1)
    prior = _prior(y1)

    variants = [
        {"name": "ctrl-full-layer-r2", "kind": "ce"},
        {"name": "wce-invsqrt", "kind": "ce",
         "class_weights": {"formula": "inverse_sqrt"}},
        {"name": "ls-invsqrt", "kind": "ls", "label_smoothing": 0.05,
         "class_weights": {"formula": "inverse_sqrt"}},
        {"name": "wce-invsqrt-c4x1.5", "kind": "ce",
         "class_weights": {"formula": "inverse_sqrt",
                           "multipliers": {"4": 1.5}}},
    ]
    calib_specs: List[Dict[str, Any]] = []
    for tau in (0.5, 0.75, 1.0):
        for tau4 in (None, 0.0, -0.25):
            for extra6 in (1.0, 4.0, 16.0):
                spec = {"tau": tau, "tau4": tau4, "extra6": extra6,
                        "prior_boost": prior_boost(
                            prior, tau,
                            per_class_tau=({"4": tau4} if tau4 is not None else None),
                            extra=({"6": extra6} if extra6 != 1.0 else None))}
                calib_specs.append(spec)

    results: Dict[str, Any] = {}
    for variant in variants:
        name = variant["name"]
        model = package.load_model(initial_path)
        off.fit_variant(model, x1, y1, variant)
        per_batch: Dict[str, Any] = {}
        for event_index in (3, 4, 5):
            event = events[event_index]
            x_e, y_e = off._arrays(event["samples"])
            p_raw = np.asarray(model.predict(x_e), dtype=np.float64)
            raw_metrics = off._metrics(p_raw, y_e, "raw.{}".format(
                event["event_id"]))
            entries = []
            for spec in calib_specs:
                q = calibrate(p_raw, prior, spec["prior_boost"])
                metrics = off._metrics(q, y_e, "calib")
                entries.append({
                    "tau": spec["tau"], "tau4": spec["tau4"],
                    "extra6": spec["extra6"],
                    "macro_f1": metrics["macro_f1_fixed6"],
                    "class4_recall": metrics["class4_recall"],
                    "class4_precision": metrics["class4_precision"],
                    "class6_recall": metrics["class6_recall"],
                    "class6_precision": metrics["class6_precision"],
                    "class1_recall": metrics["class1_recall"],
                    "class1_precision": metrics["class1_precision"],
                })
            per_batch[str(event["event_id"])] = {
                "raw": {k: raw_metrics[k] for k in (
                    "macro_f1_fixed6", "class4_recall", "class4_precision",
                    "class6_recall", "class1_precision", "class1_recall")},
                "calibrations": entries}
        results[name] = per_batch

    out_dir = OUT_ROOT / off._run_id(args.tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    off._write_json(out_dir / "calib_probe.json", {
        "run_id": out_dir.name, "variant_list": research_name_list(variants),
        "fit_prior": {str(i + 1): float(v) for i, v in enumerate(prior)},
        "results": results})
    print("RUN_DIR=" + str(out_dir))
    # 摘要：batch6 上 recall_c4<=0.5 且 macro 高的组合
    lines = ["# r4 校准探针（batch6 触发可达性）", ""]
    for name, batches in results.items():
        entries = batches["gas-mlp-dev-04"]["calibrations"]
        feasible = [e for e in entries if e["class4_recall"] is not None
                    and e["class4_recall"] <= 0.5 and e["macro_f1"] >= 0.75]
        feasible.sort(key=lambda e: -e["macro_f1"])
        lines.append("## {} (batch6 raw macro={:.4f} c4r={})".format(
            name, batches["gas-mlp-dev-04"]["raw"]["macro_f1_fixed6"],
            batches["gas-mlp-dev-04"]["raw"]["class4_recall"]))
        if not feasible:
            lines.append("- 无 recall_c4<=0.5 且 macro>=0.75 的校准组合")
            top = sorted(entries, key=lambda e: -e["macro_f1"])[:3]
            for e in top:
                lines.append("  - best macro: tau={} tau4={} k6={} macro={:.4f} c4r={} c1p={}".format(
                    e["tau"], e["tau4"], e["extra6"], e["macro_f1"],
                    e["class4_recall"], e["class1_precision"]))
        else:
            for e in feasible[:5]:
                lines.append("  - tau={} tau4={} k6={} macro={:.4f} c4r={} c4p={} c6r={} c1p={}".format(
                    e["tau"], e["tau4"], e["extra6"], e["macro_f1"],
                    e["class4_recall"], e["class4_precision"],
                    e["class6_recall"], e["class1_precision"]))
        lines.append("")
    (out_dir / "calib_probe.md").write_text("\n".join(lines) + "\n",
                                            encoding="utf-8")
    (out_dir / "calib_probe_summary.md").write_text("\n".join(lines) + "\n",
                                                    encoding="utf-8")
    print("\n".join(lines))
    return 0


def research_name_list(variants: List[Dict[str, Any]]) -> List[str]:
    return [str(item.get("name")) for item in variants]


if __name__ == "__main__":
    raise SystemExit(main())
