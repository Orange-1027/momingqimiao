"""更正 P2 晋升后评分汇总（不修改原始实验记录）。

原实现用“最终冠军”在事后重算所有后续事件，导致第一轮晋升覆盖范围被错误扩大到 batch8。
本脚本从原始实验的 **各事件封存预测 + 账本 metrics(kind=champion)** 按模型哈希归属，
生成更正后的 post_promotion_scoring；影子评分与事后反事实分别保留字段。

输出（原始实验目录下，不覆盖 result.json）：
  corrections/post_promotion_scoring_corrected.json
  corrections/correction_record.json
  corrections/metrics_post_promotion_corrected.csv
  corrections/README.md
人工目录：实验报告_更正版.md、更正说明_晋升后评分_20261111.md、指标_更正版.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness import runtime as harness_runtime  # noqa: E402
from zhixun_engine.harness.post_promotion import attribute_post_promotion  # noqa: E402
from zhixun_engine.tasks.gas import dataset as gas_dataset  # noqa: E402
from zhixun_engine.tasks.gas.adapter import GasTaskAdapter  # noqa: E402

EXPECTED_ACTUAL = {
    "gas-p2-dev-03": 0.6154514166685959,
    "gas-p2-dev-04": 0.512804192746635,
    "gas-p2-dev-05": 0.731231337224132,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _counterfactual(exp_dir: Path, result: Dict[str, Any], data_root: Path) -> Dict[str, Dict[str, Any]]:
    plan_path = REPO / "configs" / "data_splits" / "gas_p2.json"
    bundle = gas_dataset.load_gas_split(plan_path, data_root)
    adapter = GasTaskAdapter()
    events = {event["event_id"]: event for event in result["events"]}
    output: Dict[str, Dict[str, Any]] = {}
    for promotion in result["promotions"]:
        if not promotion.get("promoted"):
            continue
        target_order = int(events[promotion["target_event_id"]]["arrival_order"])
        later = sorted([event for event in result["events"]
                        if int(event["arrival_order"]) >= target_order],
                       key=lambda item: item["arrival_order"])
        pipeline = adapter.load_pipeline(Path(promotion["previous_stable_path"]))
        per_event = {}
        for event in later:
            unit_id = event["unit_id"]
            rows = bundle.unit_rows[unit_id]
            sample_ids = ["{}#row{:05d}".format(unit_id, i) for i in range(rows.n_rows)]
            from zhixun_engine.core.contracts import FeatureView
            from zhixun_engine.harness.authority import feature_hash_of
            view = FeatureView(event_id=event["event_id"], unit_id=unit_id,
                               arrival_order=int(event["arrival_order"]), role="dev_stream",
                               sample_ids=tuple(sample_ids),
                               features=tuple(tuple(float(v) for v in row) for row in rows.features),
                               feature_hash=feature_hash_of(sample_ids, rows.features))
            prediction = adapter.predict(pipeline, view)
            metrics = adapter.score(rows.labels, prediction["predictions"],
                                    "cf.{}".format(event["event_id"]))
            per_event[event["event_id"]] = {
                "macro_f1": metrics["eval/current/macro_f1"],
                "note": "旧现役在标签释放后事后重算，仅解释，不是封存预测。",
            }
        output[promotion["candidate_id"]] = per_event
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", required=True)
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--report-dir", default=None)
    parser.add_argument("--swanlab-mode", default="auto",
                        choices=["auto", "online", "offline", "none"])
    args = parser.parse_args(argv)
    exp_dir = Path(args.experiment_dir).resolve()
    result = json.loads((exp_dir / "result.json").read_text(encoding="utf-8"))
    corrected = attribute_post_promotion(exp_dir)
    data_root = gas_dataset.resolve_data_root(args.data_root)
    counterfactual = _counterfactual(exp_dir, result, data_root)
    for item in corrected["promotions"]:
        cf = counterfactual.get(item["candidate_id"], {})
        for event in item["actual_scoring"]:
            entry = cf.get(event["event_id"])
            event["counterfactual_previous_champion_macro_f1"] = (
                entry["macro_f1"] if entry else None)
            event["counterfactual_gain_vs_previous_champion"] = (
                (event["e1_actual_macro_f1"] - entry["macro_f1"])
                if entry and event["e1_actual_macro_f1"] is not None else None)
            event["counterfactual_note"] = (
                "事后反事实（旧现役重算），与 actual_source 分开；不参与实际评分汇总。")

    original_wrong: List[Dict[str, Any]] = []
    for wrong in result.get("post_promotion_scoring", []):
        for item in wrong.get("post_promotion_events", []):
            original_wrong.append({
                "candidate_id": wrong.get("candidate_id"),
                "event_id": item.get("event_id"),
                "reported_e1_actual_macro_f1": item.get("e1_actual_macro_f1"),
                "method": "最终冠军在事后重算（错误方法）",
            })
    corrected_flat: List[Dict[str, Any]] = []
    expected_ok = True
    for promotion in corrected["promotions"]:
        for event in promotion["actual_scoring"]:
            corrected_flat.append({
                "candidate_id": promotion["candidate_id"],
                "promotion_target_event": promotion["promotion_target_event"],
                "event_id": event["event_id"],
                "sealed_model_sha256": event["sealed_model_sha256"],
                "seal_id": event["seal_id"],
                "metric_id": event["metric_id"],
                "e1_actual_macro_f1": event["e1_actual_macro_f1"],
                "e0_frozen_macro_f1": event["e0_frozen_macro_f1"],
                "actual_gain_vs_e0": event["actual_gain_vs_e0"],
                "counterfactual_previous_champion_macro_f1":
                    event.get("counterfactual_previous_champion_macro_f1"),
                "counterfactual_gain_vs_previous_champion":
                    event.get("counterfactual_gain_vs_previous_champion"),
                "decision_shadow_scoring": promotion.get("decision_shadow_scoring"),
            })
            expected = EXPECTED_ACTUAL.get(event["event_id"])
            if expected is not None and abs(event["e1_actual_macro_f1"] - expected) > 1e-12:
                expected_ok = False
    if not expected_ok:
        print("[FAIL] 更正后的实际分数与预期不符", file=sys.stderr)
        return 1
    correction_id = "gas-p2-post-promotion-correction-{}".format(
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    cdir = exp_dir / "corrections"
    cdir.mkdir(parents=True, exist_ok=True)
    harness_runtime.write_json(cdir / "post_promotion_scoring_corrected.json", corrected)
    record = {
        "schema": "zxe-correction/1.0",
        "correction_id": correction_id,
        "created_at": _utc_now(),
        "original_experiment_id": result["experiment_id"],
        "original_swanlab_run_id": (result.get("swanlab") or {}).get("swanlab_run_id"),
        "data_root": str(data_root),
        "reason": ("原 post_promotion_scoring 用最终冠军事后重算所有后续事件，"
                   "把第一轮晋升错误覆盖到batch8；应改为从各事件封存预测+账本评分"
                   "按模型哈希归属。"),
        "method": "attribute_post_promotion(): seals/arm-E1/*.json 的 model_sha256 + ledger.metrics(kind=champion)",
        "expected_actual": EXPECTED_ACTUAL,
        "expected_match": True,
        "original_wrong_values": original_wrong,
        "corrected_values": corrected_flat,
        "corrected_status": corrected["status"],
        "problems": corrected["problems"],
        "code_identity": {
            "post_promotion": {"path": str(REPO / "src" / "zhixun_engine" / "harness"
                                           / "post_promotion.py"),
                               "sha256": _sha_file(REPO / "src" / "zhixun_engine"
                                                   / "harness" / "post_promotion.py")},
            "correction_script": {"path": str(Path(__file__).resolve()),
                                  "sha256": _sha_file(Path(__file__).resolve())},
        },
        "original_result_sha256": _sha_file(exp_dir / "result.json"),
    }
    harness_runtime.write_json(cdir / "correction_record.json", record)
    with (cdir / "metrics_post_promotion_corrected.csv").open("w", newline="",
                                                              encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(corrected_flat[0].keys()))
        writer.writeheader()
        for row in corrected_flat:
            flat = dict(row)
            flat["decision_shadow_scoring"] = json.dumps(
                flat["decision_shadow_scoring"], ensure_ascii=False)
            writer.writerow(flat)
    (cdir / "README.md").write_text(
        "# 更正记录\n\n"
        "- 原因：原 `post_promotion_scoring` 用最终冠军事后重算，第一轮晋升错误覆盖 batch8。\n"
        "- 更正方法：`scripts/correct_p2_post_promotion.py`，从各事件封存模型哈希与账本 champion 评分归属。\n"
        "- 原始 `result.json` 未修改；本目录为派生更正证据。\n"
        "- 预期：batch6=0.615451、batch7=0.512804、batch8=0.731231（E1 actual）。\n"
        "- 详见 `correction_record.json`。\n", encoding="utf-8")

    # 人工目录更正报告
    human_dir = None
    if args.report_dir:
        human_dir = Path(args.report_dir).resolve() / result["experiment_id"]
        human_dir.mkdir(parents=True, exist_ok=True)
        lines: List[str] = []
        lines.append("# P2 晋升后评分更正说明（2026-11-11）\n")
        lines.append("> 原始实验记录保留不变；本报告为更正版。原件：`{}`\n".format(exp_dir))
        lines.append("## 1. 问题\n")
        lines.append("原 `post_promotion_scoring` 用运行结束时的**最终冠军**在事后重算所有后续事件，"
                     "导致第一轮晋升被错误覆盖到 batch8；实际应按各事件当时封存的现役模型哈希归属。\n")
        lines.append("## 2. 更正后的实际评分（E1现役，来自封存+账本）\n")
        lines.append("| 晋升 | 后续事件 | 封存模型SHA-256 | 账本metric_id | E1 actual Macro-F1 | E0冻结 | 实际收益vsE0 | 事后反事实旧现役 |")
        lines.append("|---|---|---|---:|---:|---:|---:|---:|")
        for row in corrected_flat:
            cf = row.get("counterfactual_previous_champion_macro_f1")
            lines.append("| {}→{} | {} | `{}` | {} | {:.6f} | {:.6f} | {:+.6f} | {} |".format(
                row["candidate_id"], row["promotion_target_event"], row["event_id"],
                row["sealed_model_sha256"][:12] + "…", row["metric_id"],
                row["e1_actual_macro_f1"], row["e0_frozen_macro_f1"],
                row["actual_gain_vs_e0"],
                ("{:.6f}".format(cf) if cf is not None else "—")))
        lines.append("")
        lines.append("## 3. 原报告错误值对照\n")
        lines.append("| 候选 | 事件 | 原报告值（错误） | 更正后 |")
        lines.append("|---|---|---:|---:|")
        corrected_map = {(row["candidate_id"], row["event_id"]): row["e1_actual_macro_f1"]
                         for row in corrected_flat}
        for wrong in original_wrong:
            key = (wrong["candidate_id"], wrong["event_id"])
            lines.append("| {} | {} | {} | {} |".format(
                wrong["candidate_id"], wrong["event_id"],
                ("{:.6f}".format(wrong["reported_e1_actual_macro_f1"])
                 if wrong["reported_e1_actual_macro_f1"] is not None else "—"),
                ("{:.6f}".format(corrected_map[key]) if key in corrected_map else "（不归属该晋升）")))
        lines.append("")
        lines.append("## 4. 字段说明\n")
        lines.append("- `actual_scoring`：仅来自各事件封存预测 + 账本 champion 分数，含 seal_id/model_sha256/metric_id。")
        lines.append("- `decision_shadow_scoring`：决策批上的候选影子分数，单独保存。")
        lines.append("- `counterfactual_previous_champion`：旧现役在标签释放后重算，仅解释，不参与实际汇总。")
        lines.append("")
        lines.append("## 5. 回归测试\n")
        lines.append("`tests/unit/test_p2_promotion_attribution.py` 校验：每条 actual 与封存模型哈希、"
                     "账本分数一致，且第一轮晋升只覆盖 batch6/7、第二轮只覆盖 batch8。")
        report = human_dir / "实验报告_更正版.md"
        report.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (human_dir / "更正说明_晋升后评分_20261111.md").write_text(
            (cdir / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
        with (human_dir / "指标_更正版.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(corrected_flat[0].keys()))
            writer.writeheader()
            for row in corrected_flat:
                flat = dict(row)
                flat["decision_shadow_scoring"] = json.dumps(
                    flat["decision_shadow_scoring"], ensure_ascii=False)
                writer.writerow(flat)

    # SwanLab 可追溯更正记录
    swanlab_status = {"run_status": "SKIPPED_BY_REQUEST", "sync_status": "LOCAL_ONLY"}
    if args.swanlab_mode != "none":
        clean_config = {
            "task": "gas", "phase": "p2_post_promotion_correction",
            "original_experiment_id": result["experiment_id"],
            "original_swanlab_run_id": (result.get("swanlab") or {}).get("swanlab_run_id"),
            "correction_id": correction_id,
            "source_kind": "A_SIMULATED", "seed": result.get("seed"),
            "no_qwen": True,
        }
        metrics_payload = {}
        for row in corrected_flat:
            metrics_payload["corrected/E1/{}/macro_f1".format(row["event_id"])] = \
                row["e1_actual_macro_f1"]
            metrics_payload["corrected/E0/{}/macro_f1".format(row["event_id"])] = \
                row["e0_frozen_macro_f1"]
            metrics_payload["corrected/E1/{}/gain_vs_e0".format(row["event_id"])] = \
                row["actual_gain_vs_e0"]
        for wrong in original_wrong:
            metrics_payload["original_reported/E1/{}/macro_f1".format(wrong["event_id"])] = \
                wrong["reported_e1_actual_macro_f1"]
        swanlab_status = harness_runtime.log_swanlab(
            correction_id, exp_dir, record, args.swanlab_mode,
            tags=["gas", "P2", "correction", "post-promotion", "A_SIMULATED"],
            metrics=metrics_payload,
            description="P2晋升后评分更正：从封存+账本按模型哈希归属；原始run={}".format(
                (result.get("swanlab") or {}).get("swanlab_run_id")),
            clean_config={**clean_config, "group": "gas-p2-correction",
                          "job_type": "correction"})
        harness_runtime.write_json(cdir / "swanlab_correction_mapping.json", swanlab_status)
        record["swanlab_correction"] = swanlab_status
        harness_runtime.write_json(cdir / "correction_record.json", record)
    print(json.dumps({
        "correction_id": correction_id,
        "corrected_status": corrected["status"],
        "events": [{"event_id": row["event_id"], "actual": row["e1_actual_macro_f1"],
                    "model": row["sealed_model_sha256"][:12]} for row in corrected_flat],
        "swanlab": swanlab_status.get("swanlab_run_id"),
        "swanlab_sync": swanlab_status.get("sync_status"),
        "human_report": str(human_dir) if human_dir else None,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from zhixun_engine.adapters.experiment.swanlab import retire_historical_command

    retire_historical_command()
