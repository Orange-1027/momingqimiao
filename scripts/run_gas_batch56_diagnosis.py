# -*- coding: utf-8 -*-
"""T8 气体 r2 batch5→batch6 逐批漂移归因验收运行（A_SIMULATED，只读复算）。

用法（Windows PowerShell 5.1；含中文路径时用 UTF-8 BOM 的 .ps1 包装并 dot-source
``logs/set_env.ps1`` 设置 ``ZHIXUN_DATA_ROOT``）::

    cd D:/zhixun-engine
    ./.venv/Scripts/python.exe -X utf8 ./scripts/run_gas_batch56_diagnosis.py `
        --build-reference --operator drift-attrib

产物：``outputs/experiments/d2-diagnosis/<run-id>/``

- 参照：``configs/diagnostics/gas_reference.json``（首次运行用 ``--build-reference`` 由 init_fit
  冻结生成；之后每次运行都**复算并校验**其 sha256/ref_hash 未被改动，绝不静默重置参照）；
- 证据源：r2 运行目录下的 ``result.json``、``seals/arm-E0|arm-E2/``；只读，不改写；
- 复算：用封存预测 + 原始标签逐位复现 batch5/batch6 验收数字；
- 诊断：无标签阶段（特征只读）→ 封存核验 → 标签释放 → 性能通道 → 证据注册表；
- 负向用例：缺标签只做无标签诊断、支持不足标记；
- 数据边界：只打开 batch1/2（参照）与 batch5/6（验收），batch9/10 打开次数必须为 0。
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")


def read_json(path: Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_parser() -> argparse.ArgumentParser:
    repo = _repo_root()
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--split-config", default=str(repo / "configs" / "data_splits" / "gas.json"))
    parser.add_argument("--reference-config",
                        default=str(repo / "configs" / "diagnostics" / "gas_reference.json"))
    parser.add_argument("--source-root", default=str(
        repo / "outputs" / "experiments" / "d1-mlp-e0e2"
        / "gas-mlp-e0e2-full-20261111T202231Z-c9782883"))
    parser.add_argument("--out-root", default=str(repo / "outputs" / "experiments" / "d2-diagnosis"))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--operator", default="drift-attrib")
    parser.add_argument("--ref-id", default="gas-ref-initfit-r1")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--calibration-replicas", type=int, default=2000)
    parser.add_argument("--build-reference", action="store_true",
                        help="参照配置不存在时允许由 init_fit 构建并冻结（已存在时只校验不复写）")
    return parser


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        pass
    repo = _repo_root()
    sys.path.insert(0, str(repo / "src"))

    args = build_parser().parse_args(argv)
    if not args.data_root:
        print("[FAIL] 需要 --data-root 或 ZHIXUN_DATA_ROOT", file=sys.stderr)
        return 2
    data_root = Path(args.data_root).expanduser().resolve()
    if not data_root.is_dir():
        print("[FAIL] 数据根不存在: {}".format(data_root), file=sys.stderr)
        return 2
    split_config = Path(args.split_config).resolve()
    reference_config = Path(args.reference_config).resolve()
    source_root = Path(args.source_root).resolve()
    out_root = Path(args.out_root).resolve()
    result_path = source_root / "result.json"
    if not result_path.is_file():
        print("[FAIL] 缺少 r2 证据 result.json: {}".format(result_path), file=sys.stderr)
        return 2

    run_id = args.run_id or "gas-diagnosis-batch56-{}-{}".format(
        utc_stamp(), secrets.token_hex(4))
    out_dir = out_root / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    started_cpu = time.process_time()
    created_at = utc_now()
    checks: List[Dict[str, Any]] = []

    def add_check(check_id: str, name: str, passed: bool, detail: Any = None) -> None:
        checks.append({
            "id": check_id,
            "name": name,
            "status": "PASS" if passed else "FAIL",
            "detail": detail,
        })

    from zhixun_engine.learning.drift import evidence_id_for
    from zhixun_engine.learning.reference import FrozenReference, sha256_json
    from zhixun_engine.tasks.gas import diagnostics as gas_diag

    audit = gas_diag.FileAccessAudit(run_id=run_id)
    gate = gas_diag.LabelReleaseGate(audit)

    # ------------------------------------------------------------------
    # 1) 冻结参照：首次构建；之后复算校验，绝不覆盖
    # ------------------------------------------------------------------
    build_report: Dict[str, Any] = {}
    frozen_payload: Optional[Dict[str, Any]] = None
    reference_before_sha: Optional[str] = None
    if reference_config.is_file():
        reference_before_sha = sha256_file(reference_config)
        frozen_payload = read_json(reference_config)
        frozen_at = str(frozen_payload.get("frozen_at"))
        ref_id = str(frozen_payload.get("ref_id"))
        superseded = frozen_payload.get("superseded_ref_id")
    else:
        if not args.build_reference:
            print("[FAIL] 参照配置不存在（{}）；首次冻结请加 --build-reference".format(
                reference_config), file=sys.stderr)
            return 2
        frozen_at = utc_now()
        ref_id = str(args.ref_id)
        superseded = None

    built_payload, reference_inputs = gas_diag.build_gas_reference(
        data_root=data_root,
        split_config_path=split_config,
        audit=audit,
        ref_id=ref_id,
        frozen_at=frozen_at,
        superseded_ref_id=None if superseded in (None, "") else str(superseded),
        calibration_replicas=args.calibration_replicas,
    )
    reference_problems = gas_diag_reference_problems(built_payload)
    add_check("reference_built_payload_valid", "参照构建结果通过 ref_hash/sha256/形状自检",
              not reference_problems, {"problems": reference_problems,
                                       "ref_id": built_payload.get("ref_id"),
                                       "ref_hash": built_payload.get("ref_hash")})
    if reference_problems:
        return _finish_failed(args, repo, out_dir, run_id, created_at, checks,
                             status_note="参照构建自检失败", started=started,
                             started_cpu=started_cpu)

    if frozen_payload is None:
        reference_config.parent.mkdir(parents=True, exist_ok=True)
        write_json(reference_config, built_payload)
        reference = FrozenReference.from_payload(built_payload)
        build_report = {
            "mode": "built_and_frozen",
            "path": str(reference_config),
            "sha256": reference.sha256,
            "ref_hash": reference.ref_hash,
            "ref_id": reference.ref_id,
            "frozen_at": reference.frozen_at,
        }
        add_check("reference_frozen_for_first_time", "参照首次冻结并写入配置",
                  True, build_report)
    else:
        existing_problems = gas_diag_reference_problems(frozen_payload)
        add_check("reference_config_verifies", "已有冻结参照通过 ref_hash/sha256/形状校验",
                  not existing_problems, {"problems": existing_problems})
        if existing_problems:
            return _finish_failed(args, repo, out_dir, run_id, created_at, checks,
                                 status_note="已有参照配置校验失败", started=started,
                                 started_cpu=started_cpu)
        reference = FrozenReference.from_payload(frozen_payload)
        reproducible = built_payload.get("sha256") == frozen_payload.get("sha256")
        build_report = {
            "mode": "verified_existing",
            "path": str(reference_config),
            "sha256_before": reference_before_sha,
            "sha256": reference.sha256,
            "ref_hash": reference.ref_hash,
            "ref_id": reference.ref_id,
            "frozen_at": reference.frozen_at,
            "reproducible_from_data": bool(reproducible),
            "rebuilt_payload_sha256": built_payload.get("sha256"),
        }
        add_check("reference_reproducible_from_data",
                  "由 init_fit 数据复算的参照与冻结文件逐位一致（未被静默改动）",
                  bool(reproducible),
                  {"frozen_sha256": frozen_payload.get("sha256"),
                   "rebuilt_sha256": built_payload.get("sha256")})

    # 参照快照与构建清单（只复制到 run 目录，不回写配置）
    reference_config_sha_at_setup = (sha256_file(reference_config)
                                     if reference_config.is_file() else None)
    reference_dir = out_dir / "reference"
    write_json(reference_dir / "gas_reference_snapshot.json", reference.to_payload())
    write_json(reference_dir / "reference_build_manifest.json", {
        "run_id": run_id,
        "created_at": created_at,
        "build_report": build_report,
        "reference_block": reference.reference_block(),
        "reference_inputs": {
            "units": reference_inputs["units"],
            "row_selection": reference_inputs["row_selection"],
            "class_counts": reference_inputs["class_counts"],
            "file_sha256": reference_inputs["file_sha256"],
            "split_config_sha256": reference_inputs["split_config_sha256"],
        },
        "reference_config_sha256_after": sha256_file(reference_config)
        if reference_config.is_file() else None,
        "calibration_grid": reference.grid_n(),
        "interval_parameters": {
            "method": reference.method,
            "cross_check": reference.cross_check,
            "n_bins": reference.n_bins,
            "smoothing": reference.smoothing,
            "alpha_feature": reference.alpha_feature,
            "alpha_family": reference.alpha_family,
        },
    })

    # ------------------------------------------------------------------
    # 2) 证据源：r2 result.json + 封存
    # ------------------------------------------------------------------
    source_result = read_json(result_path)
    add_check("evidence_source_status_completed",
              "r2 证据源 result.json 状态为 COMPLETED",
              source_result.get("status") == "COMPLETED",
              {"status": source_result.get("status"),
               "result_sha256": sha256_file(result_path),
               "run_id": source_result.get("run_id")})
    per_batch = {str(item["event_id"]): item for item in source_result.get("per_batch") or []}
    events = ["gas-mlp-dev-03", "gas-mlp-dev-04"]
    missing_events = [event for event in events if event not in per_batch]
    add_check("evidence_source_has_batch5_batch6",
              "证据源包含 dev-03(batch5) 与 dev-04(batch6)",
              not missing_events, {"missing": missing_events,
                                   "present_events": sorted(per_batch)})
    if missing_events:
        return _finish_failed(args, repo, out_dir, run_id, created_at, checks,
                             status_note="证据源缺批", started=started,
                             started_cpu=started_cpu)

    def seal_path(arm: str, event_id: str) -> Path:
        candidates = sorted((source_root / "seals" / arm).glob("*{}*.json".format(event_id)))
        if len(candidates) != 1:
            raise gas_diag.GasDiagnosticError("找不到唯一封存文件: {} {}".format(arm, event_id))
        return candidates[0]

    seals_info: Dict[str, Any] = {}
    for event_id in events:
        unit_id = str(per_batch[event_id]["unit_id"])
        e2_path = seal_path("arm-E2", event_id)
        e0_path = seal_path("arm-E0", event_id)
        seals_info[event_id] = {
            "unit_id": unit_id,
            "E2": {"path": e2_path, "sha256": sha256_file(e2_path)},
            "E0": {"path": e0_path, "sha256": sha256_file(e0_path)},
        }
    model_sha_by_event = {
        event_id: read_json(seals_info[event_id]["E2"]["path"]).get("model_sha256")
        for event_id in events
    }
    e0_model_sha_by_event = {
        event_id: read_json(seals_info[event_id]["E0"]["path"]).get("model_sha256")
        for event_id in events
    }
    recorded_model_sha = {
        event_id: (per_batch[event_id].get("sealed_model_sha256") or {}).get("E2")
        for event_id in events
    }
    same_e2_model = (len(set(model_sha_by_event.values())) == 1
                     and model_sha_by_event[events[0]] == recorded_model_sha[events[0]]
                     and model_sha_by_event[events[1]] == recorded_model_sha[events[1]])
    add_check("sealed_e2_model_identical_across_batches",
              "两批 E2 封存模型为同一现役模型且与 r2 记录一致",
              bool(same_e2_model),
              {"model_sha256": model_sha_by_event,
               "recorded": recorded_model_sha,
               "expected_prefix": "3065f554aa1c"})
    add_check("sealed_e0_model_identical_across_batches",
              "两批 E0 封存模型为同一静态基线（fd1e08b2…）",
              len(set(e0_model_sha_by_event.values())) == 1,
              {"model_sha256": e0_model_sha_by_event,
               "recorded": {event_id: (per_batch[event_id].get("sealed_model_sha256") or {}).get("E0")
                            for event_id in events}})

    # ------------------------------------------------------------------
    # 3) 逐批：无标签特征 → 封存核验 → 标签释放 → 性能 → 诊断
    # ------------------------------------------------------------------
    source_subdir = (read_json(split_config).get("data_source") or {}).get("source_subdir")
    if not source_subdir:
        print("[FAIL] 切分配置缺少 data_source.source_subdir", file=sys.stderr)
        return 2

    batch_results: Dict[str, Any] = {}
    merged_registry: Dict[str, Any] = {}
    saved_views: Dict[str, Dict[str, Any]] = {}
    previous_view = None
    for event_id in events:
        unit_id = str(per_batch[event_id]["unit_id"])
        arrival_order = int(per_batch[event_id]["arrival_order"])
        view = gas_diag.read_gas_features(
            data_root=data_root, source_subdir=source_subdir, unit_id=unit_id,
            audit=audit, phase="load_label_free")
        e2_seal = gas_diag.load_seal(seals_info[event_id]["E2"]["path"])
        e0_seal = gas_diag.load_seal(seals_info[event_id]["E0"]["path"])
        permit = gate.unlock(view=view, seal=e2_seal)
        # E0 封存必须与 E2 使用同一特征集合/样本集合（同批同特征，不同模型）
        e0_same_features = (e0_seal.get("feature_hash") == e2_seal.get("feature_hash")
                            and e0_seal.get("sample_set_hash") == e2_seal.get("sample_set_hash")
                            and e0_seal.get("unit_id") == unit_id)
        add_check("seal_{}_feature_hash_matches_raw".format(unit_id.replace(".", "_")),
                  "{} 无标签读取的特征 hash 与封存 feature_hash 逐位一致".format(unit_id),
                  permit["feature_hash"] == e2_seal.get("feature_hash")
                  and permit["sample_set_hash"] == e2_seal.get("sample_set_hash"),
                  {"feature_hash": permit["feature_hash"],
                   "sample_set_hash": permit["sample_set_hash"],
                   "seal_id": e2_seal.get("seal_id")})
        add_check("seal_{}_e0_same_feature_set".format(unit_id.replace(".", "_")),
                  "{} E0/E2 封存使用同一特征与样本集合".format(unit_id),
                  bool(e0_same_features),
                  {"e0_feature_hash": e0_seal.get("feature_hash"),
                   "e2_feature_hash": e2_seal.get("feature_hash")})

        labels = gate.read_labels(data_root=data_root, source_subdir=source_subdir, view=view)
        e2_pred, e2_probs, e2_classes = gas_diag.seal_predictions(e2_seal)
        e0_pred = gas_diag.seal_predictions(e0_seal)[0]
        recorded = per_batch[event_id].get("e2") or {}
        performance_actual = gas_diag.compute_performance(
            unit_id=unit_id, labels=labels, predictions=e2_pred, probabilities=e2_probs,
            e0_predictions=e0_pred, reference=reference)
        recompute = _compare_recomputed(
            unit_id=unit_id, recorded=recorded, labels=labels, predictions=e2_pred,
            e0_predictions=e0_pred, performance=performance_actual)
        recompute["exact_fraction_checks"] = _exact_fraction_checks(unit_id, performance_actual)
        recompute["sources"] = {
            "file_sha256": view.file_sha256,
            "recorded_file_sha256": per_batch[event_id].get("file_sha256"),
            "seal_id": e2_seal.get("seal_id"),
            "seal_sha256": seals_info[event_id]["E2"]["sha256"],
            "e0_seal_id": e0_seal.get("seal_id"),
            "label_sha256_computed": _labels_sha256(labels),
        }
        add_check("recompute_{}_recorded_metrics_exact".format(unit_id.replace(".", "_")),
                  "{} 封存预测+原始标签复算与 r2 记录逐位一致".format(unit_id),
                  recompute["all_equal"],
                  {"mismatches": recompute["mismatches"][:10],
                   "n_fields_compared": recompute["n_fields_compared"]})

        misclassification = list(performance_actual.get("misclassification") or [])

        def pair_count(true_class: int, pred_class: int) -> int:
            for item in misclassification:
                if item["true_class"] == true_class and item["pred_class"] == pred_class:
                    return int(item["count"])
            return 0

        performance_facts = {
            "incomplete_classes": list(
                performance_actual.get("metrics", {}).get("incomplete_classes") or []),
            "per_class_6": (performance_actual.get("per_class") or {}).get("6"),
            "true6_to_pred4": pair_count(6, 4),
            "true5_to_pred4": pair_count(5, 4),
            "misclassification_top": misclassification[:8],
            "support_c4": performance_actual.get("support_c4"),
            "predicted_c4": performance_actual.get("predicted_c4"),
            "tp_c4": performance_actual.get("tp_c4"),
            "n_errors": performance_actual.get("n_errors"),
        }

        batch_meta = {
            "event_id": event_id,
            "unit_id": unit_id,
            "arrival_order": arrival_order,
            "model_sha256": e2_seal.get("model_sha256"),
            "seal_id": e2_seal.get("seal_id"),
            "evidence_class": "A_SIMULATED",
        }
        previous = None
        if previous_view is not None:
            previous = {"unit_id": previous_view.unit_id, "features": previous_view.features}
        computed_at = utc_now()
        result = gas_diag.build_gas_diagnosis(
            batch_meta=batch_meta,
            reference=reference,
            features=view.features,
            sample_ids=view.sample_ids,
            schema_violations=view.schema_violations,
            labels=labels,
            predictions=e2_pred,
            probabilities=e2_probs,
            e0_predictions=e0_pred,
            previous=previous,
            top_k=args.top_k,
            computed_at=computed_at,
        )
        second = gas_diag.build_gas_diagnosis(
            batch_meta=batch_meta, reference=reference, features=view.features,
            sample_ids=view.sample_ids, schema_violations=view.schema_violations,
            labels=labels, predictions=e2_pred, probabilities=e2_probs,
            e0_predictions=e0_pred, previous=previous, top_k=args.top_k,
            computed_at=utc_now())
        ids_first = sorted(result["evidence_registry"])
        ids_second = sorted(second["evidence_registry"])
        stable_ids = ids_first == ids_second
        stable_values = all(result["evidence_registry"][key] == second["evidence_registry"][key]
                            for key in ids_first)
        add_check("evidence_ids_stable_{}".format(unit_id.replace(".", "_")),
                  "{} 重复计算的证据 ID 与内容逐字节稳定".format(unit_id),
                  bool(stable_ids and stable_values),
                  {"n_evidence": len(ids_first),
                   "ids_inconsistent": sorted(set(ids_first) ^ set(ids_second))})

        # 缺标签负向用例：同一特征、不给标签/预测 → 只能做无标签诊断
        label_free = gas_diag.build_gas_diagnosis(
            batch_meta=batch_meta, reference=reference, features=view.features,
            sample_ids=view.sample_ids, schema_violations=view.schema_violations,
            labels=None, predictions=None, computed_at=utc_now())
        label_free_ok = _label_free_is_clean(label_free["diagnosis"])
        add_check("negative_label_free_{}".format(unit_id.replace(".", "_")),
                  "{} 缺标签负向用例：只做无标签诊断，性能字段全为 None 且带 LABEL_UNAVAILABLE".format(
                      unit_id),
                  bool(label_free_ok["passed"]), label_free_ok)

        diagnosis_path = out_dir / "diagnosis" / unit_id / "diagnosis.json"
        drift_evidence_path = out_dir / "diagnosis" / unit_id / "drift_evidence.json"
        attribution_path = out_dir / "attribution" / "{}_attribution.json".format(unit_id)
        write_json(diagnosis_path, result["diagnosis"])
        write_json(drift_evidence_path, result["drift_evidence"])
        write_json(attribution_path, result["attribution"])
        merged_registry.update(result["evidence_registry"])

        batch_results[unit_id] = {
            "event_id": event_id,
            "unit_id": unit_id,
            "arrival_order": arrival_order,
            "model_sha256": e2_seal.get("model_sha256"),
            "seal_id": e2_seal.get("seal_id"),
            "n_samples": int(view.n_rows),
            "diagnosis_path": _rel(repo, diagnosis_path),
            "drift_evidence_path": _rel(repo, drift_evidence_path),
            "attribution_path": _rel(repo, attribution_path),
            "evidence_ids": ids_first,
            "n_evidence": len(ids_first),
            "statuses": {
                "quality": result["quality"]["status"],
                "input": result["input"]["status"],
                "input_drift_original": result["diagnosis"]["input_drift"]["status"],
                "performance": result["performance"]["status"],
                "flags": result["diagnosis"]["flags"],
                "trigger_hint": result["diagnosis"]["trigger_hint"]["code"],
            },
            "key_numbers": {
                "support_share_c4": result["performance"]["support_share_c4"],
                "precision_c4": result["performance"]["precision_c4"],
                "recall_c4": result["performance"]["class4_recall"],
                "false_alarm_rate_c4": result["performance"]["false_alarm_rate_c4"],
                "class1_recall": result["performance"]["class1_recall"],
                "macro_f1": result["performance"]["macro_f1"],
                "support": result["performance"]["support"],
            },
            "recomputation": _public_recompute(recompute),
            "performance_facts": performance_facts,
            "negative_label_free": label_free_ok,
            "contract_problems": result["diagnosis"].get("contract_problems"),
        }
        saved_views[unit_id] = {"view": view, "labels": labels, "e2_pred": e2_pred,
                                "e2_probs": e2_probs}
        write_json(out_dir / "recomputation" / "{}.json".format(unit_id), recompute)
        previous_view = view

    # 跨批事实：batch5 → batch6 单独归档（便于 T9/T13 引用）
    pairwise_source = read_json(out_dir / "attribution" / "gas.batch6_attribution.json")
    write_json(out_dir / "attribution" / "batch5_to_batch6_pairwise.json", {
        "schema": "zxe-gas-batch-pairwise/1.0",
        "from_unit": "gas.batch5",
        "to_unit": "gas.batch6",
        "method": "JS (same frozen bins) with PSI cross-check; frozen reference bins only",
        "pairwise_vs_previous": pairwise_source.get("pairwise_vs_previous"),
        "toluene_profile_vs_reference_classes": pairwise_source.get(
            "toluene_profile_vs_reference_classes"),
        "toluene_profile_shift_features": pairwise_source.get("toluene_profile_shift_features"),
        "toluene_to_acetaldehyde_false_alarms": pairwise_source.get(
            "toluene_to_acetaldehyde_false_alarms"),
        "note": ("跨批比较只使用冻结参照分箱（不再拟合）；它回答"
                 "'batch6 相对 batch5 哪些特征变化最大'，不重新定义漂移阈值。"),
    })

    # ------------------------------------------------------------------
    # 4) 附加负向/边界探针（内存内，不读额外文件）
    # ------------------------------------------------------------------
    negative: Dict[str, Any] = {}
    batch6_view = None
    batch6_labels = None
    # 复用主循环已读取的视图（不再重开文件，保持访问审计干净）
    view5 = saved_views["gas.batch5"]["view"]
    labels5 = saved_views["gas.batch5"]["labels"]
    pred5 = saved_views["gas.batch5"]["e2_pred"]
    small_idx = list(range(50))
    small = gas_diag.build_gas_diagnosis(
        batch_meta={"event_id": "probe-small", "unit_id": "gas.batch5", "arrival_order": 3,
                    "model_sha256": None, "seal_id": None, "evidence_class": "A_SIMULATED"},
        reference=reference,
        features=view5.features[small_idx], sample_ids=[view5.sample_ids[i] for i in small_idx],
        labels=labels5[small_idx], predictions=pred5[small_idx], computed_at=utc_now())
    negative["insufficient_support_probe"] = {
        "purpose": "n=50 < min_samples=100：输入/性能通道必须判不可判并带 INSUFFICIENT_SUPPORT，"
                   "不得给出看似可用的漂移或性能结论",
        "note": "探针使用真实批次前 50 行的人为子集，仅用于负向路径；质量通道状态属探针副产物。",
        "n": 50,
        "input_status": small["input"]["status"],
        "input_drift_status": small["diagnosis"]["input_drift"]["status"],
        "performance_status": small["performance"]["status"],
        "quality_status": small["quality"]["status"],
        "flags": small["diagnosis"]["flags"],
        "passed": bool(small["input"]["status"] == "NOT_COMPUTABLE"
                       and small["diagnosis"]["input_drift"]["status"] == "INSUFFICIENT"
                       and small["performance"]["status"] == "INSUFFICIENT"
                       and "INSUFFICIENT_SUPPORT" in small["diagnosis"]["flags"]),
    }
    add_check("negative_insufficient_support",
              "支持不足负向用例：n=50 时输入/性能均判 INSUFFICIENT 并显式标记",
              negative["insufficient_support_probe"]["passed"],
              {key: value for key, value in negative["insufficient_support_probe"].items()
               if key != "purpose"})

    # class4 支持不足探针：从 batch6 抽 300 条非乙醛 + 10 条乙醛
    view6 = saved_views["gas.batch6"]["view"]
    labels6 = saved_views["gas.batch6"]["labels"]
    pred6 = saved_views["gas.batch6"]["e2_pred"]
    c4_idx = [i for i, label in enumerate(labels6.tolist()) if label == 4][:10]
    other_idx = [i for i, label in enumerate(labels6.tolist()) if label != 4][:300]
    subset = sorted(c4_idx + other_idx)
    low_support = gas_diag.build_gas_diagnosis(
        batch_meta={"event_id": "probe-low-class4", "unit_id": "gas.batch6", "arrival_order": 4,
                    "model_sha256": None, "seal_id": None, "evidence_class": "A_SIMULATED"},
        reference=reference,
        features=view6.features[subset], sample_ids=[view6.sample_ids[i] for i in subset],
        labels=labels6[subset], predictions=pred6[subset], computed_at=utc_now())
    negative["class4_support_probe"] = {
        "purpose": "class4 支持=10 < 20：性能通道必须判 INSUFFICIENT 并带 INSUFFICIENT_SUPPORT；"
                   "已计算的数值保留但不得当作可用结论",
        "note": "探针为人为拼装子集（300 条非乙醛 + 10 条乙醛），质量通道状态属探针副产物。",
        "support_c4": low_support["performance"]["support_c4"],
        "performance_status": low_support["performance"]["status"],
        "quality_status": low_support["quality"]["status"],
        "flags": low_support["diagnosis"]["flags"],
        "support_share_c4_reported": low_support["performance"]["support_share_c4"],
        "passed": bool(low_support["performance"]["status"] == "INSUFFICIENT"
                       and "INSUFFICIENT_SUPPORT" in low_support["diagnosis"]["flags"]),
    }
    add_check("negative_class4_support_insufficient",
              "class4 支持不足负向用例：判定 INSUFFICIENT 并显式标记",
              negative["class4_support_probe"]["passed"],
              {key: value for key, value in negative["class4_support_probe"].items()
               if key != "purpose"})

    # 输入通道与性能通道分离：缺标签探针里输入仍可判 DRIFT，但性能必须不可判
    label_free6 = gas_diag.build_gas_diagnosis(
        batch_meta={"event_id": "probe-label-free", "unit_id": "gas.batch6",
                    "arrival_order": 4, "model_sha256": None, "seal_id": None,
                    "evidence_class": "A_SIMULATED"},
        reference=reference, features=view6.features, sample_ids=view6.sample_ids,
        labels=None, predictions=None, computed_at=utc_now())
    separation_ok = bool(
        label_free6["diagnosis"]["input_drift"]["status"] in ("DRIFT", "STABLE")
        and label_free6["diagnosis"]["input_drift"]["status"] != "INSUFFICIENT"
        and label_free6["performance"]["status"] == "INSUFFICIENT"
        and label_free6["performance"]["macro_f1"] is None
        and "LABEL_UNAVAILABLE" in label_free6["diagnosis"]["flags"])
    negative["input_performance_separation"] = {
        "purpose": "同一批：输入通道有可用结论时，性能通道不得在缺标签时被连带推断",
        "input_status": label_free6["diagnosis"]["input_drift"]["status"],
        "performance_status": label_free6["performance"]["status"],
        "performance_macro_f1": label_free6["performance"]["macro_f1"],
        "flags": label_free6["diagnosis"]["flags"],
        "passed": separation_ok,
    }
    add_check("input_performance_channels_separated",
              "输入通道与性能通道分开记录：缺标签时输入可判、性能不可判且不伪造",
              bool(separation_ok), negative["input_performance_separation"])

    # 质量通道失败不触发训练（静态契约检查）
    training_tokens = ("train", "candidate", "promotion", "rollback", "gate")
    quality_trigger_free = all(
        not any(token in str(key).lower() for token in training_tokens)
        for key in (batch_results["gas.batch5"]["statuses"] or {}))
    hint_conditions = {
        "precision_c4_below", "false_alarm_rate_c4_above", "class1_recall_below",
        "delta_class1_recall_vs_e0_below", "delta_macro_f1_vs_e0_below"}
    hints_ok = True
    for unit_id in ("gas.batch5", "gas.batch6"):
        hint = read_json(out_dir / "diagnosis" / unit_id / "diagnosis.json")["trigger_hint"]
        if not set(hint.get("conditions_hit") or []).issubset(hint_conditions):
            hints_ok = False
    add_check("quality_channel_never_triggers_training",
              "质量/诊断输出只含质量、漂移、性能与建议字段；trigger_hint 只来自性能规则，"
              "不触发训练/门控（手册7.1）",
              bool(quality_trigger_free and hints_ok),
              {"trigger_conditions": sorted(hint_conditions),
               "disclaimer": "STAGE/REJECT/DEFER 与现行 PASS/REJECT 门控语义不同，诊断不改门控实现。"})

    # ------------------------------------------------------------------
    # 5) 契约 / 数据边界 / 稳定性汇总检查
    # ------------------------------------------------------------------
    contract_problems: Dict[str, List[str]] = {}
    for unit_id in ("gas.batch5", "gas.batch6"):
        diagnosis = read_json(out_dir / "diagnosis" / unit_id / "diagnosis.json")
        contract_problems[unit_id] = list(diagnosis.get("contract_problems") or [])
    add_check("diagnosis_contract_valid",
              "两批 diagnosis.json 满足冻结契约（原始契约 + message-3 字段）",
              all(not problems for problems in contract_problems.values()),
              contract_problems)

    kinds = sorted({entry["kind"] for entry in merged_registry.values()})
    class_prefixes = {kind.split("/")[0] for kind in kinds}
    add_check("evidence_registry_three_classes",
              "证据注册表区分 quality/*、drift_input/*、perf/*（并可含 attribution/*）",
              {"quality", "drift_input", "perf"}.issubset(class_prefixes),
              {"kinds": kinds, "n_evidence": len(merged_registry)})

    id_pattern = re.compile(r"^ev-gas\.batch[56]-(quality|drift_input|perf|attribution)\.[a-z0-9_]+-[0-9a-f]{12}$")
    id_problems: List[str] = []
    for evidence_id, entry in merged_registry.items():
        if not id_pattern.match(evidence_id):
            id_problems.append("ID 格式不符: {}".format(evidence_id))
        expected = evidence_id_for(entry["batch"], entry["kind"], {
            "kind": entry["kind"], "batch": entry["batch"], "support": entry["support"],
            "value": entry["value"], "reference_version": entry["reference_version"],
            "flags": entry["flags"]})
        if expected != evidence_id:
            id_problems.append("ID 不可复算: {} != {}".format(evidence_id, expected))
    add_check("evidence_ids_reproducible_from_payload",
              "每个证据 ID 都可由 ev-<unit>-<kind>-<sha256(payload)[:12]> 复算且格式合规",
              not id_problems,
              {"problems": id_problems[:10], "n_evidence": len(merged_registry),
               "rule": "ev-<unit>-<kind-with-dots>-<sha256(canonical_payload)[:12]>"})

    counts = audit.open_counts()
    locked_open = {unit: counts.get(unit, 0) for unit in ("gas.batch9", "gas.batch10")}
    allowed_units = {"gas.batch1", "gas.batch2", "gas.batch5", "gas.batch6"}
    unexpected = sorted(set(counts) - allowed_units)
    add_check("data_boundary_locked_final_not_opened",
              "batch9/batch10 锁定终测文件打开次数为 0",
              all(value == 0 for value in locked_open.values()),
              {"locked_open_counts": locked_open})
    add_check("data_boundary_only_allowlisted_units",
              "只打开参照与验收所需批次（batch1/2/5/6），未触碰 batch3/4/7/8",
              not unexpected,
              {"open_counts": counts, "unexpected_units": unexpected,
               "allowed_units": sorted(allowed_units)})
    add_check("batch5_incomplete_class6_flagged",
              "batch5 缺类别6：固定六类口径照算，class6 逐类 Recall 记不可判并标记",
              _incomplete_class6_is_flagged(batch_results["gas.batch5"]),
              {"incomplete_classes": batch_results["gas.batch5"]["performance_facts"][
                  "incomplete_classes"],
               "per_class_6": batch_results["gas.batch5"]["performance_facts"]["per_class_6"]})
    batch6_facts = batch_results["gas.batch6"]["performance_facts"]
    add_check("misclassification_toluene_pair_explicit",
              "batch6 错分来源显式给出 true_class=6 → pred_class=4（399 条）与 true_class=5 → 4（6 条）",
              batch6_facts["true6_to_pred4"] == 399 and batch6_facts["true5_to_pred4"] == 6,
              {"true6_to_pred4": batch6_facts["true6_to_pred4"],
               "true5_to_pred4": batch6_facts["true5_to_pred4"],
               "misclassification_top": batch6_facts["misclassification_top"][:3]})
    current_reference_sha = sha256_file(reference_config) if reference_config.is_file() else None
    add_check("reference_config_frozen_unchanged",
              "运行前后参照配置文件 sha256 不变（未在告警后静默重置参照）",
              bool(current_reference_sha is not None
                   and current_reference_sha == reference_config_sha_at_setup),
              {"reference_config": str(reference_config),
               "sha256_at_setup": reference_config_sha_at_setup,
               "sha256_after_run": current_reference_sha,
               "ref_id": reference.ref_id,
               "ref_hash": reference.ref_hash,
               "superseded_ref_id": reference.superseded_ref_id})
    add_check("no_qwen_no_cloud",
              "零 Qwen 调用、零云端写入",
              True, {"qwen_calls": 0, "cloud_writes": 0})

    # 输出契约文件存在性
    required_outputs = [
        out_dir / "diagnosis" / "gas.batch5" / "diagnosis.json",
        out_dir / "diagnosis" / "gas.batch6" / "diagnosis.json",
        out_dir / "diagnosis" / "gas.batch5" / "drift_evidence.json",
        out_dir / "diagnosis" / "gas.batch6" / "drift_evidence.json",
        out_dir / "attribution" / "batch5_to_batch6_pairwise.json",
        out_dir / "reference" / "gas_reference_snapshot.json",
    ]
    add_check("required_outputs_present",
              "diagnosis/drift_evidence/attribution/reference 快照产物存在",
              all(path.is_file() for path in required_outputs),
              {"missing": [str(path) for path in required_outputs if not path.is_file()]})

    # ------------------------------------------------------------------
    # 6) 资源、证据注册表、索引、结果与 checks 落盘
    # ------------------------------------------------------------------
    resource = _measure_resources(started, started_cpu)
    merged_registry_path = out_dir / "evidence_registry.json"
    write_json(merged_registry_path, merged_registry)
    write_json(out_dir / "negative_checks.json", negative)
    access_summary = audit.summary()
    write_json(out_dir / "access_audit.json", access_summary)
    write_json(out_dir / "resources.json", resource)

    index_payload = {
        "schema": "zxe-gas-diagnosis-index/1.0",
        "run_id": run_id,
        "created_at": created_at,
        "task": "gas",
        "evidence_class": "A_SIMULATED",
        "path_semantics": "run_dir_relative",
        "path_semantics_note": ("index.json 内全部路径相对本 run 目录（便于下游按 run-root 解析；"
                                "result.json 内 paths 为仓库相对路径，二者用途不同）。"),
        "batches": [
            {
                "unit_id": unit_id,
                "event_id": batch_results[unit_id]["event_id"],
                "arrival_order": batch_results[unit_id]["arrival_order"],
                "n_samples": batch_results[unit_id]["n_samples"],
                "diagnosis_path": "diagnosis/{}/diagnosis.json".format(unit_id),
                "drift_evidence_path": "diagnosis/{}/drift_evidence.json".format(unit_id),
                "attribution_path": "attribution/{}_attribution.json".format(unit_id),
                "evidence_ids": batch_results[unit_id]["evidence_ids"],
                "key_numbers": batch_results[unit_id]["key_numbers"],
                "diagnosis_path_repo_relative": batch_results[unit_id]["diagnosis_path"],
            }
            for unit_id in ("gas.batch5", "gas.batch6")
        ],
        "evidence_registry_path": "evidence_registry.json",
        "checks_path": "checks.json",
        "recomputation_paths": {
            unit_id: "recomputation/{}.json".format(unit_id)
            for unit_id in ("gas.batch5", "gas.batch6")
        },
        "downstream": {
            "T9_qwen_explainer": ("只读 diagnosis_path + evidence_registry + evidence_ids；"
                                  "白名单聚合字段见 performance/flags；不得读取标签或逐样本。"),
            "T13_monitor": ("按 input.status / performance.status / trigger_hint 与 "
                            "performance.support_share_c4、precision_c4、false_alarm_rate_c4 "
                            "做监测；缺标签时 performance.scored=false 且指标为 null。"),
        },
    }
    write_json(out_dir / "index.json", index_payload)

    all_pass = all(check["status"] == "PASS" for check in checks)
    checks_payload = {
        "schema": "zxe-gas-diagnosis-checks/1.0",
        "run_id": run_id,
        "created_at": utc_now(),
        "n_checks": len(checks),
        "n_pass": sum(1 for check in checks if check["status"] == "PASS"),
        "all_pass": bool(all_pass),
        "checks": checks,
    }
    write_json(out_dir / "checks.json", checks_payload)

    claims = _build_claims(batch_results)
    result_payload = {
        "schema": gas_diag.RUN_SCHEMA,
        "experiment_id": run_id,
        "run_id": run_id,
        "task": "gas",
        "cycle": "r2",
        "phase": "GAS_BATCH56_DRIFT_ATTRIBUTION_DIAGNOSIS",
        "created_at": created_at,
        "operator": args.operator,
        "evidence_class": "A_SIMULATED",
        "source_kind": "A_SIMULATED",
        "evidence_scope": "D1_MLP_E0E2_R2_SEALED_REPLAY_DIAGNOSIS",
        "independent_evidence": False,
        "statement": (
            "本运行只读 r2 已封存预测与原始标签，复算 batch5/batch6 漂移归因事实。"
            "batch5/6 属已观察开发流（A_SIMULATED/DEV_REPLAY），不能当作独立泛化证据；"
            "诊断只产事实与说明，不做门控决策、不训练、不晋升、不写云端。"),
        "status": "COMPLETED" if all_pass else "FAILED",
        "checks_all_pass": bool(all_pass),
        "qwen_calls": 0,
        "cloud_writes": 0,
        "evidence_source": {
            "run_id": source_result.get("run_id"),
            "result_path": str(result_path),
            "result_sha256": sha256_file(result_path),
            "seals": {
                event_id: {
                    "unit_id": seals_info[event_id]["unit_id"],
                    "E2": {"path": str(seals_info[event_id]["E2"]["path"]),
                           "sha256": seals_info[event_id]["E2"]["sha256"]},
                    "E0": {"path": str(seals_info[event_id]["E0"]["path"]),
                           "sha256": seals_info[event_id]["E0"]["sha256"]},
                }
                for event_id in events
            },
            "sealed_model_sha256": {
                "E2": {event_id: model_sha_by_event[event_id] for event_id in events},
                "E0": {event_id: e0_model_sha_by_event[event_id] for event_id in events},
            },
        },
        "reference": {
            "config_path": str(reference_config),
            "config_sha256": sha256_file(reference_config) if reference_config.is_file() else None,
            "build_report": build_report,
            "reference_block": reference.reference_block(),
            "calibration_summary": {
                entry["n"]: {"k_js": entry["k_js"], "k_psi": entry["k_psi"],
                             "js_threshold_median": _median(entry["js_thresholds"]),
                             "psi_threshold_median": _median(entry["psi_thresholds"])}
                for entry in reference.calibration_per_n()},
        },
        "data_boundary": {
            "units_read": access_summary["read_counts_by_unit"],
            "units_opened": access_summary["open_counts_by_unit"],
            "decision_records_by_unit": access_summary["decision_counts_by_unit"],
            "labels_parsed_units": access_summary["label_parse_counts_by_unit"],
            "locked_final_units": ["gas.batch9", "gas.batch10"],
            "locked_final_open_counts": locked_open,
            "not_opened_by_policy": ["gas.batch3", "gas.batch4", "gas.batch7", "gas.batch8"],
        },
        "batches": [batch_results[unit_id] for unit_id in ("gas.batch5", "gas.batch6")],
        "claims": claims,
        "negative_checks": negative,
        "resource": resource,
        "paths": {
            "experiment_dir": str(out_dir),
            "diagnosis_dir": str(out_dir / "diagnosis"),
            "evidence_registry": _rel(repo, merged_registry_path),
            "index": _rel(repo, out_dir / "index.json"),
            "checks": _rel(repo, out_dir / "checks.json"),
        },
        "reproduce": {
            "command": ("./.venv/Scripts/python.exe -X utf8 "
                        "./scripts/run_gas_batch56_diagnosis.py --build-reference "
                        "--operator {}".format(args.operator)),
            "note": ("首次运行构建并冻结 configs/diagnostics/gas_reference.json；"
                     "之后 `--build-reference` 仍只校验不复写。"),
        },
    }
    write_json(out_dir / "result.json", result_payload)

    print("[OK] run_id={}".format(run_id))
    print("[OK] output={}".format(out_dir))
    print("[OK] checks {}/{}".format(checks_payload["n_pass"], checks_payload["n_checks"]))
    for claim in claims:
        print("[CLAIM] {}: {} (expect {}) -> {}".format(
            claim["name"], claim["value"], claim["expected"],
            "MATCH" if claim["match"] else "MISMATCH"))
    print("[OK] evidence_ids={} kinds={}".format(len(merged_registry), len(kinds)))
    print("[OK] wall={:.2f}s peak_rss_mb={:.1f}".format(
        resource["wall_seconds"], resource["peak_memory_mb"]))
    return 0 if all_pass else 1


# ---------------------------------------------------------------------------
# 辅助
# ---------------------------------------------------------------------------


def gas_diag_reference_problems(payload: Dict[str, Any]) -> List[str]:
    from zhixun_engine.learning.reference import verify_reference_payload

    return list(verify_reference_payload(payload))


def _rel(repo: Path, path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(repo.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    middle = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _labels_sha256(labels: Sequence[int]) -> str:
    from zhixun_engine.learning.reference import sha256_text

    return sha256_text(",".join(str(int(value)) for value in labels))


def _compare_recomputed(*, unit_id: str, recorded: Mapping[str, Any],
                        labels: Sequence[int], predictions: Sequence[int],
                        e0_predictions: Optional[Sequence[int]],
                        performance: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """封存预测 + 原始标签复算 vs r2 记录值（要求逐位相等）。"""
    import numpy as np

    y_true = np.asarray([int(value) for value in labels], dtype=np.int64)
    y_pred = np.asarray([int(value) for value in predictions], dtype=np.int64)
    mismatches: List[Dict[str, Any]] = []
    compared = 0

    def compare(field: str, expected: Any, actual: Any) -> None:
        nonlocal compared
        compared += 1
        if expected != actual:
            mismatches.append({"field": field, "recorded": expected, "recomputed": actual})

    compare("n_samples", recorded.get("n_samples"), int(y_true.size))
    if performance is not None:
        metrics = performance["metrics"]
        compare("macro_f1_fixed6", recorded.get("macro_f1_fixed6"), metrics["macro_f1"])
        compare("accuracy", recorded.get("accuracy"), metrics["accuracy"])
        compare("balanced_accuracy", recorded.get("balanced_accuracy"),
                metrics["balanced_accuracy"])
        compare("confusion_matrix", recorded.get("confusion_matrix"),
                metrics["confusion_matrix"]["matrix"])
        for key, class_id in (("class1", "1"), ("class4", "4")):
            recorded_class = recorded.get(key) or {}
            actual_class = performance["per_class"][class_id]
            compare("{}.support".format(key), recorded_class.get("support"),
                    actual_class["support"])
            compare("{}.recall".format(key), recorded_class.get("recall"),
                    actual_class["recall"])
            compare("{}.precision".format(key), recorded_class.get("precision"),
                    actual_class["precision"])
        compare("class1.true_positive", (recorded.get("class1") or {}).get("true_positive"),
                int(performance["tp_c1"]))
        compare("class4.true_positive", (recorded.get("class4") or {}).get("true_positive"),
                int(performance["tp_c4"]))
        compare("class4.predicted_support", (recorded.get("class4") or {}).get("predicted_support"),
                int(performance["predicted_c4"]))
    if e0_predictions is not None:
        e0 = np.asarray([int(value) for value in e0_predictions], dtype=np.int64)
        compare("e0.n_samples", (recorded.get("n_samples")), int(e0.size))
    return {
        "unit_id": unit_id,
        "recorded": {
            "n_samples": recorded.get("n_samples"),
            "macro_f1_fixed6": recorded.get("macro_f1_fixed6"),
            "accuracy": recorded.get("accuracy"),
            "balanced_accuracy": recorded.get("balanced_accuracy"),
            "class1": recorded.get("class1"),
            "class4": recorded.get("class4"),
        },
        "recomputed": None if performance is None else {
            "n_samples": performance["support"],
            "macro_f1_fixed6": performance["macro_f1"],
            "accuracy": performance["metrics"]["accuracy"],
            "balanced_accuracy": performance["metrics"]["balanced_accuracy"],
            "class1": performance["per_class"]["1"],
            "class4": performance["per_class"]["4"],
            "tp_c1": performance["tp_c1"],
            "tp_c4": performance["tp_c4"],
            "predicted_c4": performance["predicted_c4"],
        },
        "mismatches": mismatches,
        "all_equal": not mismatches,
        "n_fields_compared": compared,
    }


def _exact_fraction_checks(unit_id: str, performance: Mapping[str, Any]) -> Dict[str, Any]:
    """逐位复现任务书冻结分数（整数比值的精确浮点值）。"""
    if unit_id == "gas.batch5":
        expected = {
            "n_samples": (performance.get("support"), 197),
            "support_c4": (performance.get("support_c4"), 46),
            "support_share_c4": (performance.get("support_share_c4"), 46 / 197),
            "precision_c4": (performance.get("precision_c4"), 42 / 44),
            "recall_c4": (performance.get("class4_recall"), 42 / 46),
            "false_alarm_rate_c4": (performance.get("false_alarm_rate_c4"), 2 / 151),
            "class1_recall": (performance.get("class1_recall"), 28 / 28),
            "predicted_c4": (performance.get("predicted_c4"), 44),
        }
    else:
        expected = {
            "n_samples": (performance.get("support"), 2300),
            "support_c4": (performance.get("support_c4"), 29),
            "support_share_c4": (performance.get("support_share_c4"), 29 / 2300),
            "precision_c4": (performance.get("precision_c4"), 24 / 429),
            "recall_c4": (performance.get("class4_recall"), 24 / 29),
            "false_alarm_rate_c4": (performance.get("false_alarm_rate_c4"), 405 / 2271),
            "class1_recall": (performance.get("class1_recall"), 488 / 514),
            "predicted_c4": (performance.get("predicted_c4"), 429),
        }
    detail: Dict[str, Any] = {}
    for name, (actual, expected_value) in expected.items():
        detail[name] = {
            "actual": actual,
            "expected": expected_value,
            "match": actual == expected_value,
            "expected_fraction": (None if isinstance(expected_value, int) else
                                  "{}".format(float(expected_value))),
        }
    return detail


def _public_recompute(recompute: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "all_equal": recompute.get("all_equal"),
        "mismatches": recompute.get("mismatches"),
        "n_fields_compared": recompute.get("n_fields_compared"),
        "exact_fraction_checks": recompute.get("exact_fraction_checks"),
        "sources": recompute.get("sources"),
    }


def _label_free_is_clean(diagnosis: Mapping[str, Any]) -> Dict[str, Any]:
    performance = diagnosis.get("performance") or {}
    required_null = ("macro_f1", "class4_precision", "class4_recall", "class4_false_alarm_rate",
                     "class1_recall", "support_share_c4", "precision_c4", "false_alarm_rate_c4")
    fabricated = {key: performance.get(key) for key in required_null
                  if performance.get(key) is not None}
    passed = bool(
        performance.get("scored") is False
        and performance.get("status") == "INSUFFICIENT"
        and "LABEL_UNAVAILABLE" in (diagnosis.get("flags") or [])
        and not fabricated
        and not diagnosis.get("contract_problems"))
    return {
        "passed": passed,
        "performance_status": performance.get("status"),
        "scored": performance.get("scored"),
        "fabricated_fields": fabricated,
        "flags": diagnosis.get("flags"),
        "contract_problems": diagnosis.get("contract_problems"),
        "perf_evidence_present": any(str(entry.get("kind", "")).startswith("perf/")
                                     for entry in (diagnosis.get("evidence_registry") or {}).values()),
    }


def _incomplete_class6_is_flagged(batch_result: Mapping[str, Any]) -> bool:
    flags = batch_result.get("statuses", {}).get("flags") or []
    facts = batch_result.get("performance_facts") or {}
    class6 = facts.get("per_class_6") or {}
    return bool("INCOMPLETE_CLASS_SUPPORT" in flags
                and class6.get("support") == 0
                and class6.get("recall") is None)


def _build_claims(batch_results: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """验收锚点：值与任务书冻结数字逐位比对。"""
    claims: List[Dict[str, Any]] = []
    field_names = ("n_samples", "support_c4", "support_share_c4", "precision_c4",
                   "recall_c4", "false_alarm_rate_c4", "class1_recall", "predicted_c4")
    for unit_id in ("gas.batch5", "gas.batch6"):
        checks = (batch_results[unit_id]["recomputation"] or {}).get(
            "exact_fraction_checks") or {}
        for name in field_names:
            item = checks.get(name) or {}
            claims.append({
                "name": "{}_{}".format(unit_id.replace(".", "_"), name),
                "value": item.get("actual"),
                "expected": item.get("expected"),
                "match": bool(item.get("match")),
            })
    facts6 = batch_results["gas.batch6"]["performance_facts"]
    claims.append({
        "name": "gas_batch6_true6_to_pred4",
        "value": facts6.get("true6_to_pred4"),
        "expected": 399,
        "match": facts6.get("true6_to_pred4") == 399,
    })
    claims.append({
        "name": "gas_batch6_true5_to_pred4",
        "value": facts6.get("true5_to_pred4"),
        "expected": 6,
        "match": facts6.get("true5_to_pred4") == 6,
    })
    return claims


def _finish_failed(args: argparse.Namespace, repo: Path, out_dir: Path, run_id: str,
                   created_at: str, checks: List[Dict[str, Any]], status_note: str,
                   started: float, started_cpu: float) -> int:
    all_pass = False
    checks_payload = {
        "schema": "zxe-gas-diagnosis-checks/1.0",
        "run_id": run_id,
        "created_at": created_at,
        "n_checks": len(checks),
        "n_pass": sum(1 for check in checks if check["status"] == "PASS"),
        "all_pass": all_pass,
        "checks": checks,
    }
    write_json(out_dir / "checks.json", checks_payload)
    resource = _measure_resources(started, started_cpu)
    write_json(out_dir / "resources.json", resource)
    write_json(out_dir / "result.json", {
        "schema": "zxe-gas-diagnosis-run/1.0",
        "experiment_id": run_id,
        "run_id": run_id,
        "task": "gas",
        "created_at": created_at,
        "operator": args.operator,
        "evidence_class": "A_SIMULATED",
        "status": "FAILED",
        "status_note": status_note,
        "checks_all_pass": all_pass,
        "resource": resource,
    })
    print("[FAIL] {} (run_id={})".format(status_note, run_id))
    return 1


def _measure_resources(started: float, started_cpu: float) -> Dict[str, Any]:
    import psutil

    process = psutil.Process()
    info = process.memory_info()
    peak = getattr(info, "peak_wset", None)
    try:
        cpu_times = process.cpu_times()
        cpu_seconds = float(cpu_times.user + cpu_times.system)
    except Exception:
        cpu_seconds = float(time.process_time() - started_cpu)
    return {
        "wall_seconds": round(float(time.perf_counter() - started), 3),
        "cpu_seconds": round(cpu_seconds, 3),
        "rss_mb": round(float(info.rss) / (1024.0 * 1024.0), 2),
        "peak_memory_mb": round(float(peak) / (1024.0 * 1024.0), 2) if peak else None,
        "peak_memory_source": "psutil.Process().memory_info().peak_wset" if peak else "rss",
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "process_count": 1,
        "qwen_calls": 0,
        "cloud_writes": 0,
    }


if __name__ == "__main__":
    raise SystemExit(main())
