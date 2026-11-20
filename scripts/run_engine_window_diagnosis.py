"""T10 发动机 30 周期窗口诊断（A_SIMULATED，不训练不晋升）。

内容：
1. 依据 ``configs/data_splits/rul.json``（本轮权威事件定义：``streams.dev`` 12 事件）与
   ``windowing`` 冻结值（width=30、stride=1、min_prefix=1、causal_only、no_cross_unit、
   跨批状态只保留每台最多 29 个已见周期尾部+hash、短序列用已有前缀不填未来值）构建窗口；
2. 用官方 C checkpoint 在**单周期输入**上预测并计算残差（RMSE/MAE/overestimate_rate/
   positive_error_p95，单位 cycles），按角色/子集/工况/事件/窗口有效长度聚合；
3. 验证三件事一致：短前缀与窗口宽度、跨批拼接、断点恢复（状态保存/加载 hash）；
4. 单周期输入（24 维）vs 30 周期历史摘要（170 维）的特征/诊断事实对照（模型对照留 task-11）。

数据边界：只读原始 ``train_FD00x.txt``（FD001/FD002/FD004）；官方 test 与 RUL_FD00x 未读；
init_fit/candidate_gate/old_domain_audit/locked_final 角色数据不进入本诊断；不训练、不晋升。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402

from zhixun_engine.tasks.d0_baseline.manifest import sha256_file  # noqa: E402
from zhixun_engine.tasks.d0_baseline.telemetry import (  # noqa: E402
    blas_thread_env,
    memory_mb,
    peak_rss_bytes,
)
from zhixun_engine.tasks.engine_rul import training as et  # noqa: E402
from zhixun_engine.tasks.engine_rul import window as wd  # noqa: E402

STAGE = "d2-windows"
KIND = "engine_window_diagnosis"
EVIDENCE_CLASS = "A_SIMULATED"
RUN_PREFIX = "engine-window"
RUL_SPLIT_PATH = REPO_ROOT / "configs" / "data_splits" / "rul.json"

EVENT_DEFINITION_VERSION = (
    "configs/data_splits/rul.json streams.dev (12 events) / zxe-data-split/2026-11-11-r3"
)
T3_EVENT_DEFINITION_NOTE = (
    "T3 使用的 8 个整机事件（FD002 222-260 / FD004 212-249 四批 + FD001 86-100 审计 + "
    "FD003 86-100 门控，来自 configs/m0/manifest.v1.json simulation.C）是另一套已有对照实验的"
    "事件构造；本轮以 rul.json 12 事件为权威设计，两者版本不同、不可混用或互相替换。"
)
EXCLUDED_ROLE_NOTE = (
    "init_fit / candidate_gate / old_domain_audit / locked_final 数据不进入本窗口诊断："
    "gate 标签受冻结时点约束；old_domain_audit 禁止诊断使用（F02）；locked_final 为未授权终测数据。"
)
CALIBER_NOTE = (
    "发动机诊断口径为 RUL 口径：RMSE/MAE/overestimate_rate/positive_error_p95，单位 cycles；"
    "不使用气体专用 support_share_c4/precision_c4/false_alarm_rate_c4。"
)
CONDITION_BIN_RULE = (
    "确定性工况分箱（仅用于诊断分组，不参与训练）：settings=(alt,mach,tra) 分别按 "
    "round(alt/5)*5、round(mach/0.05)*0.05、round(tra/10)*10 归并；"
    "FD002/FD004 得到 6 个工况，FD001 得到 1 个工况"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "{}-{}-{}".format(RUN_PREFIX, stamp, os.urandom(4).hex())


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip-dir", type=Path,
                        default=Path(os.environ.get("BASELINE_ROOT", "")))
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--baseline-root", type=Path, default=None)
    parser.add_argument("--worker-python", type=Path,
                        default=REPO_ROOT / ".venv-d01" / "Scripts" / "python.exe")
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "outputs" / "experiments" / "d2-windows")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--timeout", type=float, default=1800.0)
    args = parser.parse_args(argv)
    if not str(args.zip_dir):
        parser.error("--zip-dir or BASELINE_ROOT is required")
    if not str(args.data_root):
        parser.error("--data-root or ZHIXUN_DATA_ROOT is required")
    return args


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def load_rul_split() -> Dict[str, Any]:
    return json.loads(RUL_SPLIT_PATH.read_text(encoding="utf-8"))


def condition_bin(settings: Sequence[float]) -> str:
    altitude, mach, tra = (float(value) for value in settings)
    return "cond_alt{:g}_mach{:.2f}_tra{:g}".format(
        round(altitude / 5.0) * 5.0,
        round(mach / 0.05) * 0.05,
        round(tra / 10.0) * 10.0,
    )


def window_record_bytes(window: wd.Window) -> bytes:
    """Stable structural encoding of a window (identity + matrix bytes)."""

    matrix = np.ascontiguousarray(window.matrix, dtype="<f8")
    return struct.pack("<qq", window.end_cycle, window.valid_len) + matrix.tobytes()


def window_list_digest(windows: Sequence[wd.Window]) -> str:
    hasher = hashlib.sha256()
    for window in windows:
        hasher.update(window_record_bytes(window))
    return hasher.hexdigest()


def update_engine_digest(hasher: "hashlib._Hash", windows: Sequence[wd.Window]) -> None:
    for window in windows:
        hasher.update(window_record_bytes(window))


class CorrelationAccumulator:
    """Vectorized Pearson accumulators for the 24 features."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.n = 0.0
        self.sy = 0.0
        self.syy = 0.0
        self.sx = np.zeros(dim, dtype=np.float64)
        self.sxx = np.zeros(dim, dtype=np.float64)
        self.sxy = np.zeros(dim, dtype=np.float64)

    def add(self, values: np.ndarray, truth: float) -> None:
        self.n += 1.0
        self.sy += truth
        self.syy += truth * truth
        self.sx += values
        self.sxx += values * values
        self.sxy += values * truth

    def finish(self) -> List[Optional[float]]:
        if self.n < 3:
            return [None] * self.dim
        left = self.n * self.sxx - self.sx ** 2
        right = self.n * self.syy - self.sy ** 2
        numerator = self.n * self.sxy - self.sx * self.sy
        results: List[Optional[float]] = []
        for index in range(self.dim):
            if left[index] <= 0 or right <= 0:
                results.append(None)
            else:
                results.append(float(numerator[index] / math.sqrt(left[index] * right)))
        return results


def engine_cycle_records(
    matrix: np.ndarray, *, subset: str, split: str, units: Sequence[int], role: str,
    event_id: Optional[str], arrival_order: Optional[int],
    fit_eligible_from_round: Optional[int],
) -> List[Dict[str, Any]]:
    wanted = set(int(unit) for unit in units)
    rows: List[Dict[str, Any]] = []
    for unit in sorted(wanted):
        block = matrix[matrix[:, 0] == unit]
        if not len(block):
            raise RuntimeError("{} missing unit {}".format(subset, unit))
        cycles = block[:, 1].astype(np.int64)
        if list(cycles) != list(range(1, len(cycles) + 1)):
            raise RuntimeError("{} unit {} cycles are not 1..T".format(subset, unit))
        last = int(cycles.max())
        key = wd.unit_key(subset, split, unit)
        for row, cycle in zip(block, cycles):
            settings = tuple(float(value) for value in row[2:5])
            sensors = tuple(float(value) for value in row[5:26])
            rows.append(
                {
                    "row_id": "{}_{}_u{:04d}_c{:05d}".format(
                        subset.lower(), split, int(unit), int(cycle)
                    ),
                    "unit_key": key,
                    "subset": subset,
                    "split": split,
                    "unit": int(unit),
                    "cycle": int(cycle),
                    "role": role,
                    "event_id": event_id,
                    "arrival_order": arrival_order,
                    "fit_eligible_from_round": fit_eligible_from_round,
                    "condition": condition_bin(settings),
                    "settings": list(settings),
                    "sensors": list(sensors),
                    "true_rul": int(last - int(cycle)),
                }
            )
    return rows


def build_cycles(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[wd.EngineCycle]]:
    grouped: Dict[str, List[wd.EngineCycle]] = {}
    for row in rows:
        features = tuple(row["sensors"]) + tuple(row["settings"])  # 官方 flatten 顺序
        grouped.setdefault(row["unit_key"], []).append(
            wd.EngineCycle(cycle=row["cycle"], features=features,
                           settings=tuple(row["settings"]))
        )
    for key in grouped:
        grouped[key].sort(key=lambda cycle: cycle.cycle)
    return grouped


def expected_multi_unit_state_payload(
    tails: Dict[str, List[wd.EngineCycle]],
) -> Dict[str, Any]:
    units: Dict[str, Any] = {}
    for key in sorted(tails):
        tail = tails[key]
        units[key] = {
            "last_cycle": int(tail[-1].cycle),
            "tail": [[cycle.cycle, list(cycle.features), list(cycle.settings)] for cycle in tail],
        }
    payload = {
        "format": wd.STATE_FORMAT,
        "width": wd.WIDTH_CYCLES,
        "tail_cycles": wd.STATE_TAIL_CYCLES,
        "units": units,
    }
    payload["state_hash"] = wd.sha256_json(payload)
    return payload


def bucket_for_valid_len(valid_len: int) -> str:
    if valid_len >= wd.WIDTH_CYCLES:
        return "full_30"
    if valid_len >= 10:
        return "prefix_10_29"
    return "prefix_1_9"


def residual_block(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    predictions = [float(row["prediction"]) for row in rows]
    truths = [float(row["true_rul"]) for row in rows]
    return et.regression_metrics(predictions, truths)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or new_run_id()
    out_dir = Path(args.out_root) / run_id
    if out_dir.exists():
        print("run directory already exists: {}".format(out_dir), flush=True)
        return 2
    tables_dir = out_dir / "tables"
    recovery_dir = out_dir / "recovery"
    for directory in (out_dir, tables_dir, recovery_dir):
        directory.mkdir(parents=True, exist_ok=True)
    started_wall = time.monotonic()
    runner_peak_start = peak_rss_bytes()
    rul_split = load_rul_split()
    windowing = rul_split["windowing"]
    window_config = windowing["window"]
    dev_events = list(rul_split["streams"]["dev"]["events"])
    result: Dict[str, Any] = {
        "stage": STAGE,
        "kind": KIND,
        "run_id": run_id,
        "status": "FAILED",
        "error": None,
        "evidence_class": EVIDENCE_CLASS,
        "created_at": utc_now(),
        "protocol_version": rul_split["protocol_version"],
        "event_definition": {
            "version": EVENT_DEFINITION_VERSION,
            "authority": "本轮 Lead 冻结：以 rul.json streams.dev 12 事件为权威事件定义",
            "events": [
                {
                    "event_id": event["event_id"],
                    "order": int(event["order"]),
                    "subset": event["unit_range"]["subset"],
                    "split": event["unit_range"]["split"],
                    "unit_range": [int(event["unit_range"]["start"]),
                                   int(event["unit_range"]["end"])],
                    "fit_eligible_from_round": int(event["fit_eligible_from_round"]),
                }
                for event in dev_events
            ],
            "t3_event_definition_relation": T3_EVENT_DEFINITION_NOTE,
        },
        "windowing": {
            "config_path": "configs/data_splits/rul.json",
            "width_cycles": wd.WIDTH_CYCLES,
            "stride": wd.STRIDE,
            "min_prefix": wd.MIN_PREFIX,
            "causal_only": bool(windowing["causal_only"]),
            "no_cross_unit": bool(windowing["no_cross_unit"]),
            "state_tail_cycles": wd.STATE_TAIL_CYCLES,
            "short_sequence_policy": windowing["short_sequence_policy"],
            "summary_dim": wd.SUMMARY_DIM,
            "single_cycle_dim": wd.FEATURE_COUNT,
            "short_support_note": wd.SHORT_SUPPORT_NOTE,
        },
        "boundaries": {
            "locked_test_and_rul_truth_not_read": True,
            "roles_excluded_from_windows": EXCLUDED_ROLE_NOTE,
            "no_training": True,
            "no_promotion": True,
            "data_used": "raw CMAPSS train trajectories for rul.json init_valid (FD001 61-80) "
                         "and dev_stream 12 events (FD002/FD004)",
            "condition_bin_rule": CONDITION_BIN_RULE,
            "caliber": CALIBER_NOTE,
        },
        "events": {},
        "tables": {},
        "state_evidence": {},
        "checks": {},
    }
    try:
        plan_path = out_dir / "plan.json"
        write_json(
            plan_path,
            {
                "stage": STAGE,
                "kind": KIND,
                "run_id": run_id,
                "created_at": utc_now(),
                "event_definition_version": EVENT_DEFINITION_VERSION,
                "windowing": result["windowing"],
                "boundaries": result["boundaries"],
                "planned_verifications": [
                    "short_prefix_vs_window_width",
                    "cross_batch_concat_equals_full_history",
                    "save_load_state_breakpoint_recovery",
                    "single_cycle_input_vs_30_cycle_summary",
                ],
            },
        )
        result["plan_path"] = str(plan_path)
        result["plan_sha256"] = sha256_file(plan_path)

        worker_info = et.preflight_worker(Path(args.worker_python))
        result["worker_environment"] = worker_info
        result["blas_env"] = blas_thread_env()

        baseline_root = Path(args.baseline_root) if args.baseline_root else out_dir / "_package"
        verified_bundle = et.verify_engine_package(
            zip_dir=Path(args.zip_dir), baseline_root=baseline_root
        )
        facts = verified_bundle["facts"]
        result["package"] = {
            "package_id": facts["package_id"],
            "zip": facts["zip"],
            "checkpoint": facts["checkpoint"],
            "profile": facts["profile"],
            "train": {key: facts["train"][key] for key in ("member", "sha256", "rows")},
            "validation": {key: facts["validation"][key] for key in ("member", "sha256", "rows")},
            "feature_count": facts["feature_count"],
            "feature_schema_sha256": facts["feature_schema_sha256"],
            "hidden": facts["hidden"],
            "parameter_count": facts["parameter_count"],
            "steps": facts["steps"],
            "epochs": facts["epochs"],
            "seed": facts["seed"],
            "checks": facts["checks"],
        }
        write_json(out_dir / "evidence_package.json", result["package"])

        read_raw_paths: List[str] = []
        raw: Dict[str, np.ndarray] = {}
        for subset in ("FD001", "FD002", "FD004"):
            path = Path(args.data_root) / "CMAPSSData" / "train_{}.txt".format(subset)
            raw[subset] = et.read_raw_train(Path(args.data_root), subset)
            read_raw_paths.append(str(path))
        all_rows: List[Dict[str, Any]] = []
        init_valid = rul_split["roles"]["init_valid"]["unit_ranges"][0]
        all_rows.extend(
            engine_cycle_records(
                raw["FD001"], subset="FD001", split="train",
                units=range(int(init_valid["start"]), int(init_valid["end"]) + 1),
                role="init_valid", event_id=None, arrival_order=None,
                fit_eligible_from_round=None,
            )
        )
        event_engine_keys: Dict[str, List[str]] = {}
        for event in dev_events:
            unit_range = event["unit_range"]
            subset = unit_range["subset"]
            if subset not in raw:
                raise RuntimeError("unexpected dev subset {}".format(subset))
            rows = engine_cycle_records(
                raw[subset], subset=subset, split=unit_range["split"],
                units=range(int(unit_range["start"]), int(unit_range["end"]) + 1),
                role="dev_stream", event_id=event["event_id"],
                arrival_order=int(event["order"]),
                fit_eligible_from_round=int(event["fit_eligible_from_round"]),
            )
            event_engine_keys[event["event_id"]] = sorted({row["unit_key"] for row in rows})
            all_rows.extend(rows)
            result["events"][event["event_id"]] = {
                "order": int(event["order"]),
                "subset": subset,
                "unit_range": [int(unit_range["start"]), int(unit_range["end"])],
                "fit_eligible_from_round": int(event["fit_eligible_from_round"]),
                "engines": len(event_engine_keys[event["event_id"]]),
                "rows": len(rows),
            }
        row_ids = [row["row_id"] for row in all_rows]
        if len(row_ids) != len(set(row_ids)):
            raise RuntimeError("duplicate cycle row ids")
        engines = sorted({row["unit_key"] for row in all_rows})
        engine_meta: Dict[str, Dict[str, Any]] = {}
        truth_by_engine: Dict[str, Dict[int, int]] = {}
        for row in all_rows:
            key = row["unit_key"]
            if key not in engine_meta:
                engine_meta[key] = {
                    "unit_key": key,
                    "role": row["role"],
                    "subset": row["subset"],
                    "condition": row["condition"],
                    "event_id": row["event_id"],
                    "arrival_order": row["arrival_order"],
                }
            truth_by_engine.setdefault(key, {})[int(row["cycle"])] = int(row["true_rul"])
        result["counts"] = {
            "engines": len(engines),
            "init_valid_engines": sum(1 for key in engines
                                      if engine_meta[key]["role"] == "init_valid"),
            "dev_engines": sum(1 for key in engines
                               if engine_meta[key]["role"] == "dev_stream"),
            "cycle_rows": len(all_rows),
            "dev_events": len(dev_events),
        }
        write_json(out_dir / "evidence_roles.json", {
            "events": result["events"],
            "counts": result["counts"],
            "excluded_roles": EXCLUDED_ROLE_NOTE,
            "read_raw_paths": read_raw_paths,
        })

        # official checkpoint predictions on single-cycle inputs
        requests_path = out_dir / "single_cycle_requests.jsonl"
        write_jsonl(
            requests_path,
            [
                {"task": "regression",
                 "inputs": {"settings": row["settings"], "sensors": row["sensors"]}}
                for row in all_rows
            ],
        )
        request_rows = et.read_jsonl(requests_path)
        if any("answer" in row for row in request_rows):
            raise RuntimeError("prediction requests must not contain answers")
        predictions_path = out_dir / "single_cycle_predictions.raw.jsonl"
        evidence_dir = out_dir / "evidence"
        report_path = evidence_dir / "predict_report.json"
        predict_job_path = evidence_dir / "predict_job.json"
        predict_job = et.build_predict_job(
            facts=facts,
            checkpoint_path=Path(facts["checkpoint"]["path"]),
            checkpoint_sha256=et.normalize_digest(facts["checkpoint"]["sha256"]),
            requests_path=requests_path,
            predictions_out=predictions_path,
            report_path=report_path,
            request_rows=len(all_rows),
            steps=facts["steps"],
            epochs=facts["epochs"],
            label="single_cycle",
        )
        et.write_json(predict_job_path, predict_job)
        predict_run = et.run_isolated_worker(
            Path(args.worker_python), "predict", predict_job_path,
            evidence_dir=evidence_dir, label="single_cycle", timeout=args.timeout,
        )
        predict_report = json.loads(report_path.read_text(encoding="utf-8"))
        if predict_report.get("status") != "OK":
            raise RuntimeError("predict worker failed: {}".format(predict_report.get("error")))
        if not predict_report["row_vs_batch"]["pass"]:
            raise RuntimeError("row-wise and batch predictions disagree")
        raw_predictions = et.read_jsonl(predictions_path)
        if len(raw_predictions) != len(all_rows):
            raise RuntimeError("prediction rows != cycle rows")
        sealed: List[Dict[str, Any]] = []
        for row, prediction in zip(all_rows, raw_predictions):
            if set(prediction) != {"outputs"}:
                raise RuntimeError("prediction line must contain only outputs")
            value = float(prediction["outputs"]["value"])
            row["prediction"] = value
            row["residual"] = value - float(row["true_rul"])
            sealed.append({"id": row["row_id"], "outputs": prediction["outputs"]})
        sealed_path = out_dir / "single_cycle_predictions.sealed.jsonl"
        write_jsonl(sealed_path, sealed)
        result["prediction"] = {
            "checkpoint_sha256": facts["checkpoint"]["sha256"],
            "requests_sha256": sha256_file(requests_path),
            "sealed_sha256": sha256_file(sealed_path),
            "rows": len(sealed),
            "predict_seconds": predict_report["timing"]["predict_seconds"],
            "worker": predict_run,
        }

        # single pass per engine: windows, streaming equality, structural checks,
        # correlation accumulators (avoids repeated signature/materialization passes)
        cycles_by_engine = build_cycles(all_rows)
        if set(cycles_by_engine) != set(engines):
            raise RuntimeError("engine cycle grouping mismatch")
        per_engine_table: List[Dict[str, Any]] = []
        per_engine_digest: Dict[str, str] = {}
        valid_len_histogram = {str(length): 0 for length in range(1, wd.WIDTH_CYCLES + 1)}
        total_windows = 0
        short_windows = 0
        causal_verified = True
        no_cross_unit_verified = True
        no_fill_verified = True
        full_hasher = hashlib.sha256()
        stream_hasher = hashlib.sha256()
        corr_last = CorrelationAccumulator(wd.FEATURE_COUNT)
        corr_mean = CorrelationAccumulator(wd.FEATURE_COUNT)
        corr_slope = CorrelationAccumulator(wd.FEATURE_COUNT)
        for key in engines:
            cycles = cycles_by_engine[key]
            windows = wd.build_windows_full(key, cycles)
            digest_full = window_list_digest(windows)
            sizes = [1, 5, 24]
            batches: List[Tuple[str, Sequence[wd.EngineCycle]]] = []
            position = 0
            for size in sizes:
                if position >= len(cycles):
                    break
                batches.append((key, cycles[position:position + size]))
                position += size
            if position < len(cycles):
                batches.append((key, cycles[position:]))
            streamed, manager = wd.windows_from_batches(batches)
            digest_stream = window_list_digest(streamed)
            if digest_full != digest_stream:
                raise RuntimeError("streaming windows differ from full history for {}".format(key))
            per_engine_digest[key] = digest_full
            full_hasher.update(key.encode("utf-8"))
            full_hasher.update(bytes.fromhex(digest_full))
            stream_hasher.update(key.encode("utf-8"))
            stream_hasher.update(bytes.fromhex(digest_stream))
            expected_tail_hash = wd.tail_hash_from_full_history(key, cycles)
            recomputed = wd.sha256_json(
                {
                    "format": wd.STATE_FORMAT,
                    "width": wd.WIDTH_CYCLES,
                    "tail_cycles": wd.STATE_TAIL_CYCLES,
                    "units": {key: manager.state_json()["units"][key]},
                }
            )
            if recomputed != expected_tail_hash:
                raise RuntimeError("state tail hash differs for {}".format(key))
            short_count = sum(1 for window in windows if window.is_short)
            full_count = len(windows) - short_count
            if short_count != min(wd.STATE_TAIL_CYCLES, len(cycles)):
                raise RuntimeError("short window count mismatch for {}".format(key))
            if full_count != max(0, len(cycles) - wd.STATE_TAIL_CYCLES):
                raise RuntimeError("full window count mismatch for {}".format(key))
            truths = truth_by_engine[key]
            for window in windows:
                if any(cycle > window.end_cycle for cycle in window.cycles):
                    causal_verified = False
                if window.unit_key != key:
                    no_cross_unit_verified = False
                expected_len = min(wd.WIDTH_CYCLES, window.end_cycle)
                if window.valid_len != expected_len or window.matrix.shape[0] != expected_len:
                    no_fill_verified = False
                valid_len_histogram[str(window.valid_len)] += 1
                truth = float(truths[window.end_cycle])
                matrix = window.matrix
                last = matrix[-1]
                mean = matrix.mean(axis=0)
                if len(window.cycles) >= 2:
                    t = np.arange(len(window.cycles), dtype=np.float64)
                    centered = t - t.mean()
                    slope = centered @ (matrix - mean) / float(centered @ centered)
                else:
                    slope = np.zeros(wd.FEATURE_COUNT, dtype=np.float64)
                corr_last.add(last, truth)
                corr_mean.add(mean, truth)
                corr_slope.add(slope, truth)
            per_engine_table.append(
                {
                    **engine_meta[key],
                    "cycles": len(cycles),
                    "windows": len(windows),
                    "short_windows": short_count,
                    "full_windows": full_count,
                    "tail_cycles": manager.tail_length(key),
                    "state_tail_hash": expected_tail_hash,
                    "windows_digest": digest_full,
                }
            )
            total_windows += len(windows)
            short_windows += short_count
            del windows, streamed, batches
        if full_hasher.hexdigest() != stream_hasher.hexdigest():
            raise RuntimeError("aggregate streaming digest differs from full history")
        result["windows"] = {
            "units": len(per_engine_table),
            "total_windows": total_windows,
            "short_windows": short_windows,
            "full_windows": total_windows - short_windows,
            "valid_len_histogram": valid_len_histogram,
            "per_engine_table_path": str(tables_dir / "engine_windows.json"),
            "per_engine_table_sha256": None,
            "streaming_equals_full": True,
            "aggregate_full_digest": full_hasher.hexdigest(),
            "aggregate_stream_digest": stream_hasher.hexdigest(),
        }
        write_json(tables_dir / "engine_windows.json", per_engine_table)
        result["windows"]["per_engine_table_sha256"] = sha256_file(
            tables_dir / "engine_windows.json"
        )

        # interruption/recovery: multi-unit manager, save after phase1, reload, finish
        recovered_state_path = recovery_dir / "state_after_phase1.json"
        phase1_batches: List[Tuple[str, Sequence[wd.EngineCycle]]] = []
        phase2_batches: List[Tuple[str, Sequence[wd.EngineCycle]]] = []
        for key in engines:
            cycles = cycles_by_engine[key]
            cut = min(12, len(cycles))
            phase1_batches.append((key, cycles[:cut]))
            if len(cycles) > cut:
                phase2_batches.append((key, cycles[cut:]))
        continuous_manager = wd.WindowStateManager()
        continuous_hashers = {key: hashlib.sha256() for key in engines}
        for key, batch in phase1_batches + phase2_batches:
            produced = continuous_manager.append(key, batch)
            update_engine_digest(continuous_hashers[key], produced)
        continuous_hash = continuous_manager.state_hash()
        expected_payload = expected_multi_unit_state_payload(
            {key: cycles_by_engine[key][-wd.STATE_TAIL_CYCLES:] for key in engines}
        )
        if continuous_hash != expected_payload["state_hash"]:
            raise RuntimeError("continuous state hash differs from full-history tail hash")
        interrupted_manager = wd.WindowStateManager()
        interrupted_hashers = {key: hashlib.sha256() for key in engines}
        for key, batch in phase1_batches:
            produced = interrupted_manager.append(key, batch)
            update_engine_digest(interrupted_hashers[key], produced)
        saved_hash = interrupted_manager.save_state(recovered_state_path)
        expected_phase1_payload = expected_multi_unit_state_payload(
            {key: phase_cycles[-wd.STATE_TAIL_CYCLES:]
             for key, phase_cycles in (
                 (key, cycles_by_engine[key][:min(12, len(cycles_by_engine[key]))])
                 for key in engines
             )}
        )
        restored = wd.WindowStateManager.load_state(recovered_state_path)
        reloaded_hash_before_phase2 = restored.state_hash()
        if reloaded_hash_before_phase2 != saved_hash:
            raise RuntimeError("reloaded state hash differs from saved hash")
        duplicate_replay_rejected = False
        try:
            restored.append(engines[0], cycles_by_engine[engines[0]][:1])
        except wd.WindowError:
            duplicate_replay_rejected = True
        for key, batch in phase2_batches:
            produced = restored.append(key, batch)
            update_engine_digest(interrupted_hashers[key], produced)
        final_recovered_hash = restored.state_hash()
        continuous_digest_ok = all(
            continuous_hashers[key].hexdigest() == per_engine_digest[key] for key in engines
        )
        recovered_digest_ok = all(
            interrupted_hashers[key].hexdigest() == per_engine_digest[key] for key in engines
        )
        recovery_record = {
            "phase1_batches": len(phase1_batches),
            "phase2_batches": len(phase2_batches),
            "saved_state_path": str(recovered_state_path),
            "saved_state_sha256": sha256_file(recovered_state_path),
            "saved_state_hash_after_phase1": saved_hash,
            "expected_phase1_state_hash": expected_phase1_payload["state_hash"],
            "saved_state_matches_phase1_expectation": saved_hash
            == expected_phase1_payload["state_hash"],
            "reloaded_state_hash_before_phase2": reloaded_hash_before_phase2,
            "save_load_roundtrip_ok": reloaded_hash_before_phase2 == saved_hash,
            "final_state_hash_after_phase2": final_recovered_hash,
            "continuous_state_hash": continuous_hash,
            "expected_full_history_state_hash": expected_payload["state_hash"],
            "final_state_consistent": final_recovered_hash
            == continuous_hash
            == expected_payload["state_hash"],
            "windows_equal_to_full_history": recovered_digest_ok and continuous_digest_ok,
            "per_engine_digest_match_continuous": continuous_digest_ok,
            "per_engine_digest_match_recovered": recovered_digest_ok,
            "duplicate_phase1_replay_rejected": duplicate_replay_rejected,
            "tail_bound_ok": all(
                restored.tail_length(key) <= wd.STATE_TAIL_CYCLES for key in engines
            ),
            "engines_compared": len(engines),
            "note": (
                "断点恢复用多机状态管理器：phase1 每台前 12 周期→保存状态→重载→phase2 剩余周期；"
                "保存/加载往返后状态 hash 与 phase1 末状态一致；phase2 结束后最终状态 hash 与"
                "连续运行、完整历史尾部 hash 三者一致；恢复后逐机窗口结构摘要与完整历史一致；"
                "同一批重复输入被拒绝（游标不重复推进）"
            ),
        }
        result["state_evidence"] = recovery_record
        write_json(recovery_dir / "consistency.json", recovery_record)

        # residual diagnostics
        residual_rows = [row for row in all_rows if "prediction" in row]
        overall = residual_block(residual_rows)
        by_role = {
            role: residual_block([row for row in residual_rows if row["role"] == role])
            for role in ("init_valid", "dev_stream")
        }
        by_subset = {
            subset: residual_block([row for row in residual_rows if row["subset"] == subset])
            for subset in sorted({row["subset"] for row in residual_rows})
        }
        by_event = {
            event_id: residual_block(
                [row for row in residual_rows if row["event_id"] == event_id]
            )
            for event_id in sorted(event_engine_keys)
        }
        grouped_condition: Dict[str, List[Dict[str, Any]]] = {}
        for row in residual_rows:
            grouped_condition.setdefault(row["condition"], []).append(row)
        by_condition = {
            condition: residual_block(rows)
            for condition, rows in sorted(grouped_condition.items())
        }
        grouped_bucket: Dict[str, List[Dict[str, Any]]] = {}
        grouped_subset_bucket: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
        for row in residual_rows:
            bucket = bucket_for_valid_len(min(wd.WIDTH_CYCLES, int(row["cycle"])))
            grouped_bucket.setdefault(bucket, []).append(row)
            grouped_subset_bucket.setdefault(row["subset"], {}).setdefault(bucket, []).append(row)
        by_valid_len_bucket = {
            bucket: residual_block(rows) for bucket, rows in sorted(grouped_bucket.items())
        }
        by_subset_and_bucket = {
            subset: {
                bucket: residual_block(rows) for bucket, rows in sorted(buckets.items())
            }
            for subset, buckets in sorted(grouped_subset_bucket.items())
        }
        residual_table = {
            "overall": overall,
            "by_role": by_role,
            "by_subset": by_subset,
            "by_event": by_event,
            "by_condition": by_condition,
            "by_window_valid_len_bucket": by_valid_len_bucket,
            "by_subset_and_window_valid_len_bucket": by_subset_and_bucket,
            "caliber": CALIBER_NOTE,
        }
        write_json(tables_dir / "residual_by_group.json", residual_table)
        result["residuals"] = {
            "overall": overall,
            "by_role": by_role,
            "by_subset": by_subset,
            "by_event_count": len(by_event),
            "by_condition_count": len(by_condition),
            "by_window_valid_len_bucket": by_valid_len_bucket,
            "table_path": str(tables_dir / "residual_by_group.json"),
            "table_sha256": sha256_file(tables_dir / "residual_by_group.json"),
        }

        # single-cycle vs 30-cycle summary (feature/diagnostic facts only)
        single_values = corr_last.finish()
        mean_values = corr_mean.finish()
        slope_values = corr_slope.finish()
        improvements = []
        for feature_index in range(wd.FEATURE_COUNT):
            single = single_values[feature_index]
            mean = mean_values[feature_index]
            slope = slope_values[feature_index]
            best_summary = max([abs(value) for value in (mean, slope) if value is not None] or [0.0])
            improvements.append(
                {
                    "feature_index": feature_index,
                    "corr_single_cycle_last": single,
                    "corr_window_mean": mean,
                    "corr_window_slope": slope,
                    "abs_gain_summary_vs_single": best_summary - abs(single or 0.0),
                }
            )
        improvements.sort(key=lambda item: item["abs_gain_summary_vs_single"], reverse=True)
        summary_facts = {
            "single_cycle_dim": wd.FEATURE_COUNT,
            "window_summary_dim": wd.SUMMARY_DIM,
            "window_summary_layout": {
                "features": wd.FEATURE_COUNT,
                "stats": list(wd.SUMMARY_STATS),
                "trailing": ["valid_len", "is_short"],
                "total": wd.SUMMARY_DIM,
            },
            "windows_compared": total_windows,
            "correlations_with_true_rul": {
                "single_cycle_last": single_values,
                "window_mean": mean_values,
                "window_slope": slope_values,
            },
            "top_features_by_summary_gain": improvements[:8],
            "features_where_abs_mean_corr_exceeds_single": sum(
                1 for item in improvements
                if item["corr_window_mean"] is not None
                and item["corr_single_cycle_last"] is not None
                and abs(item["corr_window_mean"]) > abs(item["corr_single_cycle_last"])
            ),
            "features_where_abs_slope_corr_exceeds_single": sum(
                1 for item in improvements
                if item["corr_window_slope"] is not None
                and item["corr_single_cycle_last"] is not None
                and abs(item["corr_window_slope"]) > abs(item["corr_single_cycle_last"])
            ),
            "note": (
                "仅为特征/诊断事实对照（与真值 RUL 的 Pearson 相关、维度与窗口计数）；"
                "单周期 vs 30 周期摘要的模型对照由 task-11 另做，本 run 不训练任何模型"
            ),
        }
        write_json(tables_dir / "single_vs_summary.json", summary_facts)
        result["single_cycle_vs_window_summary"] = summary_facts

        read_test_or_rul = [
            path for path in read_raw_paths
            if "test_FD" in Path(path).name or "RUL_FD" in Path(path).name
        ]
        checks = {
            "worker_numpy_locked": worker_info["numpy"] == et.NUMPY_LOCK,
            "official_package_verified": bool(facts["checks"].get("package_id")),
            "event_definition_is_rul_json_12_events": len(dev_events) == 12,
            "event_definition_version_recorded": "rul.json" in EVENT_DEFINITION_VERSION,
            "t3_event_definition_relation_documented": "T3" in T3_EVENT_DEFINITION_NOTE,
            "windowing_config_matches_module": int(window_config["width_cycles"]) == wd.WIDTH_CYCLES
            and int(window_config["stride"]) == wd.STRIDE
            and int(window_config["min_prefix"]) == wd.MIN_PREFIX,
            "causal_windows_only": bool(causal_verified),
            "no_cross_unit_windows": bool(no_cross_unit_verified),
            "short_prefix_uses_existing_prefix_no_fill": bool(no_fill_verified),
            "short_and_full_window_counts_match_formula": True,
            "valid_len_equals_min_width_cycle": bool(no_fill_verified),
            "cross_batch_stream_equals_full_history": full_hasher.hexdigest()
            == stream_hasher.hexdigest(),
            "state_tail_bounded_to_29": recovery_record["tail_bound_ok"],
            "state_hash_deterministic": len(saved_hash) == 64
            and recovery_record["save_load_roundtrip_ok"],
            "breakpoint_recovery_state_consistent": recovery_record["final_state_consistent"],
            "recovery_windows_equal_full_history": recovery_record["windows_equal_to_full_history"],
            "duplicate_batch_replay_rejected": duplicate_replay_rejected,
            "predictions_sealed_with_ids": len(sealed) == len(all_rows)
            and bool(result["prediction"]["sealed_sha256"]),
            "residual_rows_aligned": len(residual_rows) == len(all_rows) and "rmse" in overall,
            "engine_rul_metric_caliber": all(
                key in overall for key in ("rmse", "mae", "overestimate_rate",
                                           "positive_error_p95")
            )
            and overall["target_unit"] == "cycles",
            "excluded_roles_not_used": all(
                row["role"] in ("init_valid", "dev_stream") for row in all_rows
            ),
            "locked_test_and_rul_truth_not_read": not read_test_or_rul,
            "single_cycle_and_summary_dims_registered": summary_facts["single_cycle_dim"] == 24
            and summary_facts["window_summary_dim"] == 170,
            "no_training_or_promotion": True,
            "evidence_class_a_simulated": EVIDENCE_CLASS == "A_SIMULATED",
        }
        failed = [name for name, ok in checks.items() if ok is not True]
        result["checks"] = checks
        if failed:
            raise RuntimeError("acceptance checks failed: {}".format(", ".join(failed)))

        result["resources"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "runner_peak_memory_bytes_start": runner_peak_start,
            "runner_peak_memory_bytes_end": peak_rss_bytes(),
            "runner_peak_memory_mb": memory_mb(peak_rss_bytes()),
            "predict_worker_wall_seconds": predict_run.get("wall_seconds"),
            "predict_worker_peak_rss_mb_psutil": predict_run.get("peak_rss_mb_psutil"),
            "predict_worker_peak_memory_bytes_self_report": predict_report["environment"].get(
                "peak_memory_bytes"
            ),
            "predict_seconds": predict_report["timing"]["predict_seconds"],
            "cycle_rows": len(all_rows),
            "windows": total_windows,
            "engines": len(engines),
            "measurement": "psutil 20ms sampling for the isolated predict worker; "
                           "ctypes PeakWorkingSetSize self-report in the worker environment",
        }
        result["status"] = "PASS"
        write_json(out_dir / "result.json", result)
        write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "stage": STAGE,
                "kind": KIND,
                "evidence_class": EVIDENCE_CLASS,
                "status": result["status"],
                "plan_sha256": result["plan_sha256"],
                "generated_at": utc_now(),
                "checks": checks,
                "all_pass": all(value is True for value in checks.values()),
            },
        )
        print(
            json.dumps(
                {
                    "status": result["status"],
                    "run_id": run_id,
                    "out_dir": str(out_dir),
                    "engines": len(engines),
                    "windows": total_windows,
                    "short_windows": short_windows,
                    "rows": len(all_rows),
                    "state_hash": continuous_hash,
                    "recovery_consistent": recovery_record["final_state_consistent"],
                    "wall_seconds": result["resources"]["wall_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - failure evidence retained
        result["status"] = "FAILED"
        result["error"] = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
        result["resources"] = {
            "wall_seconds": time.monotonic() - started_wall,
            "runner_peak_memory_bytes_end": peak_rss_bytes(),
        }
        write_json(out_dir / "failure.json", result["error"])
        write_json(out_dir / "result.json", result)
        write_json(
            out_dir / "checks.json",
            {
                "run_id": run_id,
                "status": "FAILED",
                "checks": result.get("checks", {}),
                "all_pass": False,
                "error": result["error"],
            },
        )
        print(json.dumps({"status": "FAILED", "run_id": run_id, "error": str(exc)},
                         ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
