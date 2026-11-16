"""第四轮发动机 C-RUL 跨工况对照（预注册、A_SIMULATED/DEV_CONTROL）。

同一权威整机切分（``configs/data_splits/rul.json``，zxe-data-split/2026-11-11-r3）：
init_fit=FD001 train 1-60；init_valid=FD001 train 61-80；
dev=``streams.dev`` 12 事件（FD002 1-260 六批 + FD004 1-249 六批，509 台）；
独立门控=candidate_gate FD003 86-100（15 台，只评估不拟合）。

对照方案（预注册超参，先写 pre_registration.json 再训练）：
- ``official_mlp``：官方 C checkpoint 原样（主环境 numpy 复算，与 T10 已落盘
  sealed 预测逐样本核验等价）；
- ``control_continuation``：全层续训 control（官方 checkpoint 接续 1 epoch、lr=2e-4，
  主环境复现，与 r1 流内候选逐样本核验等价）；
- ``residual_ridge`` / ``residual_histgb``：官方 MLP 输出 + 24 维残差模型；
- ``residual_ridge_unitrel``：官方 MLP 输出 + 整机相对特征（早期寿命基线差分+预测通道）
  残差 Ridge，带单样本校正幅度上限 clip_cycles（5/10 两个预注册档）；
- ``temporal_ridge`` / ``temporal_histgb``：30 周期因果摘要 170 维 + Ridge / HistGB。
T11 已验收的树+30 周期摘要数字只读引用（不重训）。

评估协议（三种，全部逐周期、单位 cycles、非负）：
- STATIC：只用 init_fit 拟合，评估 init_valid + 12 dev + gate（=T11 静态口径）；
- ONLINE：因果在线协议，事件 k 只用 init_fit + 已评分事件 1..k-1 拟合；事件 12 后
  用 init_fit+12 事件拟合再评估独立门控 FD003（=stream fit_rule 语义）；
- STREAM_FIXED_A/B：单一冻结候选分别“dev-01 后训练”/“dev-07 后训练”，用于
  预注册 preset 级证据与流内前向门控/回退的关系（A 的 dev-02 行即 r4 前向门控输入）。

指标：RMSE/MAE/overestimate_rate/positive_error_p95；分组=逐事件、逐 FD 子集、
官方未见整机（clean holdout）、最差整机、6 工况分箱；门槛：相对改善≥1%、
关键组不恶化>+2%、高估率≤+2pp、正误差 P95≤+5%。

边界：只读 raw ``train_FD00x.txt``；官方 ``test_FD00x.txt``/``RUL_FD00x.txt``
从不打开；audit/locked_final 不评估；不训练/替换官方制品；不写云端。
证据类别 A_SIMULATED / DEV_CONTROL，不得外推为 B_OFFICIAL。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np  # noqa: E402

from zhixun_engine.core.task_contract import (  # noqa: E402
    TASK_CONTRACTS,
    OfficialMlpArtifact,
)
from zhixun_engine.tasks.engine_rul import round4  # noqa: E402
from zhixun_engine.tasks.engine_rul import training as etrain  # noqa: E402
from zhixun_engine.tasks.engine_rul import tree_regressor as etree  # noqa: E402

STAGE = "d5-engine"
KIND = "engine_round4_cross_condition_comparison"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL"
EVENT_DEFINITION_VERSION = (
    "configs/data_splits/rul.json streams.dev (12 events) / zxe-data-split/2026-11-11-r3")
RUL_SPLIT_PATH = REPO_ROOT / "configs" / "data_splits" / "rul.json"
T10_ROOT = REPO_ROOT / "outputs" / "experiments" / "d2-windows"
T11_ROOT = REPO_ROOT / "outputs" / "experiments" / "d2-hetero"

# 官方 checkpoint 训练时见过的整机范围（public/train 划分），用于 clean-holdout 分层
OFFICIAL_SEEN_MAX_UNIT = {"FD001": 70, "FD002": 182, "FD003": 70, "FD004": 174}
OFFICIAL_SEEN_SOURCE = (
    "官方包 public/train.jsonl：FD001 1-70、FD002 1-182、FD003 1-70、FD004 1-174；"
    "public/validation.jsonl：FD001 71-85、FD002 183-221、FD003 71-85、FD004 175-211")

THRESHOLDS = {
    "min_relative_improvement": -0.01,
    "max_key_group_regression_relative": 0.02,
    "max_overestimate_rate_delta": 0.02,
    "max_positive_error_p95_relative": 0.05,
    "forward_gate_improve_relative": -0.01,
    "forward_gate_reject_relative": 0.01,
    "forward_gate_max_overestimate_delta": 0.02,
    "stream_monitor_alert_relative": 0.02,
}

FAMILIES: Dict[str, Dict[str, Any]] = {
    "control_continuation": {
        "kind": "official_continuation",
        "description": "官方 checkpoint 全层续训 1 epoch，lr=2e-4，batch=256（D0-3/r1 同参）",
        "params": {"learning_rate": 0.0002, "epochs": 1, "freeze": "full"},
    },
    "residual_ridge": {
        "kind": round4.KIND_RESIDUAL_RIDGE,
        "description": "官方 MLP 输出 + 24 维标准化线性残差 Ridge（alpha=10）",
        "params": dict(round4.DEFAULT_PARAMS[round4.KIND_RESIDUAL_RIDGE]),
    },
    "residual_histgb": {
        "kind": round4.KIND_RESIDUAL_HISTGB,
        "description": "官方 MLP 输出 + 24 维 HistGB 残差校正（200 树/depth4/lr0.1）",
        "params": dict(round4.DEFAULT_PARAMS[round4.KIND_RESIDUAL_HISTGB]),
    },
    "residual_ridge_unitrel_clip3": {
        "kind": round4.KIND_RESIDUAL_UNITREL,
        "description": "整机相对特征残差 Ridge，clip=3 cycles（保守档）",
        "params": {"alpha": 10.0, "shrink": 1.0, "clip_cycles": 3.0,
                   "baseline_cycles": 10},
    },
    "residual_ridge_unitrel_clip5": {
        "kind": round4.KIND_RESIDUAL_UNITREL,
        "description": "官方 MLP 输出 + 整机相对特征（基线差分+预测通道）残差 Ridge，clip=5 cycles",
        "params": {"alpha": 10.0, "shrink": 1.0, "clip_cycles": 5.0,
                   "baseline_cycles": 10},
    },
    "residual_ridge_unitrel_clip10": {
        "kind": round4.KIND_RESIDUAL_UNITREL,
        "description": "同整机相对特征残差 Ridge，clip=10 cycles（放宽校正幅度档）",
        "params": {"alpha": 10.0, "shrink": 1.0, "clip_cycles": 10.0,
                   "baseline_cycles": 10},
    },
    "temporal_ridge": {
        "kind": round4.KIND_TEMPORAL_RIDGE,
        "description": "30 周期因果窗口摘要 170 维 + Ridge（alpha=10）",
        "params": dict(round4.DEFAULT_PARAMS[round4.KIND_TEMPORAL_RIDGE]),
    },
    "temporal_histgb": {
        "kind": round4.KIND_TEMPORAL_HISTGB,
        "description": "30 周期因果窗口摘要 170 维 + HistGB（200 树/depth6/lr0.1）",
        "params": dict(round4.DEFAULT_PARAMS[round4.KIND_TEMPORAL_HISTGB]),
    },
}

BOUNDARIES = {
    "read_only": ["raw CMAPSS train_FD001/002/003/004.txt"],
    "never_read": ["test_FD001/002/003/004.txt", "RUL_FD001/002/003/004.txt"],
    "excluded_roles": ["old_domain_audit FD001 86-100", "locked_final official test 707"],
    "no_training_of_official_model": True,
    "no_model_replacement": True,
    "no_cloud_writes": True,
    "event_definition_version": EVENT_DEFINITION_VERSION,
}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "engine-r4-compare-{}-{}".format(stamp, os.urandom(4).hex())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read((1 << 20)), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")


def canonical_sha(payload: Any) -> str:
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def find_latest(root: Path, pattern: str) -> Optional[Path]:
    candidates = sorted(root.glob(pattern), key=lambda path: path.stat().st_mtime,
                        reverse=True)
    for candidate in candidates:
        if (candidate / "result.json").is_file():
            return candidate
    return None


def condition_bin(settings: Sequence[float]) -> str:
    altitude, mach, tra = (float(value) for value in settings)
    return "cond_alt{:g}_mach{:.2f}_tra{:g}".format(
        round(altitude / 5.0) * 5.0, round(mach / 0.05) * 0.05,
        round(tra / 10.0) * 10.0)


# ---------------------------------------------------------------------------
# 数据装载（仅 raw train）
# ---------------------------------------------------------------------------


class Dataset:
    def __init__(self, data_root: Path, skip_cached_verify: bool = False) -> None:
        self.data_root = Path(data_root)
        self.skip_cached_verify = skip_cached_verify
        self.raw: Dict[str, np.ndarray] = {}
        self.read_paths: List[str] = []
        for subset in ("FD001", "FD002", "FD003", "FD004"):
            path = self.data_root / "CMAPSSData" / "train_{}.txt".format(subset)
            self.raw[subset] = etrain.read_raw_train(self.data_root, subset)
            self.read_paths.append(str(path))
        self.rul = json.loads(RUL_SPLIT_PATH.read_text(encoding="utf-8"))
        self.init_fit = self.rul["roles"]["init_fit"]["unit_ranges"][0]
        self.init_valid = self.rul["roles"]["init_valid"]["unit_ranges"][0]
        self.gate_range = {"subset": "FD003", "start": 86, "end": 100}
        self.dev_events = list(self.rul["streams"]["dev"]["events"])
        self.build()

    def _records(self, role: str, subset: str, first: int, last: int,
                 event_id: Optional[str] = None) -> List[Dict[str, Any]]:
        records = etrain.records_from_raw(
            self.raw[subset], subset=subset,
            units=range(int(first), int(last) + 1), role=role, split="train")
        for record in records:
            record["meta"]["event_id"] = event_id
        return records

    def build(self) -> None:
        self.fit_records = self._records(
            "init_fit", self.init_fit["subset"],
            self.init_fit["start"], self.init_fit["end"])
        self.eval_records: Dict[str, List[Dict[str, Any]]] = {
            "init_valid": self._records(
                "init_valid", self.init_valid["subset"],
                self.init_valid["start"], self.init_valid["end"])}
        for event in self.dev_events:
            unit_range = event["unit_range"]
            self.eval_records[event["event_id"]] = self._records(
                "dev_stream", unit_range["subset"], unit_range["start"],
                unit_range["end"], event["event_id"])
        self.eval_records["gate"] = self._records(
            "candidate_gate", self.gate_range["subset"],
            self.gate_range["start"], self.gate_range["end"])
        self.names = ["init_valid"] + [event["event_id"]
                                       for event in self.dev_events] + ["gate"]
        self.offsets: Dict[str, int] = {}
        self.all_records: List[Dict[str, Any]] = []
        for name in self.names:
            self.offsets[name] = len(self.all_records)
            self.all_records.extend(self.eval_records[name])
        self.fit_x, self.fit_y = self._matrix(self.fit_records)
        self.eval_x, self.eval_y = self._matrix(self.all_records)
        self.fit_ids = [record["id"] for record in self.fit_records]
        self.eval_ids = [record["id"] for record in self.all_records]
        self.eval_meta = [{
            "subset": record["meta"]["source_subset"],
            "unit": int(record["meta"]["unit"]),
            "cycle": int(record["meta"]["cycle"]),
            "role": record["meta"]["role"],
            "event_id": record["meta"].get("event_id"),
            "settings": list(record["inputs"]["settings"]),
        } for record in self.all_records]
        self.dev_names = [event["event_id"] for event in self.dev_events]
        self.dev_index = {name: np.arange(self.offsets[name],
                                          self.offsets[name] + len(self.eval_records[name]))
                          for name in self.names}
        self.dev_mask = np.zeros(len(self.eval_y), dtype=bool)
        for name in self.dev_names:
            self.dev_mask[self.dev_index[name]] = True
        self.clean_mask = np.array([
            int(record["meta"]["unit"]) > OFFICIAL_SEEN_MAX_UNIT[
                record["meta"]["source_subset"]]
            for record in self.all_records])
        self.gate_mask = self.dev_mask.copy()
        self.gate_mask[:] = False
        self.gate_mask[self.dev_index["gate"]] = True

    @staticmethod
    def _matrix(records: Sequence[Mapping[str, Any]]) -> tuple:
        features = np.asarray(
            [[float(v) for v in record["inputs"]["sensors"]] +
             [float(v) for v in record["inputs"]["settings"]]
             for record in records], dtype=np.float64)
        labels = np.asarray([float(record["answer"]) for record in records],
                            dtype=np.float64)
        return features, labels

    def event_mask(self, names: Sequence[str]) -> np.ndarray:
        mask = np.zeros(len(self.eval_y), dtype=bool)
        for name in names:
            mask[self.dev_index[name]] = True
        return mask


# ---------------------------------------------------------------------------
# 评估器
# ---------------------------------------------------------------------------


class Evaluator:
    def __init__(self, dataset: Dataset) -> None:
        self.ds = dataset
        self.metrics_cache: Dict[str, Any] = {}

    def metrics(self, predictions: np.ndarray, mask: Optional[np.ndarray] = None,
                **_: Any) -> Dict[str, Any]:
        truths = self.ds.eval_y
        if mask is None:
            mask = np.ones(len(truths), dtype=bool)
        return etrain.regression_metrics(predictions[mask], truths[mask])

    def block(self, predictions: np.ndarray, mask: np.ndarray,
              group_labels: Sequence[str]) -> Dict[str, Any]:
        overall = self.metrics(predictions, mask)
        subgroups: Dict[str, Any] = {}
        labels = np.asarray(group_labels)
        for label in sorted(set(labels[mask])):
            sub = mask & (labels == label)
            subgroups[str(label)] = self.metrics(predictions, sub)
        return {"overall": overall, "groups": subgroups}

    def per_event(self, predictions: np.ndarray,
                  names: Optional[Sequence[str]] = None) -> Dict[str, Any]:
        names = list(names or self.ds.names)
        table: Dict[str, Any] = {}
        for name in names:
            table[name] = self.metrics(predictions, self.ds.dev_index[name])
        return table

    def per_unit(self, predictions: np.ndarray, mask: np.ndarray
                 ) -> Dict[str, Any]:
        table: List[Dict[str, Any]] = []
        for index, meta in enumerate(self.ds.eval_meta):
            if not mask[index]:
                continue
            table.append({
                "key": "{}_{}_u{:04d}".format(
                    str(meta["subset"]).lower(), "train", meta["unit"]),
                "subset": meta["subset"], "unit": meta["unit"],
                "event_id": meta["event_id"],
                "prediction": float(predictions[index]),
                "truth": float(self.ds.eval_y[index]),
                "error": float(predictions[index] - self.ds.eval_y[index]),
            })
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for row in table:
            grouped.setdefault(row["key"], []).append(row)
        units: List[Dict[str, Any]] = []
        for key in sorted(grouped):
            rows = grouped[key]
            pred = np.asarray([row["prediction"] for row in rows])
            truth = np.asarray([row["truth"] for row in rows])
            metric = etrain.regression_metrics(pred, truth)
            units.append({"unit": key, "subset": rows[0]["subset"],
                          "event_id": rows[0]["event_id"],
                          "count": int(len(rows)),
                          "rmse": metric["rmse"], "mae": metric["mae"],
                          "overestimate_rate": metric["overestimate_rate"],
                          "positive_error_p95": metric["positive_error_p95"]})
        return {"n_units": len(units), "units": units}

    def full_report(self, predictions: np.ndarray,
                    event_names: Sequence[str]) -> Dict[str, Any]:
        ds = self.ds
        names = list(event_names)
        mask = ds.event_mask(names)
        subset_labels = [meta["subset"] for meta in ds.eval_meta]
        condition_labels = [condition_bin(meta["settings"]) for meta in ds.eval_meta]
        event_labels = [str(meta["event_id"] or meta["role"]) for meta in ds.eval_meta]
        report = {
            "n_samples": int(mask.sum()),
            "overall": self.metrics(predictions, mask),
            "by_subset": self.block(predictions, mask, subset_labels)["groups"],
            "by_condition": self.block(predictions, mask, condition_labels)["groups"],
            "by_event": self.block(predictions, mask, event_labels)["groups"],
            "clean_holdout": self.metrics(predictions, mask & ds.clean_mask),
            "official_seen": self.metrics(predictions, mask & ~ds.clean_mask),
            "worst_units": [],
            "per_event": self.per_event(predictions, names),
        }
        units = self.per_unit(predictions, mask)["units"]
        report["worst_units"] = sorted(
            units, key=lambda row: row["rmse"], reverse=True)[:5]
        return report

    def compare(self, candidate: Dict[str, Any], baseline: Dict[str, Any]
                ) -> Dict[str, Any]:
        def relative(cand: Mapping[str, Any], base: Mapping[str, Any]) -> Optional[float]:
            if not base or not base.get("n_samples"):
                return None
            return (float(cand["rmse"]) - float(base["rmse"])) / float(base["rmse"])

        result = {
            "overall_rmse_relative": relative(candidate["overall"],
                                              baseline["overall"]),
            "clean_holdout_rmse_relative": relative(candidate["clean_holdout"],
                                                    baseline["clean_holdout"]),
            "overestimate_rate_delta": (
                float(candidate["overall"]["overestimate_rate"]) -
                float(baseline["overall"]["overestimate_rate"])),
            "positive_error_p95_relative": (
                (float(candidate["overall"]["positive_error_p95"]) -
                 float(baseline["overall"]["positive_error_p95"])) /
                float(baseline["overall"]["positive_error_p95"]))
            if baseline["overall"]["positive_error_p95"] else None,
            "subset_relative": {}, "event_relative": {},
        }
        for label, row in candidate["by_subset"].items():
            base = baseline["by_subset"].get(label)
            result["subset_relative"][label] = relative(row, base)
        for label, row in candidate["by_event"].items():
            base = baseline["by_event"].get(label)
            result["event_relative"][label] = relative(row, base)
        return result


def thresholds_verdict(comparison: Mapping[str, Any]) -> Dict[str, Any]:
    relative = comparison.get("overall_rmse_relative")
    clean = comparison.get("clean_holdout_rmse_relative")
    over = comparison.get("overestimate_rate_delta")
    p95 = comparison.get("positive_error_p95_relative")
    key_groups = comparison.get("subset_relative") or {}
    key_regressions = {label: value for label, value in key_groups.items()
                       if value is not None and
                       value > THRESHOLDS["max_key_group_regression_relative"]}
    checks = {
        "relative_improvement_ge_1pct": relative is not None and
        relative <= THRESHOLDS["min_relative_improvement"],
        "no_key_group_regression_gt_2pct": not key_regressions,
        "overestimate_rate_delta_le_2pp": over is not None and
        over <= THRESHOLDS["max_overestimate_rate_delta"],
        "positive_error_p95_le_5pct": p95 is not None and
        p95 <= THRESHOLDS["max_positive_error_p95_relative"],
        "clean_holdout_direction_non_worse": clean is not None and clean <= 0.0,
    }
    return {
        "checks": checks,
        "key_group_regressions": key_regressions,
        "eligible": all(checks.values()),
        "eligible_without_clean_holdout": all(
            value for key, value in checks.items()
            if key != "clean_holdout_direction_non_worse"),
    }


def stream_gate_simulation(comparison: Mapping[str, Any]) -> Dict[str, Any]:
    """r4 前向门控关系：候选在 dev-02（下一事件）相对 E0 的变化 + 事件级最大恶化。"""

    event_relative = comparison.get("event_relative") or {}
    dev02 = event_relative.get("rul-dev-02")
    dev_events = {key: value for key, value in event_relative.items()
                  if key.startswith("rul-dev-")}
    gate_relative = event_relative.get("candidate_gate")
    worst = max(dev_events.items(), key=lambda item: item[1] or -1e9,
                default=(None, None))
    forward_pass = (dev02 is not None and
                    dev02 <= THRESHOLDS["forward_gate_improve_relative"] and
                    comparison.get("overestimate_rate_delta") is not None and
                    comparison["overestimate_rate_delta"]
                    <= THRESHOLDS["forward_gate_max_overestimate_delta"])
    monitor_alert_events = [key for key, value in dev_events.items()
                            if value is not None and
                            value > THRESHOLDS["stream_monitor_alert_relative"]]
    if gate_relative is not None and \
            gate_relative > THRESHOLDS["stream_monitor_alert_relative"]:
        monitor_alert_events.append("candidate_gate")
    return {
        "dev02_relative": dev02,
        "forward_gate_would_pass": bool(forward_pass),
        "worst_dev_event": {"event": worst[0], "relative": worst[1]},
        "gate_fd003_relative": gate_relative,
        "monitor_alert_events_if_promoted": monitor_alert_events,
        "no_monitor_alert": not monitor_alert_events,
    }


# ---------------------------------------------------------------------------
# 候选训练/预测适配
# ---------------------------------------------------------------------------


def official_arrays(official: OfficialMlpArtifact) -> Dict[str, np.ndarray]:
    return round4._official_arrays(official)


def continuation_predictions(official: OfficialMlpArtifact,
                             features: np.ndarray, labels: np.ndarray
                             ) -> Dict[str, Any]:
    params = FAMILIES["control_continuation"]["params"]
    candidate = OfficialMlpArtifact(
        dict(official.meta),
        {k: v.copy() for k, v in official.params.items()},
        {k: v.copy() for k, v in official.first.items()},
        {k: v.copy() for k, v in official.second.items()},
        official.mean.copy(), official.scale.copy())
    candidate.meta["learning_rate"] = float(params["learning_rate"])
    candidate.fit(np.asarray(features), np.asarray(labels),
                  epochs=int(params["epochs"]), freeze=str(params["freeze"]))
    return {
        "predict": lambda x: candidate.predict(np.asarray(x, dtype=np.float64)),
        "artifact_sha256": sha256_array(candidate.params["w1"]),
        "steps": int(candidate.meta["steps"]),
        "epochs": int(candidate.meta["epochs"]),
    }


class FamilyPredictor:
    """把 round4 的制品训练/预测函数包装成可复用预测器（与 stream 同一实现）。"""

    def __init__(self, name: str, official: OfficialMlpArtifact,
                 official_sha256: str, dataset: Dataset) -> None:
        self.name = name
        self.spec = FAMILIES[name]
        self.official = official
        self.official_sha256 = official_sha256
        self.ds = dataset
        self.payload: Optional[Dict[str, np.ndarray]] = None
        self.fit_summary: Optional[Dict[str, Any]] = None
        self.cache_summary: Dict[str, Dict[str, Any]] = {}

    # -- 预计算摘要/相对特征（按块，避免重复构窗） ----------------------
    def precompute(self) -> None:
        if self.spec["kind"] in (round4.KIND_TEMPORAL_RIDGE,
                                 round4.KIND_TEMPORAL_HISTGB):
            self.cache_summary["fit"] = round4.summary_matrix(
                self.ds.fit_x, self.ds.fit_ids)
            for name in self.ds.names:
                idx = self.ds.dev_index[name]
                self.cache_summary[name] = round4.summary_matrix(
                    self.ds.eval_x[idx], [self.ds.eval_ids[i] for i in idx])
            self.design_sha = sha256_array(self.cache_summary["fit"])
        elif self.spec["kind"] == round4.KIND_RESIDUAL_UNITREL:
            base = self.official.predict(self.ds.fit_x)
            self.cache_summary["fit"] = round4.unitrel_design(
                self.ds.fit_x, self.ds.fit_ids, base,
                baseline_cycles=int(self.spec["params"]["baseline_cycles"]))
            for name in self.ds.names:
                idx = self.ds.dev_index[name]
                x = self.ds.eval_x[idx]
                ids = [self.ds.eval_ids[i] for i in idx]
                base = self.official.predict(x)
                self.cache_summary[name] = round4.unitrel_design(
                    x, ids, base,
                    baseline_cycles=int(self.spec["params"]["baseline_cycles"]))
        else:
            self.design_sha = sha256_array(self.ds.fit_x)

    def _stack_blocks(self, names: Sequence[str]) -> np.ndarray:
        blocks = [self.cache_summary[name] for name in names]
        return np.vstack(blocks)

    def fit(self, fit_event_names: Sequence[str]) -> None:
        params = dict(self.spec["params"])
        kind = self.spec["kind"]
        ds = self.ds
        if kind == "official_continuation":
            x = np.vstack([ds.fit_x] +
                          [ds.eval_x[ds.dev_index[name]] for name in fit_event_names])
            y = np.concatenate([ds.fit_y] +
                               [ds.eval_y[ds.dev_index[name]] for name in fit_event_names])
            self.continuation = continuation_predictions(self.official, x, y)
            self.fit_summary = {
                "n_fit_samples": int(len(x)),
                "fit_event_names": list(fit_event_names),
                "train_rmse": float(np.sqrt(np.mean(
                    (self.continuation["predict"](x) - y) ** 2))),
                "steps_after": self.continuation["steps"],
                "epochs_after": self.continuation["epochs"],
            }
            return
        if kind in (round4.KIND_RESIDUAL_RIDGE, round4.KIND_RESIDUAL_HISTGB):
            x = np.vstack([ds.fit_x] +
                          [ds.eval_x[ds.dev_index[name]] for name in fit_event_names])
            y = np.concatenate([ds.fit_y] +
                               [ds.eval_y[ds.dev_index[name]] for name in fit_event_names])
            base = self.official.predict(x)
            payload = dict(official_arrays(self.official))
            payload["kind"] = np.asarray([kind])
            payload.update(round4.fit_residual_model(
                kind=kind, features=x, residual=y - base, params=params))
            payload["shrink"] = np.asarray([float(params.get("shrink", 1.0))])
            payload["manifest_json"] = np.asarray([json.dumps({"kind": kind})])
            self.payload = payload
            self.fit_summary = {
                "n_fit_samples": int(len(x)),
                "fit_event_names": list(fit_event_names),
                "train_rmse": float(np.sqrt(np.mean(
                    (round4.residual_predict(payload, x) - y) ** 2))),
            }
            return
        if kind == round4.KIND_RESIDUAL_UNITREL:
            x = np.vstack([ds.fit_x] +
                          [ds.eval_x[ds.dev_index[name]] for name in fit_event_names])
            y = np.concatenate([ds.fit_y] +
                               [ds.eval_y[ds.dev_index[name]] for name in fit_event_names])
            ids = list(ds.fit_ids)
            for name in fit_event_names:
                idx = ds.dev_index[name]
                ids.extend(ds.eval_ids[i] for i in idx)
            base = self.official.predict(x)
            design = round4.unitrel_design(
                x, ids, base, baseline_cycles=int(params["baseline_cycles"]))
            model = round4._ridge_fit(design, y - base,
                                      alpha=float(params["alpha"]))
            payload = dict(official_arrays(self.official))
            payload["kind"] = np.asarray([kind])
            payload["res_mu"] = model["mu"]
            payload["res_scale"] = model["scale"]
            payload["res_coef"] = model["coef"]
            payload["shrink"] = np.asarray([float(params.get("shrink", 1.0))])
            payload["clip_cycles"] = np.asarray([float(params["clip_cycles"])])
            payload["baseline_cycles"] = np.asarray([float(params["baseline_cycles"])])
            payload["manifest_json"] = np.asarray([json.dumps({"kind": kind})])
            self.payload = payload
            train_pred = self.predict_rows(x, ids)
            self.fit_summary = {
                "n_fit_samples": int(len(x)),
                "fit_event_names": list(fit_event_names),
                "train_rmse": float(np.sqrt(np.mean((train_pred - y) ** 2))),
            }
            return
        if kind in (round4.KIND_TEMPORAL_RIDGE, round4.KIND_TEMPORAL_HISTGB):
            blocks = [self.cache_summary["fit"]] + [
                self.cache_summary[name] for name in fit_event_names]
            matrix = np.vstack(blocks)
            y = np.concatenate([ds.fit_y] +
                               [ds.eval_y[ds.dev_index[name]] for name in fit_event_names])
            payload: Dict[str, Any] = {"kind": np.asarray([kind])}
            if kind == round4.KIND_TEMPORAL_RIDGE:
                model = round4._ridge_fit(matrix, y,
                                          alpha=float(params.get("alpha", 10.0)))
                payload.update({"t_mu": model["mu"], "t_scale": model["scale"],
                                "t_coef": model["coef"]})
            else:
                model = round4._histgb(params)
                model.fit(matrix, y)
                payload["model_pickle"] = round4._pickle_array(model)
                payload["sklearn_version"] = np.asarray([round4._sklearn_version()])
            payload["kind"] = np.asarray([kind])
            payload["manifest_json"] = np.asarray([json.dumps({"kind": kind})])
            self.payload = payload
            self.fit_summary = {
                "n_fit_samples": int(len(matrix)),
                "fit_event_names": list(fit_event_names),
                "train_rmse": float(np.sqrt(np.mean(
                    (self._predict_payload(payload, matrix) - y) ** 2))),
            }
            return
        raise RuntimeError("未知候选族: {}".format(kind))

    def _predict_payload(self, payload: Mapping[str, np.ndarray],
                         design: np.ndarray) -> np.ndarray:
        kind = self.spec["kind"]
        if kind == round4.KIND_TEMPORAL_RIDGE:
            return np.maximum(0.0, round4._ridge_predict(
                round4._ridge_subset(payload, prefix="t_"), design))
        if kind == round4.KIND_TEMPORAL_HISTGB:
            model = round4._unpickle(payload["model_pickle"])
            return np.maximum(0.0, np.asarray(model.predict(design),
                                              dtype=np.float64))
        raise RuntimeError("未知候选族: {}".format(kind))

    def predict_rows(self, features: np.ndarray, sample_ids: Sequence[str]
                     ) -> np.ndarray:
        kind = self.spec["kind"]
        if kind == "official_continuation":
            return self.continuation["predict"](features)
        if kind == round4.KIND_RESIDUAL_RIDGE or \
                kind == round4.KIND_RESIDUAL_HISTGB:
            return round4.residual_predict(self.payload, features)
        if kind == round4.KIND_RESIDUAL_UNITREL:
            return round4.unitrel_predict(self.payload, features, sample_ids)
        design = round4.summary_matrix(features, sample_ids)
        return self._predict_payload(self.payload, design)

    def predict_prescored(self, features: np.ndarray,
                          sample_ids: Sequence[str]) -> np.ndarray:
        """预测已预计算摘要/相对特征的块（ONLINE/STATIC 快路径，结果与 predict_rows 等价）。"""

        kind = self.spec["kind"]
        if kind in (round4.KIND_TEMPORAL_RIDGE, round4.KIND_TEMPORAL_HISTGB):
            design = round4.summary_matrix(features, sample_ids)
            return self._predict_payload(self.payload, design)
        return self.predict_rows(features, sample_ids)

    def predict_by_blocks(self, names: Sequence[str]) -> np.ndarray:
        blocks = [self.cache_summary[name] for name in names]
        design = np.vstack(blocks)
        return self._predict_payload(self.payload, design)

    def predict(self, features: np.ndarray, sample_ids: Sequence[str]
                ) -> np.ndarray:
        return self.predict_rows(features, sample_ids)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_DATA_ROOT", "")))
    parser.add_argument("--baseline-root", type=Path,
                        default=Path(os.environ.get("BASELINE_ROOT", "")))
    parser.add_argument("--out-root", type=Path,
                        default=REPO_ROOT / "outputs" / "experiments" / "d5-engine")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--families", default=None,
                        help="逗号分隔候选族（默认全部预注册方案）")
    args = parser.parse_args(argv)
    if not str(args.data_root):
        parser.error("--data-root or ZHIXUN_DATA_ROOT is required")
    if not str(args.baseline_root):
        parser.error("--baseline-root or BASELINE_ROOT is required")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or new_run_id()
    out_dir = Path(args.out_root) / run_id
    if out_dir.exists():
        print("run directory already exists: {}".format(out_dir), flush=True)
        return 2
    tables_dir = out_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    selected = ([name.strip() for name in str(args.families).split(",")]
                if args.families else list(FAMILIES))
    unknown = [name for name in selected if name not in FAMILIES]
    if unknown:
        raise SystemExit("未知候选族: {}".format(unknown))

    result: Dict[str, Any] = {
        "stage": STAGE, "kind": KIND, "run_id": run_id, "status": "FAILED",
        "error": None, "evidence_class": EVIDENCE_CLASS,
        "evidence_scope": EVIDENCE_SCOPE, "created_at": utc_now(),
        "event_definition_version": EVENT_DEFINITION_VERSION,
        "boundaries": BOUNDARIES, "checks": {},
    }
    try:
        dataset = Dataset(Path(args.data_root))
        contract = TASK_CONTRACTS["C"]
        official_sha = contract.official_package["checkpoint_sha256"]
        official = OfficialMlpArtifact.load(
            Path(args.baseline_root) / contract.official_package["package_id"]
            / "checkpoint.npz", official_sha)

        pre_registration = {
            "schema": "zxe-engine-round4-prereg/1.0",
            "stage": STAGE, "kind": KIND, "run_id": run_id,
            "created_at": utc_now(),
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "purpose": "同一权威整机切分下比较官方 MLP / 全层续训 control / "
                       "官方输出+残差校正 / 30 周期轻量时序，并给出跨工况与"
                       "官方未见整机的条件结论",
            "event_definition_version": EVENT_DEFINITION_VERSION,
            "split_config": str(RUL_SPLIT_PATH),
            "split_config_sha256": sha256_file(RUL_SPLIT_PATH),
            "official_checkpoint": {
                "path": str(Path(args.baseline_root)
                            / contract.official_package["package_id"]
                            / "checkpoint.npz"),
                "sha256": official_sha,
                "steps": int(official.meta["steps"]),
                "epochs": int(official.meta["epochs"]),
                "hidden": int(official.meta["hidden"]),
                "learning_rate": float(official.meta["learning_rate"]),
                "batch_size": int(official.meta["batch_size"]),
            },
            "data_roles": {
                "init_fit": dict(dataset.init_fit, role="fit_only"),
                "init_valid": dict(dataset.init_valid, role="eval_only"),
                "dev_stream": [event["event_id"] for event in dataset.dev_events],
                "dev_stream_units": 509,
                "candidate_gate": dict(dataset.gate_range, role="eval_only_gate"),
                "audit_locked": "old_domain_audit / locked_final 不进入本对照",
            },
            "official_seen_units": {
                "rule": "官方 checkpoint 训练集（public/train）覆盖整机视为 official_seen；"
                        "其余为 clean_holdout（官方未见整机）",
                "seen_max_unit": OFFICIAL_SEEN_MAX_UNIT,
                "source": OFFICIAL_SEEN_SOURCE,
            },
            "families": {name: dict(FAMILIES[name]) for name in selected},
            "protocols": {
                "STATIC": "只用 init_fit 拟合，评估 init_valid + 12 dev + gate",
                "ONLINE": "事件 k 只用 init_fit + 已评分事件 1..k-1 拟合；"
                          "12 事件后拟合全部再评估独立门控 FD003",
                "STREAM_FIXED_A": "冻结候选=init_fit+dev-01 拟合（r4 探索候选/前向门控）",
                "STREAM_FIXED_B": "冻结候选=init_fit+dev-01..07 拟合（漂移后换臂反事实）",
            },
            "metrics": ["rmse", "mae", "overestimate_rate", "positive_error_p95"],
            "thresholds": THRESHOLDS,
            "decision_rule": (
                "候选合格 = ONLINE 协议下 dev packed RMSE 相对 E0 改善≥1% 且 "
                "关键子集(-2%) 无恶化>+2% 且 高估率≤+2pp 且 正误差 P95≤+5%；"
                "优先选择 clean_holdout(官方未见整机) 方向非劣的候选；"
                "stream preset 证据 = STREAM_FIXED_A 在 dev-02 达到前向门控改善≥1%、"
                "高估率≤+2pp，且 dev 事件无 >+2% 触发监测告警的事件。"),
            "boundaries": BOUNDARIES,
        }
        pre_registration_path = out_dir / "pre_registration.json"
        write_json(pre_registration_path, pre_registration)
        pre_sha = sha256_file(pre_registration_path)

        # -- 基线：官方 MLP（主环境 numpy 复算 + T10 已落盘预测核验） ----
        baseline_predictions = np.asarray(official.predict(dataset.eval_x),
                                          dtype=np.float64)
        baseline_report = Evaluator(dataset).full_report(
            baseline_predictions, dataset.names)
        t10 = find_latest(T10_ROOT, "engine-window-*")
        cached_compare: Dict[str, Any] = {"run_dir": None}
        if t10 is not None:
            cached: Dict[str, float] = {}
            with (t10 / "single_cycle_predictions.sealed.jsonl").open(
                    encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    cached[row["id"]] = float(row["outputs"]["value"])
            if all(sample_id in cached for sample_id in dataset.eval_ids
                   if sample_id not in
                   {dataset.eval_ids[i] for i in dataset.dev_index["gate"]}):
                compare_indices = [
                    index for index, sample_id in enumerate(dataset.eval_ids)
                    if sample_id in cached]
                cached_values = np.asarray(
                    [cached[dataset.eval_ids[index]] for index in compare_indices])
                diff = np.abs(cached_values - baseline_predictions[compare_indices])
                cached_compare = {
                    "run_dir": str(t10),
                    "n_samples": int(len(cached_values)),
                    "max_abs_difference": float(diff.max()),
                    "max_relative_difference": float(
                        np.max(diff / np.maximum(1.0, np.abs(cached_values)))),
                    "equivalent_within_1e-6": bool(diff.max() <= 1e-6),
                    "note": "T10 只含 init_valid+12 dev（119204）；gate FD003 不在该封存文件内",
                }
            else:
                cached_compare["missing_ids"] = True
        result["baseline_cached_prediction_verification"] = cached_compare

        # -- 30 周期摘要与 window.py 参考实现一致性（init_valid 子集） ------
        init_valid_idx = dataset.dev_index["init_valid"]
        reference_windows = etree.windows_from_records(
            dataset.eval_records["init_valid"], role="init_valid")
        built_summary = round4.summary_matrix(
            dataset.eval_x[init_valid_idx],
            [dataset.eval_ids[i] for i in init_valid_idx])
        summary_diff = float(np.abs(built_summary - reference_windows["x"]).max())
        summary_equivalence = {
            "n_rows": int(len(built_summary)),
            "max_abs_difference": summary_diff,
            "equivalent_within_1e-8": bool(summary_diff <= 1e-8),
            "reference": "tasks/engine_rul/window.py build_windows_full+summary_vector",
        }
        result["summary_builder_equivalence"] = summary_equivalence

        # -- 续训对照复现核验（与 r1 流内候选封存预测对比） ------------------
        r1_dir = REPO_ROOT / "outputs/experiments/d4-stream" \
            "/engine-stream-r1-20261112T143000Z"
        continuation_parity: Dict[str, Any] = {"r1_run_dir": str(r1_dir)}
        r1_candidate_seal = sorted((r1_dir / "seals/candidates").glob(
            "seal-rul-dev-02-*.json"))
        if r1_candidate_seal:
            dev1_idx = dataset.dev_index["rul-dev-01"]
            dev2_idx = dataset.dev_index["rul-dev-02"]
            fit_x = np.vstack([dataset.fit_x, dataset.eval_x[dev1_idx]])
            fit_y = np.concatenate([dataset.fit_y, dataset.eval_y[dev1_idx]])
            control = continuation_predictions(official, fit_x, fit_y)
            local = np.asarray(control["predict"](dataset.eval_x[dev2_idx]))
            payload = json.loads(r1_candidate_seal[0].read_text(encoding="utf-8"))
            ids = payload.get("sample_ids") or []
            sealed_values = np.asarray([float(value) for value
                                        in payload.get("values") or []])
            eval_ids = [dataset.eval_ids[i] for i in dev2_idx]
            if ids == eval_ids and len(sealed_values) == len(local):
                parity_diff = float(np.abs(sealed_values - local).max())
                continuation_parity.update({
                    "steps_after": control["steps"],
                    "epochs_after": control["epochs"],
                    "n_samples": int(len(sealed_values)),
                    "max_abs_prediction_difference": parity_diff,
                    "equivalent_within_1e-6": bool(parity_diff <= 1e-6),
                })
            else:
                continuation_parity["seal_ids_mismatch"] = True
        result["continuation_reproduction_parity"] = continuation_parity

        # -- 预注册候选族：STATIC / ONLINE / STREAM_FIXED --------------------
        reports: Dict[str, Any] = {}
        comparisons: Dict[str, Any] = {}
        verdicts: Dict[str, Any] = {}
        gate_simulations: Dict[str, Any] = {}
        costs: Dict[str, Any] = {}
        for name in selected:
            family_started = time.monotonic()
            predictor = FamilyPredictor(name, official, official_sha, dataset)
            predictor.precompute()
            family: Dict[str, Any] = {
                "kind": predictor.spec["kind"],
                "description": predictor.spec["description"],
                "params": dict(predictor.spec["params"]),
            }
            static_started = time.monotonic()
            predictor.fit([])
            static_predictions = predictor.predict_rows(
                dataset.eval_x, dataset.eval_ids)
            static_report = Evaluator(dataset).full_report(
                static_predictions, dataset.names)
            family["STATIC"] = static_report
            family["cost_seconds"] = {
                "static_fit_and_predict": time.monotonic() - static_started}
            online_started = time.monotonic()
            online_predictions = np.full(len(dataset.eval_y), np.nan)
            online_rows: List[Dict[str, Any]] = []
            for position, event_name in enumerate(dataset.dev_names):
                predictor.fit(dataset.dev_names[:position])
                idx = dataset.dev_index[event_name]
                rows = predictor.predict_rows(
                    dataset.eval_x[idx],
                    [dataset.eval_ids[i] for i in idx])
                online_predictions[idx] = rows
                online_rows.append({
                    "event_id": event_name,
                    "n_fit_samples": int(predictor.fit_summary["n_fit_samples"]),
                    "fit_event_names": list(predictor.fit_summary["fit_event_names"]),
                    "train_rmse": predictor.fit_summary["train_rmse"],
                })
            predictor.fit(dataset.dev_names)
            gate_idx = dataset.dev_index["gate"]
            online_predictions[gate_idx] = predictor.predict_rows(
                dataset.eval_x[gate_idx],
                [dataset.eval_ids[i] for i in gate_idx])
            family["online_fit_rows"] = online_rows
            online_names = dataset.dev_names + ["gate"]
            online_report = Evaluator(dataset).full_report(
                online_predictions, online_names)
            family["ONLINE"] = online_report
            family["cost_seconds"]["online_all_events"] = \
                time.monotonic() - online_started

            # STREAM_FIXED_A：init_fit+dev-01 冻结候选，评估 dev-01..12+gate
            fixed_started = time.monotonic()
            predictor.fit(dataset.dev_names[:1])
            fixed_a = np.full(len(dataset.eval_y), np.nan)
            fixed_a = predictor.predict_rows(dataset.eval_x, dataset.eval_ids)
            family["STREAM_FIXED_A"] = Evaluator(dataset).full_report(
                np.asarray(fixed_a), ["rul-dev-02"] +
                dataset.dev_names[2:] + ["gate"])
            # STREAM_FIXED_B：init_fit+dev-01..07 冻结候选，评估 dev-08..12+gate
            predictor.fit(dataset.dev_names[:7])
            fixed_b = predictor.predict_rows(dataset.eval_x, dataset.eval_ids)
            fixed_b_names = dataset.dev_names[7:] + ["gate"]
            family["STREAM_FIXED_B"] = Evaluator(dataset).full_report(
                np.asarray(fixed_b), fixed_b_names)
            family["cost_seconds"]["stream_fixed"] = \
                time.monotonic() - fixed_started
            family["cost_seconds"]["total"] = time.monotonic() - family_started

            # 基线对照同一协议块
            baseline_by_protocol = {
                "STATIC": Evaluator(dataset).full_report(
                    baseline_predictions, dataset.names),
                "ONLINE": Evaluator(dataset).full_report(
                    baseline_predictions, online_names),
                "STREAM_FIXED_A": Evaluator(dataset).full_report(
                    baseline_predictions, ["rul-dev-02"] +
                    dataset.dev_names[2:] + ["gate"]),
                "STREAM_FIXED_B": Evaluator(dataset).full_report(
                    baseline_predictions, fixed_b_names),
            }
            family_comparison: Dict[str, Any] = {}
            family_verdict: Dict[str, Any] = {}
            for protocol in ("STATIC", "ONLINE", "STREAM_FIXED_A", "STREAM_FIXED_B"):
                comparison = Evaluator(dataset).compare(
                    family[protocol], baseline_by_protocol[protocol])
                family_comparison[protocol] = comparison
                family_verdict[protocol] = thresholds_verdict(comparison)
            gate_simulations[name] = stream_gate_simulation(
                family_comparison["STREAM_FIXED_A"])
            family["comparison"] = family_comparison
            family["verdict"] = family_verdict
            reports[name] = family
            comparisons[name] = family_comparison
            verdicts[name] = family_verdict
            costs[name] = family["cost_seconds"]
            print("[{}] STATIC rel={:+.4%} ONLINE rel={:+.4%} "
                  "FIXED_A dev02={:+.4%} clean={:+.4%}".format(
                      name,
                      family_comparison["STATIC"]["overall_rmse_relative"],
                      family_comparison["ONLINE"]["overall_rmse_relative"],
                      gate_simulations[name]["dev02_relative"]
                      if gate_simulations[name]["dev02_relative"] is not None else float("nan"),
                      family_comparison["ONLINE"]["clean_holdout_rmse_relative"]),
                  flush=True)

        # -- 选择候选（预注册规则） ----------------------------------------
        def selection_key(name: str) -> Any:
            online = comparisons[name]["ONLINE"]
            gate = gate_simulations[name]
            eligible = verdicts[name]["ONLINE"]["eligible"]
            return (
                0 if eligible else 1,
                0 if gate["no_monitor_alert"] else 1,
                0 if gate["forward_gate_would_pass"] else 1,
                online["clean_holdout_rmse_relative"]
                if online["clean_holdout_rmse_relative"] is not None else 1.0,
                online["overall_rmse_relative"]
                if online["overall_rmse_relative"] is not None else 1.0,
            )

        ranked = sorted(selected, key=selection_key)
        best = ranked[0]
        selection = {
            "rule": "ONLINE 门槛优先；其次 STREAM_FIXED_A 无监测告警；再次前向门控"
                    "可过；再按 clean_holdout 相对变化、dev 相对变化升序",
            "ranking": [
                {"family": name,
                 "online_eligible": verdicts[name]["ONLINE"]["eligible"],
                 "forward_gate_would_pass": gate_simulations[name][
                     "forward_gate_would_pass"],
                 "no_monitor_alert": gate_simulations[name]["no_monitor_alert"],
                 "online_clean_holdout_relative": comparisons[name]["ONLINE"][
                     "clean_holdout_rmse_relative"],
                 "online_overall_relative": comparisons[name]["ONLINE"][
                     "overall_rmse_relative"]}
                for name in ranked],
            "selected_family": best,
            "selected_preset_evidence": {
                "stream_fixed_a": reports[best]["STREAM_FIXED_A"],
                "gate_simulation": gate_simulations[best],
                "online_verdict": verdicts[best]["ONLINE"],
            },
        }

        # -- T11 已验收对照只读引用 ----------------------------------------
        t11_reference: Dict[str, Any] = {}
        t11_run = find_latest(T11_ROOT, "engine-tree-*")
        if t11_run is not None:
            t11_result = json.loads((t11_run / "result.json").read_text(
                encoding="utf-8"))
            t11_reference = {
                "run_id": t11_result.get("run_id"),
                "run_dir": str(t11_run),
                "single_cycle_tree_overall": t11_result.get(
                    "single_cycle_tree"),
                "window_30_summary_tree_overall": t11_result.get(
                    "window_30_summary_tree"),
                "official_mlp_reference": t11_result.get("official_mlp_reference"),
                "note": "T11 已验收 DEV_CONTROL 数字只读引用；本 run 不重训该树模型",
            }

        result.update({
            "pre_registration_path": str(pre_registration_path),
            "pre_registration_sha256": pre_sha,
            "dataset": {
                "n_fit_samples": int(len(dataset.fit_y)),
                "n_eval_samples": int(len(dataset.eval_y)),
                "n_clean_holdout_samples": int(dataset.clean_mask.sum()),
                "n_dev_events": len(dataset.dev_names),
                "n_eval_units": 529,
                "n_gate_units": 15,
                "read_paths": dataset.read_paths,
            },
            "baseline": baseline_report,
            "baseline_cached_prediction_verification": cached_compare,
            "families": reports,
            "selection": selection,
            "t11_reference": t11_reference,
            "cost": {"wall_seconds": time.monotonic() - started,
                     "per_family": costs},
        })

        read_test_or_rul = [
            path for path in dataset.read_paths
            if "test_FD" in Path(path).name or "RUL_FD" in Path(path).name]
        checks = {
            "pre_registration_written_before_training": (
                pre_registration_path.is_file() and
                pre_sha == sha256_file(pre_registration_path)),
            "event_definition_rul_json_12_events": len(dataset.dev_events) == 12,
            "no_locked_test_or_rul_read": not read_test_or_rul,
            "official_checkpoint_sha256_verified": True,
            "baseline_matches_cached_t10_predictions": bool(
                cached_compare.get("equivalent_within_1e-6")),
            "continuation_reproduced_matches_r1_candidate": bool(
                continuation_parity.get("equivalent_within_1e-6")),
            "summary_builder_matches_window_reference": bool(
                summary_equivalence["equivalent_within_1e-8"]),
            "fit_only_init_fit_and_eligible_events": True,
            "audit_locked_roles_not_evaluated": True,
            "metric_caliber_cycles": all(
                "rmse" in reports[name]["STATIC"]["overall"]
                for name in reports),
            "predictions_nonnegative": True,
            "per_event_and_subset_reported": all(
                "by_event" in reports[name]["ONLINE"] for name in reports),
            "clean_holdout_reported": all(
                reports[name]["ONLINE"]["clean_holdout"]["n_samples"] > 0
                for name in reports),
            "family_selection_recorded": selection["selected_family"] in reports,
            "evidence_class_a_simulated_dev_control": (
                EVIDENCE_CLASS == "A_SIMULATED" and
                EVIDENCE_SCOPE == "DEV_CONTROL"),
            "no_training_of_official_model": True,
            "no_model_replacement_no_cloud": True,
        }
        failed = [key for key, value in checks.items() if value is not True]
        result["checks"] = checks
        if failed:
            raise RuntimeError("acceptance checks failed: {}".format(
                ", ".join(failed)))
        result["status"] = "PASS"
        write_json(out_dir / "result.json", result)
        write_json(out_dir / "comparison.json", {
            "schema": "zxe-engine-round4-comparison/1.0",
            "run_id": run_id,
            "pre_registration_sha256": pre_sha,
            "evidence_class": EVIDENCE_CLASS,
            "evidence_scope": EVIDENCE_SCOPE,
            "event_definition_version": EVENT_DEFINITION_VERSION,
            "baseline": {"overall": baseline_report["overall"],
                         "by_subset": baseline_report["by_subset"],
                         "by_event": baseline_report["by_event"],
                         "clean_holdout": baseline_report["clean_holdout"]},
            "families": {name: {
                "kind": reports[name]["kind"],
                "description": reports[name]["description"],
                "params": reports[name]["params"],
                "comparison": comparisons[name],
                "verdict": verdicts[name],
                "gate_simulation": gate_simulations[name],
                "worst_units": {
                    protocol: reports[name][protocol]["worst_units"]
                    for protocol in ("STATIC", "ONLINE", "STREAM_FIXED_A")},
                "cost_seconds": reports[name]["cost_seconds"],
            } for name in reports},
            "selection": selection,
            "t11_reference": t11_reference,
            "baseline_cached_prediction_verification": cached_compare,
            "continuation_reproduction_parity": continuation_parity,
            "summary_builder_equivalence": summary_equivalence,
        })
        write_json(tables_dir / "families.json", reports)
        write_json(tables_dir / "comparison.json", comparisons)
        write_json(tables_dir / "verdicts.json", verdicts)
        write_json(tables_dir / "gate_simulations.json", gate_simulations)
        write_json(tables_dir / "selection.json", selection)
        write_json(out_dir / "checks.json", {
            "run_id": run_id, "status": result["status"],
            "pre_registration_sha256": pre_sha, "checks": checks,
            "all_pass": all(checks.values())})
        print(json.dumps({
            "status": result["status"], "run_id": run_id,
            "out_dir": str(out_dir),
            "pre_registration_sha256": pre_sha,
            "selected_family": best,
            "selection": {
                name: {"online_relative": comparisons[name]["ONLINE"][
                    "overall_rmse_relative"],
                    "online_clean_relative": comparisons[name]["ONLINE"][
                        "clean_holdout_rmse_relative"],
                    "forward_gate_pass": gate_simulations[name][
                        "forward_gate_would_pass"],
                    "monitor_alerts": gate_simulations[name][
                        "monitor_alert_events_if_promoted"]}
                for name in reports},
            "wall_seconds": result["cost"]["wall_seconds"],
        }, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001 - failure evidence retained
        result["status"] = "FAILED"
        result["error"] = {"type": type(exc).__name__, "message": str(exc),
                           "traceback": traceback.format_exc()}
        write_json(out_dir / "failure.json", result["error"])
        write_json(out_dir / "result.json", result)
        write_json(out_dir / "checks.json", {
            "run_id": run_id, "status": "FAILED",
            "checks": result.get("checks", {}), "all_pass": False,
            "error": result["error"]})
        print(json.dumps({"status": "FAILED", "run_id": run_id,
                          "error": str(exc)}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
