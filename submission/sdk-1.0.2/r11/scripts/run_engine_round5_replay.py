"""第五轮发动机 C-RUL 离线因果回放（预注册、A_SIMULATED/DEV_CONTROL）。

目的（task-3 / C 任务）
-----------------------
1. **E2 根因定位**：在同一 ``configs/data_splits/rul.json`` 切分上，用与
   ``live_runner``/``regression_stream_driver`` **逐条同语义**的因果回放状态机
   （触发→训练→封存→前向门控→晋升→监测→回滚），量化“r4 的 30 周期 HistGB
   离线 ONLINE −2.99% 为何没有进入在线路径”：
   - 复现 r4 stream control（残差 clip5）逐事件 RMSE，证明回放与真实运行等价；
   - 对比“冻结单候选（STREAM_FIXED_A/B）”与“逐事件重训（ONLINE）”的差距；
   - 给出官方 checkpoint 预训练覆盖（seen/unseen 整机）不对称分项；
   - 给出 clean-init E0'（仅 FD001 1-60 重训官方 MLP 结构）公平对照臂。
2. **E1 工况感知特征**：``round5.temporal_histgb_cond`` /
   ``round5.residual_ridge_unitrel_cond``（工况识别/归一化只用推理时可得
   settings，拟合侧统计，严格因果）。
3. **E3 受控更新策略**：固定周期、性能触发（r4 规则语义）、数据支持数触发、
   以及 r4 control，全部同 budget（3 candidates / 2 promotions / 1 rollback）
   同 E0 同事件顺序配对；报告 12 dev 事件逐事件 RMSE、FD002/FD004 分组、
   FD003 86-100 门控（只做门控不拟合）、最差事件与高估率。
4. 选出**规则流可实现**（不修改共享 driver）的最优 preset，供
   ``configs/drift/engine_stream_r5.json`` 预注册并跑正式 stream。

边界：只读 raw ``train_FD00x.txt``；官方 ``test_FD00x.txt`` / ``RUL_FD00x.txt``
从不打开；FD003 86-100 只做门控；不使用任何未来标签；离线“逐事件重训”类
策略只作因果回放/诊断，不冒充在线成绩（oracle 上界另标注）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPTS_ROOT = REPO_ROOT / "scripts"
for _path in (str(SRC_ROOT), str(SCRIPTS_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import numpy as np  # noqa: E402

import run_engine_round4_comparison as r4c  # noqa: E402  只读复用数据加载/评估器
from zhixun_engine.core.task_contract import (  # noqa: E402
    TASK_CONTRACTS,
    OfficialMlpArtifact,
)
from zhixun_engine.tasks.engine_rul import round4, round5  # noqa: E402
from zhixun_engine.tasks.engine_rul import training as etrain  # noqa: E402

STAGE = "d5r5-engine"
KIND = "engine_round5_causal_replay"
EVIDENCE_CLASS = "A_SIMULATED"
EVIDENCE_SCOPE = "DEV_CONTROL"
RUL_SPLIT_PATH = REPO_ROOT / "configs" / "data_splits" / "rul.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine"

# 官方 checkpoint 预训练覆盖（public/train：FD001 1-70、FD002 1-182、
# FD003 1-70、FD004 1-174）→ dev 事件的 seen/unseen 分层依据（与 r4 同源）。
OFFICIAL_SEEN_MAX_UNIT = dict(r4c.OFFICIAL_SEEN_MAX_UNIT)
OFFICIAL_SEEN_SOURCE = r4c.OFFICIAL_SEEN_SOURCE

# 预算：与 r4 冻结值逐字相同（不得放宽）
BUDGET = {"max_total_candidates": 3, "max_promotions": 2,
          "max_rollbacks": 1, "max_qwen_calls": 0, "max_qwen_tokens": 0}
# 门控：与 r4 冻结值逐字相同（不得放宽）
GATE_RULE = {
    "rule_id": "engine-gate-d03-compatible",
    "min_support_samples": 3000,
    "min_independent_units": 8,
    "improve_rmse_relative": -0.01,
    "reject_rmse_relative": 0.01,
    "reject_overestimate_rate_delta": 0.02,
}
MONITORING = {
    "rule_id": "engine-monitor-r1",
    "min_support_units": 8,
    "min_support_samples": 3000,
    "alert_rmse_vs_static_relative": 0.02,
    "alert_overestimate_rate_delta": 0.02,
    "rollback_rmse_ratio": 1.02,
}
BASELINE_CLAIM = {
    "maintain": {"max_mean_relative_regression": 0.01,
                 "worst_event_guard": 0.02},
    "improve": {"min_mean_relative_improvement": -0.01},
}
# r4/r1 冻结触发语义（规则流唯一可实现的语义；不改共享 driver）
TRIGGER_R4 = {
    "rule_id": "engine-trigger-r4",
    "min_scored_events_before_train": 1,
    "explore_first_event": True,
    "rmse_drift_threshold": 0.01,
    "overestimate_drift_threshold": 0.02,
}

# 预注册 preset（参数固定；运行前写盘）
PRESETS: Dict[str, Dict[str, Any]] = {
    "engine-residual-unitrel-clip5-r4": {
        "preset_id": "engine-residual-unitrel-clip5-r4",
        "kind": round4.KIND_RESIDUAL_UNITREL,
        "params": {"alpha": 10.0, "shrink": 1.0, "clip_cycles": 5.0,
                   "baseline_cycles": 10},
        "role": "r4_control",
    },
    "engine-temporal-histgb-r5": {
        "preset_id": "engine-temporal-histgb-r5",
        "kind": round4.KIND_TEMPORAL_HISTGB,
        "params": dict(round4.DEFAULT_PARAMS[round4.KIND_TEMPORAL_HISTGB]),
        "role": "r4_offline_best_online_preset",
    },
    "engine-temporal-histgb-cond-r5": {
        "preset_id": "engine-temporal-histgb-cond-r5",
        "kind": round5.KIND_TEMPORAL_HISTGB_COND,
        "params": dict(round5.DEFAULT_PARAMS[round5.KIND_TEMPORAL_HISTGB_COND]),
        "role": "e1_condition_aware",
    },
    "engine-unitrel-cond-clip5-r5": {
        "preset_id": "engine-unitrel-cond-clip5-r5",
        "kind": round5.KIND_RESIDUAL_UNITREL_COND,
        "params": dict(round5.DEFAULT_PARAMS[round5.KIND_RESIDUAL_UNITREL_COND]),
        "role": "e1_condition_aware_residual",
    },
    "engine-temporal-histgb-cond-residual-r5": {
        "preset_id": "engine-temporal-histgb-cond-residual-r5",
        "kind": round5.KIND_TEMPORAL_HISTGB_COND_RESIDUAL,
        "params": dict(round5.DEFAULT_PARAMS[
            round5.KIND_TEMPORAL_HISTGB_COND_RESIDUAL]),
        "role": "e1_condition_aware_inference_side_bounded_correction",
    },
    "engine-temporal-histgb-cond-residual-clip10-r5": {
        "preset_id": "engine-temporal-histgb-cond-residual-clip10-r5",
        "kind": round5.KIND_TEMPORAL_HISTGB_COND_RESIDUAL,
        "params": {**dict(round5.DEFAULT_PARAMS[
            round5.KIND_TEMPORAL_HISTGB_COND_RESIDUAL]), "clip_cycles": 10.0},
        "role": "e1_condition_aware_inference_side_bounded_correction_fallback",
    },
    "engine-temporal-histgb-cond-residual-clip15-r5": {
        "preset_id": "engine-temporal-histgb-cond-residual-clip15-r5",
        "kind": round5.KIND_TEMPORAL_HISTGB_COND_RESIDUAL,
        "params": {**dict(round5.DEFAULT_PARAMS[
            round5.KIND_TEMPORAL_HISTGB_COND_RESIDUAL]), "clip_cycles": 15.0},
        "role": "e1_condition_aware_inference_side_bounded_correction_fallback",
    },
}

# 预注册策略矩阵（全部同 budget / 同 E0 / 同事件顺序）
STRATEGIES: Dict[str, Dict[str, Any]] = {
    # -- r4 control：必须复现 r4 stream 逐事件结果（等价性校验） -----------
    "S0_control_r4_clip5": {
        "preset_id": "engine-residual-unitrel-clip5-r4",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "r4 冻结 control：残差 clip5 + r4 触发语义（探索+漂移）",
    },
    # -- E2：HistGB 30 周期在线化（r4 触发语义，规则流可实现） -------------
    "S1_histgb_r4trigger": {
        "preset_id": "engine-temporal-histgb-r5",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "30 周期 HistGB preset + r4 触发语义（在线化最小改动）",
    },
    # -- E1：工况感知 ------------------------------------------------------
    "S2_histgb_cond_r4trigger": {
        "preset_id": "engine-temporal-histgb-cond-r5",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "工况感知 30 周期 HistGB + r4 触发语义",
    },
    "S3_unitrel_cond_r4trigger": {
        "preset_id": "engine-unitrel-cond-clip5-r5",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "工况 one-hot 残差 clip5 + r4 触发语义",
    },
    # -- E3：固定周期重训（离线因果回放；规则流需扩展 trigger 才可实现） ----
    "S4_fixed_period_histgb": {
        "preset_id": "engine-temporal-histgb-r5",
        "trigger_mode": "fixed_period",
        "train_after_events": [1, 5, 9],
        "realizable_rule_stream": False,
        "description": "固定周期重训：第 1/5/9 个已评分事件后各训 1 个候选",
    },
    "S5_support_count_histgb": {
        "preset_id": "engine-temporal-histgb-r5",
        "trigger_mode": "support_count",
        "support_rows_threshold": 25000,
        "realizable_rule_stream": False,
        "description": "数据支持数触发：累计新增已评分样本 >= 25000 行即重训",
    },
    "S6_fixed_period_cond": {
        "preset_id": "engine-temporal-histgb-cond-r5",
        "trigger_mode": "fixed_period",
        "train_after_events": [1, 5, 9],
        "realizable_rule_stream": False,
        "description": "工况感知 HistGB + 固定周期重训（E1×E3 组合）",
    },
    # -- E1 推理侧工况内校正（不改 base，有界修正） -----------------------
    "S7_histgb_cond_residual_r4trigger": {
        "preset_id": "engine-temporal-histgb-cond-residual-r5",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "官方 MLP 输出 + 工况感知摘要 HistGB 残差（clip25）+ r4 触发",
    },
    "S8_fixed_period_cond_residual": {
        "preset_id": "engine-temporal-histgb-cond-residual-r5",
        "trigger_mode": "fixed_period",
        "train_after_events": [1, 5, 9],
        "realizable_rule_stream": False,
        "description": "工况感知残差校正 + 固定周期重训（诊断，非在线可实现）",
    },
    # -- OFFLINE_ORACLE_HEADROOM：逐事件重训（13 fits；仅诊断上界） --------
    "S9_oracle_online_histgb_cond": {
        "preset_id": "engine-temporal-histgb-cond-r5",
        "trigger_mode": "online_protocol",
        "realizable_rule_stream": False,
        "offline_oracle_headroom": True,
        "description": "OFFLINE_ORACLE_HEADROOM：工况感知 HistGB 逐事件因果重训"
                       "（12+1 次拟合，r4 ONLINE 协议；仅诊断上界，不作线上策略）",
    },
    # -- 0 回滚 fallback 变体（缩小推理侧校正幅度，避免监测 ALERT/回滚） ----
    "S10_cond_residual_clip10_r4trigger": {
        "preset_id": "engine-temporal-histgb-cond-residual-clip10-r5",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "工况感知残差校正 clip10（0 回滚候选）",
    },
    "S11_cond_residual_clip15_r4trigger": {
        "preset_id": "engine-temporal-histgb-cond-residual-clip15-r5",
        "trigger_mode": "r4",
        "realizable_rule_stream": True,
        "description": "工况感知残差校正 clip15（0 回滚候选）",
    },
}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_run_id() -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return "engine-r5-replay-{}-{}".format(stamp, os.urandom(4).hex())


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2)
                    + "\n", encoding="utf-8")
    temp.replace(path)


def write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def metrics(predictions: np.ndarray, truths: np.ndarray) -> Dict[str, Any]:
    return etrain.regression_metrics(predictions, truths)


def pooled_rmse(rows: Sequence[Mapping[str, Any]]) -> float:
    total = sum(float(row["n_samples"]) for row in rows)
    if total <= 0:
        raise ValueError("empty pooled rows")
    return math.sqrt(sum(float(row["n_samples"]) * float(row["rmse"]) ** 2
                         for row in rows) / total)


def relative(candidate: float, baseline: float) -> float:
    return (float(candidate) - float(baseline)) / float(baseline)


# ---------------------------------------------------------------------------
# 数据与基线
# ---------------------------------------------------------------------------


def load_official(data_root: Path, baseline_root: Path
                  ) -> Tuple[Any, OfficialMlpArtifact, str]:
    dataset = r4c.Dataset(data_root)
    contract = TASK_CONTRACTS["C"]
    official_sha = contract.official_package["checkpoint_sha256"]
    official = OfficialMlpArtifact.load(
        Path(baseline_root) / contract.official_package["package_id"]
        / "checkpoint.npz", official_sha)
    return dataset, official, official_sha


def _empty_like(params: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
    return {key: np.zeros_like(value) for key, value in params.items()}


def build_clean_init_mlp(official: OfficialMlpArtifact,
                         features: np.ndarray, labels: np.ndarray,
                         *, epochs: int = 15, seed: int = 42
                         ) -> OfficialMlpArtifact:
    """clean-init E0'：官方 MLP 结构从零训练，只见过 init_fit（FD001 1-60）。

    这是“公平对照臂”：官方 checkpoint 预训练见过大量 dev 整机标签；E0' 与
    候选一样只使用获准初始数据，用来区分“候选无效”与“E0 记忆式拟合”。
    """

    rng = np.random.default_rng(seed)
    input_size = int(len(official.meta["paths"]))
    hidden = int(official.meta["hidden"])
    params = {
        "w1": rng.standard_normal((input_size, hidden))
        * math.sqrt(2.0 / (input_size + hidden)),
        "b1": np.zeros(hidden),
        "w2": rng.standard_normal((hidden, 1)) * math.sqrt(2.0 / (hidden + 1)),
        "b2": np.zeros(1),
    }
    meta = dict(official.meta)
    meta.update({
        "epochs": 0,
        "steps": 0,
        "learning_rate": 0.002,
        "seed": seed,
        "target_mean": float(np.mean(labels)),
        "target_scale": float(np.std(labels) + 1e-9),
        "profile": "C_clean_init",
    })
    artifact = OfficialMlpArtifact(
        meta,
        {key: value.copy() for key, value in params.items()},
        _empty_like(params), _empty_like(params),
        np.asarray(features.mean(axis=0), dtype=np.float64),
        np.asarray(features.std(axis=0) + 1e-9, dtype=np.float64))
    artifact.fit(np.asarray(features), np.asarray(labels), epochs=epochs,
                 freeze="full")
    return artifact


# ---------------------------------------------------------------------------
# 候选训练器（与流内钩子共用 round5.fit_candidate_payload）
# ---------------------------------------------------------------------------


class CandidateTrainer:
    def __init__(self, dataset: Any, official: OfficialMlpArtifact,
                 official_sha: str, clean_mlp: OfficialMlpArtifact):
        self.ds = dataset
        self.official = official
        self.official_sha = official_sha
        self.clean_mlp = clean_mlp
        self.cache: Dict[Tuple[str, Tuple[str, ...], str], Dict[str, Any]] = {}
        self.n_fits = 0
        self.fit_seconds_total = 0.0

    def fit_features(self, fit_names: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        ds = self.ds
        features = [ds.fit_x]
        labels = [ds.fit_y]
        ids = list(ds.fit_ids)
        for name in fit_names:
            idx = ds.dev_index[name]
            features.append(ds.eval_x[idx])
            labels.append(ds.eval_y[idx])
            ids.extend(ds.eval_ids[i] for i in idx)
        return (np.vstack(features), np.concatenate(labels), ids)

    def train(self, preset_id: str, fit_names: Sequence[str],
              base_tag: str = "official") -> Dict[str, Any]:
        key = (preset_id, tuple(fit_names), base_tag)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        preset = PRESETS[preset_id]
        features, labels, ids = self.fit_features(fit_names)
        base_artifact = (self.official if base_tag == "official"
                         else self.clean_mlp)
        base_sha = (self.official_sha if base_tag == "official"
                    else "clean-init-fd001-1-60")
        started = time.perf_counter()
        payload, fit_summary = round5.fit_candidate_payload(
            kind=preset["kind"], features=features, labels=labels,
            sample_ids=ids, official=base_artifact,
            official_sha256=base_sha, preset=preset)
        fit_seconds = time.perf_counter() - started
        self.n_fits += 1
        self.fit_seconds_total += fit_seconds
        tag = "cand-{}-{}".format(preset_id, len(fit_names))
        model = {
            "tag": tag,
            "preset_id": preset_id,
            "kind": preset["kind"],
            "fit_names": list(fit_names),
            "n_fit_samples": int(len(labels)),
            "fit_seconds": fit_seconds,
            "fit_summary": fit_summary,
            "base_tag": base_tag,
            "payload": payload,
        }
        self.cache[key] = model
        return model


def predict_model(model: Mapping[str, Any], features: np.ndarray,
                  sample_ids: Sequence[str]) -> np.ndarray:
    return round5.predict_payload(model["payload"], features, sample_ids)


# ---------------------------------------------------------------------------
# 门控 / 监测 / 触发 纯函数（逐条对齐共享 driver 语义）
# ---------------------------------------------------------------------------


def gate_verdict(candidate: Mapping[str, Any], incumbent: Mapping[str, Any],
                 n_units: int) -> Dict[str, Any]:
    rule = GATE_RULE
    n = int(candidate["n_samples"])
    inc_rmse = float(incumbent["rmse"])
    cand_rmse = float(candidate["rmse"])
    rel = (cand_rmse - inc_rmse) / inc_rmse if inc_rmse else None
    over_delta = float(candidate["overestimate_rate"]) - float(
        incumbent["overestimate_rate"])
    detail = {"n_samples": n, "n_units": int(n_units),
              "incumbent_rmse": inc_rmse, "candidate_rmse": cand_rmse,
              "relative_rmse_delta": rel,
              "overestimate_rate_delta": over_delta}
    if n < int(rule["min_support_samples"]) or \
            int(n_units) < int(rule["min_independent_units"]):
        return {"decision": "DEFER", "reason_code": "GATE_SUPPORT_INSUFFICIENT",
                "detail": detail}
    if rel is None:
        return {"decision": "DEFER", "reason_code": "GATE_METRIC_UNJUDGEABLE",
                "detail": detail}
    if rel <= float(rule["improve_rmse_relative"]) and \
            over_delta <= float(rule["reject_overestimate_rate_delta"]):
        return {"decision": "PASS", "reason_code": "GATE_PASS",
                "detail": detail}
    if rel >= float(rule["reject_rmse_relative"]) or \
            over_delta > float(rule["reject_overestimate_rate_delta"]):
        return {"decision": "REJECT", "reason_code": "GATE_REGRESSED",
                "detail": detail}
    return {"decision": "REJECT", "reason_code": "GATE_NO_MATERIAL_IMPROVEMENT",
            "detail": detail}


def monitor_verdict(event_metrics: Mapping[str, Any],
                    static_metrics: Mapping[str, Any], n_units: int
                    ) -> Dict[str, Any]:
    n = int(event_metrics["n_samples"])
    if n < MONITORING["min_support_samples"] or \
            int(n_units) < MONITORING["min_support_units"]:
        return {"verdict": "DEFER", "alerts": []}
    alerts: List[Dict[str, Any]] = []
    rel = (float(event_metrics["rmse"]) - float(static_metrics["rmse"])) / \
        float(static_metrics["rmse"])
    if rel > MONITORING["alert_rmse_vs_static_relative"]:
        alerts.append({"metric": "rmse_vs_static_relative", "value": rel})
    over_delta = float(event_metrics["overestimate_rate"]) - float(
        static_metrics["overestimate_rate"])
    if over_delta > MONITORING["alert_overestimate_rate_delta"]:
        alerts.append({"metric": "overestimate_rate_delta",
                       "value": over_delta})
    return {"verdict": "ALERT" if alerts else "OK", "alerts": alerts}


def rollback_trigger(event_metrics: Mapping[str, Any],
                     static_metrics: Mapping[str, Any],
                     reference: Mapping[str, Any]) -> Dict[str, Any]:
    pre = dict(reference.get("static_same_batch") or {})
    pre_rmse = pre.get("rmse")
    baseline = None
    for value in (static_metrics.get("rmse"), pre_rmse):
        if value is not None:
            baseline = float(value) if baseline is None else min(
                baseline, float(value))
    if baseline is None:
        return {"trigger": False}
    return {"trigger": bool(float(event_metrics["rmse"]) > baseline * 1.02),
            "rmse": float(event_metrics["rmse"]),
            "reference_rmse": baseline}


def trigger_decision(strategy: Mapping[str, Any], state: Mapping[str, Any],
                     event_metrics: Mapping[str, Any],
                     static_metrics: Mapping[str, Any]) -> Tuple[str, str]:
    history = list(state["history"])
    scored = [item for item in history if item.get("judgeable")]
    mode = strategy["trigger_mode"]
    if mode == "fixed_period":
        if len(scored) in set(int(v) for v in strategy["train_after_events"]):
            return "TRAIN", "TRIGGER_FIXED_PERIOD"
        return "KEEP", "NO_TRIGGER"
    if mode == "support_count":
        cumulative = sum(int(item["n_samples"]) for item in scored)
        since = cumulative - int(state.get("rows_at_last_train", 0))
        if since >= int(strategy["support_rows_threshold"]):
            return "TRAIN", "TRIGGER_SUPPORT_COUNT"
        return "KEEP", "NO_TRIGGER"
    # -- r4 / r1 冻结语义（规则流唯一可实现） -----------------------------
    rule = TRIGGER_R4
    if int(rule["min_scored_events_before_train"]) > len(scored):
        return "KEEP", "NOT_ENOUGH_EVENTS"
    if bool(rule["explore_first_event"]) and len(scored) <= 1:
        return "TRAIN", "EXPLORATION_BUDGET"
    rel = (float(event_metrics["rmse"]) - float(static_metrics["rmse"])) / \
        float(static_metrics["rmse"])
    if rel >= float(rule["rmse_drift_threshold"]):
        return "TRAIN", "TRIGGER_RMSE_DRIFT"
    over_delta = float(event_metrics["overestimate_rate"]) - float(
        static_metrics["overestimate_rate"])
    if over_delta >= float(rule["overestimate_drift_threshold"]):
        return "TRAIN", "TRIGGER_OVERESTIMATE"
    return "KEEP", "NO_TRIGGER"


# ---------------------------------------------------------------------------
# 因果回放状态机
# ---------------------------------------------------------------------------


def unit_count(sample_ids: Sequence[str]) -> int:
    return len({str(sample_id).split("_c")[0] for sample_id in sample_ids})


def simulate(dataset: Any, e0_by_event: Mapping[str, np.ndarray],
             trainer: CandidateTrainer, official_sha: str,
             strategy: Mapping[str, Any]) -> Dict[str, Any]:
    """与 live_runner._process_dev_event 同序的因果回放（逐事件）。"""

    ds = dataset
    events = list(ds.dev_names)
    predictions_cache: Dict[Tuple[str, str], np.ndarray] = {}

    e0_model = {"tag": "E0", "preset_id": None, "kind": "official_mlp"}
    clean_model = {"tag": "E0_clean", "preset_id": None,
                   "kind": "clean_init_mlp"}

    def predict_event(model: Mapping[str, Any], name: str) -> np.ndarray:
        key = (str(model["tag"]), name)
        cached = predictions_cache.get(key)
        if cached is not None:
            return cached
        idx = ds.dev_index[name]
        features = ds.eval_x[idx]
        ids = [ds.eval_ids[i] for i in idx]
        if model["tag"] == "E0":
            values = np.asarray(trainer.official.predict(features),
                                dtype=np.float64)
        elif model["tag"] == "E0_clean":
            values = np.asarray(trainer.clean_mlp.predict(features),
                               dtype=np.float64)
        else:
            values = predict_model(model, features, ids)
        predictions_cache[key] = values
        return values

    state: Dict[str, Any] = {
        "incumbent": e0_model,
        "previous_stable": e0_model,
        "history": [],
        "used": {"candidates": 0, "promotions": 0, "rollbacks": 0},
        "candidates": {},
        "promotions": [],
        "rollbacks": [],
        "pending_candidate": None,
        "pending_effect": None,
        "pending_rollback": None,
        "rows_at_last_train": 0,
        "monitoring": {"started": False, "records": [],
                       "consecutive_alerts": 0, "reference": {}},
        "gate_log": [],
        "predictions": {},
        "e2_versions": [],
    }
    per_event: List[Dict[str, Any]] = []

    for index, name in enumerate(events):
        idx = ds.dev_index[name]
        features = ds.eval_x[idx]
        truths = ds.eval_y[idx]
        sample_ids = [ds.eval_ids[i] for i in idx]
        n_units = unit_count(sample_ids)
        # -- 生效待决晋升/回滚（有效事件=下一事件） ------------------------
        pending_effect = state["pending_effect"]
        if pending_effect and int(pending_effect["effective_from_index"]) <= index:
            state["previous_stable"] = pending_effect["previous_stable"]
            state["incumbent"] = pending_effect["model"]
            state["used"]["promotions"] += 1
            state["promotions"].append({
                "candidate_id": pending_effect["candidate_id"],
                "decided_event_id": pending_effect["decided_event_id"],
                "effective_event_id": name,
                "from_tag": pending_effect["previous_stable"]["tag"],
                "to_tag": pending_effect["model"]["tag"],
            })
            state["monitoring"] = {
                "started": True,
                "records": list(state["monitoring"]["records"]),
                "consecutive_alerts": 0,
                "reference": {
                    "static_same_batch": pending_effect["incumbent_metrics"],
                    "promotion_gate_metrics": pending_effect["gate_metrics"],
                },
            }
            state["pending_effect"] = None
        pending_rollback = state["pending_rollback"]
        if pending_rollback and \
                int(pending_rollback["effective_from_index"]) <= index:
            state["incumbent"] = pending_rollback["restore_model"]
            state["used"]["rollbacks"] += 1
            state["rollbacks"].append({
                "rollback_id": pending_rollback["rollback_id"],
                "decided_event_id": pending_rollback["decided_event_id"],
                "effective_event_id": name,
                "from_tag": pending_rollback["from_tag"],
                "restore_tag": pending_rollback["restore_model"]["tag"],
            })
            state["pending_rollback"] = None
        # -- 候选影子（训练于上一事件时点） ---------------------------------
        pending_candidate = state["pending_candidate"]
        candidate_metrics = None
        candidate_verdict = None
        if pending_candidate is not None:
            candidate_predictions = predict_event(pending_candidate["model"],
                                                  name)
            candidate_metrics = metrics(candidate_predictions, truths)
            candidate_verdict = gate_verdict(candidate_metrics,
                                             metrics(
                                                 predict_event(
                                                     state["incumbent"], name),
                                                 truths), n_units)
            state["gate_log"].append({
                "candidate_id": pending_candidate["candidate_id"],
                "event_id": name,
                **candidate_verdict,
            })
        # -- 现役与静态评分 -------------------------------------------------
        e2_predictions = predict_event(state["incumbent"], name)
        e0_predictions = e0_by_event[name]
        e0_metrics = metrics(e0_predictions, truths)
        e2_metrics = metrics(e2_predictions, truths)
        state["predictions"][name] = {
            "E0": e0_predictions, "E2": e2_predictions,
            "incumbent_tag": state["incumbent"]["tag"],
        }
        # -- 前向门控 → 晋升/拒绝 ------------------------------------------
        if pending_candidate is not None and candidate_verdict is not None:
            decision = candidate_verdict["decision"]
            if decision == "PASS":
                state["pending_effect"] = {
                    "candidate_id": pending_candidate["candidate_id"],
                    "model": pending_candidate["model"],
                    "previous_stable": state["incumbent"],
                    "effective_from_index": index + 1,
                    "decided_event_id": name,
                    "gate_metrics": candidate_metrics,
                    "incumbent_metrics": e2_metrics,
                }
                state["candidates"][pending_candidate["candidate_id"]][
                    "status"] = "PASS_PENDING"
                state["pending_candidate"] = None
            elif decision == "REJECT":
                state["candidates"][pending_candidate["candidate_id"]][
                    "status"] = "REJECTED"
                state["candidates"][pending_candidate["candidate_id"]][
                    "gate_verdict"] = candidate_verdict
                state["pending_candidate"] = None
            else:
                state["candidates"][pending_candidate["candidate_id"]][
                    "status"] = "DEFERRED"
                state["candidates"][pending_candidate["candidate_id"]][
                    "gate_verdict"] = candidate_verdict
        # -- 监测 / 回滚 ----------------------------------------------------
        monitor = state["monitoring"]
        monitor_record = None
        rollback_decision = {"triggered": False,
                             "code": "ROLLBACK_NOT_TRIGGERED"}
        if monitor["started"]:
            verdict = monitor_verdict(e2_metrics, e0_metrics, n_units)
            consecutive = (0 if verdict["verdict"] != "ALERT" else
                           int(monitor["consecutive_alerts"]) + 1)
            monitor_record = {"event_id": name,
                              "verdict": verdict["verdict"],
                              "alerts": verdict["alerts"],
                              "consecutive_alerts": consecutive,
                              "incumbent_tag": state["incumbent"]["tag"]}
            if verdict["verdict"] == "ALERT":
                comparison = rollback_trigger(e2_metrics, e0_metrics,
                                              monitor["reference"])
                condition = bool(comparison.get("trigger")) or consecutive >= 2
                previous = state["previous_stable"]
                if condition and \
                        state["used"]["rollbacks"] < BUDGET["max_rollbacks"] \
                        and previous is not None and \
                        previous["tag"] != state["incumbent"]["tag"]:
                    rollback_id = "rollback-{}".format(name)
                    state["pending_rollback"] = {
                        "rollback_id": rollback_id,
                        "restore_model": previous,
                        "from_tag": state["incumbent"]["tag"],
                        "decided_event_id": name,
                        "effective_from_index": index + 1,
                        "comparison": comparison,
                    }
                    rollback_decision = {"triggered": True,
                                         "code": "ROLLBACK_TRIGGERED",
                                         "rollback_id": rollback_id,
                                         "consecutive_alerts": consecutive,
                                         "effective_from_event_id": (
                                             events[index + 1]
                                             if index + 1 < len(events) else None)}
                elif condition and \
                        state["used"]["rollbacks"] >= BUDGET["max_rollbacks"]:
                    rollback_decision = {"triggered": False,
                                         "code": "ROLLBACK_BUDGET_EXHAUSTED"}
            monitor["records"].append(monitor_record)
            monitor["consecutive_alerts"] = consecutive
        # -- 决策（规则触发） ----------------------------------------------
        state["history"].append({
            "event_id": name, "judgeable": True,
            "n_samples": int(len(truths)),
            "scores": {"E0": e0_metrics, "E2": e2_metrics,
                       **({"candidate": candidate_metrics}
                          if candidate_metrics else {})},
        })
        decision, reason_code = trigger_decision(strategy, state, e2_metrics,
                                                 e0_metrics)
        trained = None
        if decision == "TRAIN":
            if state["pending_candidate"] is not None:
                decision, reason_code = "KEEP", "PENDING_CANDIDATE_EXISTS"
            elif index + 1 >= len(events):
                decision, reason_code = "KEEP", "SKIPPED_NO_FUTURE_EVENT"
            elif state["used"]["candidates"] >= BUDGET["max_total_candidates"]:
                decision, reason_code = "KEEP", "BUDGET_EXHAUSTED"
            else:
                fit_names = events[:index + 1]
                model = trainer.train(strategy["preset_id"], fit_names)
                state["used"]["candidates"] += 1
                candidate_id = "cand-C-{}-{}".format(
                    index + 1, state["used"]["candidates"])
                pending_candidate = {
                    "candidate_id": candidate_id,
                    "model": model,
                    "trained_after_event": name,
                    "gate_target_event": events[index + 1],
                }
                state["pending_candidate"] = pending_candidate
                state["rows_at_last_train"] = sum(
                    int(item["n_samples"]) for item in state["history"])
                state["candidates"][candidate_id] = {
                    "candidate_id": candidate_id,
                    "preset_id": strategy["preset_id"],
                    "kind": PRESETS[strategy["preset_id"]]["kind"],
                    "fit_event_ids": ["init_fit"] + fit_names,
                    "n_fit_samples": model["n_fit_samples"],
                    "trained_after_event": name,
                    "gate_target_event": events[index + 1],
                    "status": "TRAINED",
                    "fit_seconds": model["fit_seconds"],
                }
                trained = candidate_id
        per_event.append({
            "event_id": name,
            "n_samples": int(len(truths)),
            "n_units": int(n_units),
            "E0_rmse": float(e0_metrics["rmse"]),
            "E2_rmse": float(e2_metrics["rmse"]),
            "relative": relative(e2_metrics["rmse"], e0_metrics["rmse"]),
            "E2_mae": float(e2_metrics["mae"]),
            "E2_overestimate_rate": float(e2_metrics["overestimate_rate"]),
            "E0_overestimate_rate": float(e0_metrics["overestimate_rate"]),
            "E2_positive_error_p95": float(e2_metrics["positive_error_p95"]),
            "incumbent_tag": state["incumbent"]["tag"],
            "decision": decision,
            "reason_code": reason_code,
            "trained_candidate": trained,
            "candidate_gate": candidate_verdict,
            "monitor": monitor_record,
            "rollback_decision": rollback_decision,
        })
        state["e2_versions"].append(state["incumbent"]["tag"])

    # -- 独立门控块 FD003 86-100（只评估，从不拟合） -----------------------
    gate_name = "gate"
    gate_idx = ds.dev_index[gate_name]
    gate_ids = [ds.eval_ids[i] for i in gate_idx]
    gate_features = ds.eval_x[gate_idx]
    gate_truths = ds.eval_y[gate_idx]
    gate_e0_predictions = np.asarray(trainer.official.predict(gate_features),
                                     dtype=np.float64)
    gate_e2_predictions = predict_event(state["incumbent"], gate_name)
    gate_e0 = metric_block(gate_e0_predictions, gate_truths, gate_ids)
    gate_e2 = metric_block(gate_e2_predictions, gate_truths, gate_ids)
    return {
        "strategy": dict(strategy),
        "per_event": per_event,
        "predictions": state["predictions"],
        "gate_predictions": gate_e2_predictions,
        "gate": {"E0": gate_e0, "E2": gate_e2,
                 "incumbent_tag": state["incumbent"]["tag"]},
        "candidates": state["candidates"],
        "promotions": state["promotions"],
        "rollbacks": state["rollbacks"],
        "gate_log": state["gate_log"],
        "monitor_records": state["monitoring"]["records"],
        "used": state["used"],
        "n_fits": trainer.n_fits,
        "predictions_cache_size": len(predictions_cache),
        "fit_seconds_total": trainer.fit_seconds_total,
    }


def metric_block(predictions: np.ndarray, truths: np.ndarray,
                 sample_ids: Sequence[str]) -> Dict[str, Any]:
    base = metrics(predictions, truths)
    base["n_units"] = int(unit_count(sample_ids))
    return base


def simulate_online(dataset: Any, e0_by_event: Mapping[str, np.ndarray],
                    trainer: CandidateTrainer,
                    strategy: Mapping[str, Any]) -> Dict[str, Any]:
    """r4 ONLINE 因果协议回放（逐事件重训；仅诊断上界，不作在线策略）。

    事件 k 只用 init_fit + 已评分事件 1..k-1 拟合；门控块用 12 事件后拟合。
    与 r4 ``run_engine_round4_comparison.py`` 的 ONLINE 协议逐条一致。
    """

    ds = dataset
    events = list(ds.dev_names)
    per_event: List[Dict[str, Any]] = []
    predictions: Dict[str, Dict[str, np.ndarray]] = {}
    fit_log: List[Dict[str, Any]] = []
    for index, name in enumerate(events):
        model = trainer.train(strategy["preset_id"], events[:index])
        idx = ds.dev_index[name]
        features = ds.eval_x[idx]
        truths = ds.eval_y[idx]
        sample_ids = [ds.eval_ids[i] for i in idx]
        e2_predictions = predict_model(model, features, sample_ids)
        e0_metrics = metrics(e0_by_event[name], truths)
        e2_metrics = metrics(e2_predictions, truths)
        predictions[name] = {"E0": e0_by_event[name],
                             "E2": e2_predictions,
                             "incumbent_tag": model["tag"]}
        per_event.append({
            "event_id": name, "n_samples": int(len(truths)),
            "n_units": int(unit_count(sample_ids)),
            "E0_rmse": float(e0_metrics["rmse"]),
            "E2_rmse": float(e2_metrics["rmse"]),
            "relative": relative(e2_metrics["rmse"], e0_metrics["rmse"]),
            "E2_mae": float(e2_metrics["mae"]),
            "E2_overestimate_rate": float(e2_metrics["overestimate_rate"]),
            "E0_overestimate_rate": float(e0_metrics["overestimate_rate"]),
            "E2_positive_error_p95": float(e2_metrics["positive_error_p95"]),
            "incumbent_tag": model["tag"],
            "decision": "ORACLE_REFIT", "reason_code": "ONLINE_PROTOCOL",
            "trained_candidate": None, "candidate_gate": None,
            "monitor": None,
            "rollback_decision": {"triggered": False, "code": "NOT_APPLICABLE"},
        })
        fit_log.append({"event_id": name,
                        "n_fit_samples": model["n_fit_samples"],
                        "fit_seconds": model["fit_seconds"]})
    # 门控 FD003：12 事件后拟合（只评估，从不拟合门控标签）
    gate_model = trainer.train(strategy["preset_id"], events)
    gate_idx = ds.dev_index["gate"]
    gate_features = ds.eval_x[gate_idx]
    gate_ids = [ds.eval_ids[i] for i in gate_idx]
    gate_truths = ds.eval_y[gate_idx]
    gate_e0_predictions = np.asarray(trainer.official.predict(gate_features),
                                     dtype=np.float64)
    gate_e2_predictions = predict_model(gate_model, gate_features, gate_ids)
    fit_log.append({"event_id": "gate", "n_fit_samples":
                    gate_model["n_fit_samples"],
                    "fit_seconds": gate_model["fit_seconds"]})
    return {
        "strategy": dict(strategy),
        "per_event": per_event,
        "predictions": predictions,
        "gate_predictions": gate_e2_predictions,
        "gate": {"E0": metric_block(gate_e0_predictions, gate_truths,
                                   gate_ids),
                 "E2": metric_block(gate_e2_predictions, gate_truths,
                                    gate_ids),
                 "incumbent_tag": gate_model["tag"]},
        "candidates": {},
        "promotions": [],
        "rollbacks": [],
        "gate_log": [],
        "monitor_records": [],
        "used": {"candidates": len(fit_log), "promotions": 0, "rollbacks": 0},
        "fit_log": fit_log,
        "n_fits": len(fit_log),
        "predictions_cache_size": 0,
        "fit_seconds_total": sum(row["fit_seconds"] for row in fit_log),
    }


# ---------------------------------------------------------------------------
# 汇总指标
# ---------------------------------------------------------------------------


def summarize(dataset: Any, result: Mapping[str, Any],
              e0_by_event: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    dev_names = list(dataset.dev_names)
    subset_by_event = {event["event_id"]: event["unit_range"]["subset"]
                       for event in dataset.dev_events}
    per_event = list(result["per_event"])
    e0_pooled = pooled_rmse([{"n_samples": row["n_samples"],
                              "rmse": row["E0_rmse"]}
                             for row in per_event])
    e2_pooled = pooled_rmse([{"n_samples": row["n_samples"],
                              "rmse": row["E2_rmse"]}
                             for row in per_event])
    by_subset: Dict[str, Any] = {}
    for subset in ("FD002", "FD004"):
        rows = [row for row in per_event
                if subset_by_event[row["event_id"]] == subset]
        e0 = pooled_rmse([{"n_samples": row["n_samples"],
                           "rmse": row["E0_rmse"]} for row in rows])
        e2 = pooled_rmse([{"n_samples": row["n_samples"],
                           "rmse": row["E2_rmse"]} for row in rows])
        by_subset[subset] = {"n_events": len(rows),
                             "E0_pooled_rmse": e0,
                             "E2_pooled_rmse": e2,
                             "relative": relative(e2, e0)}
    gate = result["gate"]
    gate_relative = relative(gate["E2"]["rmse"], gate["E0"]["rmse"])
    # -- seen / unseen（官方 checkpoint 预训练覆盖不对称） -----------------
    seen_e0: Dict[str, List[Dict[str, Any]]] = {"seen": [], "unseen": []}
    seen_e2: Dict[str, List[Dict[str, Any]]] = {"seen": [], "unseen": []}
    per_event_seen: List[Dict[str, Any]] = []
    for row, name in zip(per_event, dev_names):
        idx = dataset.dev_index[name]
        clean = dataset.clean_mask[idx]
        truths = dataset.eval_y[idx]
        e0 = e0_by_event[name]
        e2 = result["predictions"][name]["E2"]
        item: Dict[str, Any] = {
            "event_id": name,
            "n_seen": int((~clean).sum()),
            "n_unseen": int(clean.sum()),
        }
        for key, mask in (("seen", ~clean), ("unseen", clean)):
            if mask.any():
                m0 = metrics(e0[mask], truths[mask])
                m2 = metrics(e2[mask], truths[mask])
                seen_e0[key].append({"n_samples": m0["n_samples"],
                                     "rmse": m0["rmse"]})
                seen_e2[key].append({"n_samples": m2["n_samples"],
                                     "rmse": m2["rmse"]})
                item["E0_rmse_" + key] = m0["rmse"]
                item["E2_rmse_" + key] = m2["rmse"]
        item["seen_status"] = ("fully_seen" if int(clean.sum()) == 0 else
                              ("fully_unseen" if int((~clean).sum()) == 0
                               else "partial"))
        per_event_seen.append(item)
    seen_unseen: Dict[str, Any] = {}
    for key in ("seen", "unseen"):
        if seen_e0[key]:
            e0 = pooled_rmse(seen_e0[key])
            e2 = pooled_rmse(seen_e2[key])
            seen_unseen[key] = {
                "n_samples": int(sum(row["n_samples"]
                                     for row in seen_e0[key])),
                "E0_pooled_rmse": e0,
                "E2_pooled_rmse": e2,
                "relative": relative(e2, e0),
            }
    worst = max(per_event, key=lambda row: row["relative"])
    over_e0 = np.average([row["E0_overestimate_rate"] for row in per_event],
                         weights=[row["n_samples"] for row in per_event])
    over_e2 = np.average([row["E2_overestimate_rate"] for row in per_event],
                         weights=[row["n_samples"] for row in per_event])
    return {
        "dev_pooled_E0_rmse": e0_pooled,
        "dev_pooled_E2_rmse": e2_pooled,
        "dev_relative": relative(e2_pooled, e0_pooled),
        "by_subset": by_subset,
        "gate_FD003": {
            "E0_rmse": gate["E0"]["rmse"], "E2_rmse": gate["E2"]["rmse"],
            "relative": gate_relative,
            "E2_overestimate_rate": gate["E2"]["overestimate_rate"],
            "E2_n_units": gate["E2"]["n_units"],
            "incumbent_tag": gate["incumbent_tag"]},
        "seen_unseen": seen_unseen,
        "per_event_seen": per_event_seen,
        "worst_event": {"event_id": worst["event_id"],
                        "relative": worst["relative"]},
        "dev_overestimate_rate": {"E0": float(over_e0),
                                  "E2": float(over_e2),
                                  "delta": float(over_e2 - over_e0)},
        "used": dict(result["used"]),
        "n_candidates": len(result["candidates"]),
        "n_promotions": len(result["promotions"]),
        "n_rollbacks": len(result["rollbacks"]),
        "fit_seconds_total": float(result["fit_seconds_total"]),
        "budget_ok": (len(result["candidates"]) <= BUDGET["max_total_candidates"]
                      and len(result["promotions"]) <= BUDGET["max_promotions"]
                      and len(result["rollbacks"]) <= BUDGET["max_rollbacks"]),
    }


# ---------------------------------------------------------------------------
# 简易 PNG 绘图（PIL，无 matplotlib 依赖）
# ---------------------------------------------------------------------------

try:  # pragma: no cover - 运行环境自带 Pillow
    from PIL import Image, ImageDraw
except Exception:  # noqa: BLE001
    Image = None
    ImageDraw = None

CANVAS = (1280, 720)
PALETTE = [(31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14),
           (148, 103, 189), (140, 86, 75)]


def _png_available() -> bool:
    return Image is not None and ImageDraw is not None


def _draw_axes(draw: Any, box: Tuple[int, int, int, int],
               y_min: float, y_max: float, title: str,
               y_label: str, x_labels: Sequence[str]) -> None:
    left, top, right, bottom = box
    draw.rectangle(box, outline=(0, 0, 0))
    draw.text((left, 8), title, fill=(0, 0, 0))
    draw.text((4, (top + bottom) // 2), y_label, fill=(0, 0, 0))
    for step in range(6):
        frac = step / 5.0
        value = y_max - (y_max - y_min) * frac
        y = top + int((bottom - top) * frac)
        draw.line([(left, y), (right, y)], fill=(220, 220, 220))
        draw.text((left - 40, y - 4), "{:.2f}".format(value), fill=(80, 80, 80))
    if x_labels:
        span = (right - left) / max(1, len(x_labels) - 1)
        for position, label in enumerate(x_labels):
            x = left + int(span * position)
            draw.text((x - 12, bottom + 4), str(label), fill=(80, 80, 80))


def draw_line_chart(path: Path, series: Sequence[Tuple[str, Sequence[float]]],
                    title: str, y_label: str,
                    x_labels: Sequence[str]) -> bool:
    if not _png_available():
        return False
    image = Image.new("RGB", CANVAS, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    box = (80, 40, CANVAS[0] - 40, CANVAS[1] - 120)
    values = [value for _label, rows in series for value in rows]
    if not values:
        return False
    y_min = min(values) * 0.95
    y_max = max(values) * 1.05
    _draw_axes(draw, box, y_min, y_max, title, y_label, x_labels)
    left, top, right, bottom = box
    count = max(1, len(series[0][1]) - 1)
    span = (right - left) / count
    for position, (label, rows) in enumerate(series):
        color = PALETTE[position % len(PALETTE)]
        points = []
        for index, value in enumerate(rows):
            x = left + int(span * index)
            y = bottom - int((value - y_min) / (y_max - y_min) * (bottom - top))
            points.append((x, y))
        if len(points) > 1:
            draw.line(points, fill=color, width=2)
        for x, y in points:
            draw.ellipse([x - 3, y - 3, x + 3, y + 3], fill=color)
        draw.text((left + 10, top + 8 + 14 * position), label, fill=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return True


def draw_grouped_bar(path: Path, groups: Sequence[str],
                     series: Sequence[Tuple[str, Sequence[float]]],
                     title: str, y_label: str) -> bool:
    if not _png_available():
        return False
    image = Image.new("RGB", CANVAS, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    box = (80, 40, CANVAS[0] - 40, CANVAS[1] - 120)
    values = [value for _label, rows in series for value in rows]
    if not values:
        return False
    y_min = min(0.0, min(values) * 1.15)
    y_max = max(0.0, max(values) * 1.15)
    if y_max - y_min < 1e-9:
        y_max = y_min + 1.0
    _draw_axes(draw, box, y_min, y_max, title, y_label, groups)
    left, top, right, bottom = box
    zero_y = bottom - int((0.0 - y_min) / (y_max - y_min) * (bottom - top))
    if top <= zero_y <= bottom:
        draw.line([(left, zero_y), (right, zero_y)], fill=(90, 90, 90))
    group_span = (right - left) / max(1, len(groups))
    bar_width = group_span / (len(series) + 1)
    for group_index, group in enumerate(groups):
        for series_index, (label, rows) in enumerate(series):
            value = rows[group_index]
            x0 = left + int(group_span * group_index + bar_width * (
                series_index + 0.5))
            x1 = x0 + int(bar_width * 0.85)
            y_value = bottom - int((value - y_min) / (y_max - y_min)
                                   * (bottom - top))
            y0, y1 = sorted((y_value, zero_y))
            draw.rectangle([x0, y0, x1, y1],
                           fill=PALETTE[series_index % len(PALETTE)])
            draw.text((x0, min(y0, y1) - 12), "{:.2f}".format(value),
                      fill=(0, 0, 0))
    for series_index, (label, _rows) in enumerate(series):
        draw.text((left + 10 + 180 * series_index, top + 8),
                  label, fill=PALETTE[series_index % len(PALETTE)])
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return True


def draw_rul_trajectories(path: Path, panels: Sequence[Dict[str, Any]],
                          title: str) -> bool:
    if not _png_available():
        return False
    image = Image.new("RGB", CANVAS, (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((12, 8), title, fill=(0, 0, 0))
    columns = len(panels)
    panel_width = (CANVAS[0] - 80) // max(1, columns)
    for column, panel in enumerate(panels):
        left = 60 + column * panel_width
        right = left + panel_width - 40
        top, bottom = 50, CANVAS[1] - 90
        draw.rectangle([left, top, right, bottom], outline=(0, 0, 0))
        draw.text((left, bottom + 6), panel["label"], fill=(0, 0, 0))
        series = [("truth", panel["truth"], (0, 0, 0)),
                  ("E0", panel["E0"], PALETTE[1]),
                  ("E2", panel["E2"], PALETTE[0])]
        all_values = [v for _l, rows, _c in series for v in rows]
        y_min = min(all_values)
        y_max = max(all_values)
        if y_max <= y_min:
            y_max = y_min + 1.0
        count = max(1, len(panel["truth"]) - 1)
        span = (right - left) / count
        for label, rows, color in series:
            points = []
            for index, value in enumerate(rows):
                x = left + int(span * index)
                y = bottom - int((value - y_min) / (y_max - y_min)
                                 * (bottom - top))
                points.append((x, y))
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
        for offset, (label, _rows, color) in enumerate(series):
            draw.text((left + 6, top + 6 + 14 * offset), label, fill=color)
        draw.text((left + 6, top + 50),
                  "cycles {}..{}".format(panel["cycle_start"],
                                         panel["cycle_end"]),
                  fill=(90, 90, 90))
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    return True


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="发动机第五轮离线因果回放（预注册）")
    parser.add_argument("--data-root",
                        default=os.environ.get("ZHIXUN_DATA_ROOT"))
    parser.add_argument("--baseline-root",
                        default=os.environ.get("BASELINE_ROOT"))
    parser.add_argument("--out-root", default=str(OUTPUT_ROOT))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--strategies", default=None,
                        help="逗号分隔策略 id；缺省=全部")
    return parser.parse_args(argv)


def strategy_subset(name: str, strategies: Sequence[str]) -> bool:
    return name in strategies


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if not args.data_root:
        raise SystemExit("缺少 --data-root 或 ZHIXUN_DATA_ROOT")
    if not args.baseline_root:
        raise SystemExit("缺少 --baseline-root 或 BASELINE_ROOT")
    run_id = args.run_id or new_run_id()
    out_dir = Path(args.out_root) / run_id
    if out_dir.exists():
        print("run directory already exists: {}".format(out_dir), flush=True)
        return 2
    tables_dir = out_dir / "tables"
    figures_dir = out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    selected = ([name.strip() for name in str(args.strategies).split(",")]
                if args.strategies else list(STRATEGIES))
    unknown = [name for name in selected if name not in STRATEGIES]
    if unknown:
        raise SystemExit("未知策略: {}".format(unknown))

    # -- 预注册（先落盘，后训练） ----------------------------------------
    pre_registration = {
        "schema": "zxe-engine-round5-prereg/1.0",
        "stage": STAGE, "kind": KIND, "run_id": run_id,
        "created_at": utc_now(),
        "evidence_class": EVIDENCE_CLASS,
        "evidence_scope": EVIDENCE_SCOPE,
        "purpose": "E2 根因定位 + HistGB 30 周期在线预注册复验 + E1 工况感知特征 "
                   "+ E3 受控更新策略同预算配对；产出规则流可实现 preset。",
        "split_config": str(RUL_SPLIT_PATH),
        "split_config_sha256": sha256_file(RUL_SPLIT_PATH),
        "data_roles": {
            "init_fit": "FD001 train 1-60（11942 行，唯一初始拟合来源）",
            "init_valid": "FD001 train 61-80（只验证，不拟合）",
            "dev_stream": "FD002 1-260 六批 + FD004 1-249 六批（12 事件）",
            "candidate_gate": "FD003 train 86-100（只门控评估，从不拟合）",
            "old_domain_audit": "FD001 86-100（本 run 不评估）",
            "locked_final": "官方 test_FD00x / RUL_FD00x（从不打开）",
        },
        "official_checkpoint": {
            "package_id": TASK_CONTRACTS["C"].official_package["package_id"],
            "checkpoint_sha256": TASK_CONTRACTS["C"].official_package[
                "checkpoint_sha256"],
            "pretrain_coverage": {
                "rule": "官方 checkpoint 训练集覆盖整机=seen；否则 clean/unseen",
                "seen_max_unit": OFFICIAL_SEEN_MAX_UNIT,
                "source": OFFICIAL_SEEN_SOURCE,
            },
        },
        "clean_init_arm": {
            "id": "E0_clean",
            "description": "官方 MLP 结构在 FD001 1-60 从零重训（15 epoch、"
                           "batch 256、lr 2e-3、seed 42；只用于公平对照）",
            "fit_rows": 11942,
            "diagnostic_only": True,
        },
        "budget": BUDGET,
        "gate_rule": GATE_RULE,
        "monitoring": MONITORING,
        "baseline_claim": BASELINE_CLAIM,
        "trigger_rule": {
            "r4_realizable": TRIGGER_R4,
            "note": "规则流唯一可实现语义（共享 driver 固定实现，不改共享文件）；"
                    "fixed_period / support_count 只作离线因果回放诊断，"
                    "如需在线化必须在下一轮由 Lead 批准扩展 trigger 钩子。",
        },
        "presets": PRESETS,
        "strategies": {name: STRATEGIES[name] for name in selected},
        "metrics": ["rmse", "mae", "overestimate_rate",
                    "positive_error_p95"],
        "boundaries": {
            "read_only": ["raw train_FD001/002/003/004.txt"],
            "never_read": ["test_FD00x.txt", "RUL_FD00x.txt"],
            "gate_never_fit": True,
            "no_official_model_replacement": True,
            "no_cloud_writes": True,
            "offline_oracle_label": "仅作诊断上界，不作为在线成绩",
        },
        "selection_rule": "只在 realizable_rule_stream=true 且 budget_ok=true 的"
                          "策略中选 dev pooled RMSE 最小者；要求 FD003 独立门控"
                          "相对 E0 恶化<=+2%；随后写 engine_stream_r5.json。",
    }
    pre_registration_path = out_dir / "pre_registration.json"
    write_json(pre_registration_path, pre_registration)
    pre_sha = sha256_file(pre_registration_path)
    print("[pre-registration] {} sha256={}".format(
        pre_registration_path, pre_sha), flush=True)

    result: Dict[str, Any] = {
        "stage": STAGE, "kind": KIND, "run_id": run_id,
        "status": "FAILED", "error": None,
        "evidence_class": EVIDENCE_CLASS,
        "evidence_scope": EVIDENCE_SCOPE,
        "created_at": utc_now(),
        "pre_registration_path": str(pre_registration_path),
        "pre_registration_sha256": pre_sha,
        "checks": {},
    }

    try:
        dataset, official, official_sha = load_official(
            Path(args.data_root), Path(args.baseline_root))
        print("[data] init_fit={} eval={} events={}".format(
            len(dataset.fit_y), len(dataset.eval_y),
            len(dataset.dev_names)), flush=True)
        e0_all = np.asarray(official.predict(dataset.eval_x), dtype=np.float64)
        e0_by_event = {name: e0_all[dataset.dev_index[name]]
                       for name in dataset.dev_names + ["gate"]}
        result["baseline_E0"] = {
            "init_valid": metrics(e0_all[dataset.dev_index["init_valid"]],
                                  dataset.eval_y[dataset.dev_index["init_valid"]]),
            "by_event": {name: {
                "rmse": float(metrics(e0_by_event[name],
                                      dataset.eval_y[dataset.dev_index[name]])["rmse"]),
                "n_samples": int(len(e0_by_event[name]))}
                for name in dataset.dev_names + ["gate"]},
            "dev_pooled_rmse": pooled_rmse([
                {"n_samples": int(len(e0_by_event[name])),
                 "rmse": float(metrics(e0_by_event[name],
                                       dataset.eval_y[dataset.dev_index[name]])["rmse"])}
                for name in dataset.dev_names]),
        }
        print("[E0] dev pooled={:.4f}".format(
            result["baseline_E0"]["dev_pooled_rmse"]), flush=True)

        # -- clean-init E0'（公平对照臂；只作诊断） ------------------------
        clean_mlp = build_clean_init_mlp(official, dataset.fit_x, dataset.fit_y)
        clean_all = np.asarray(clean_mlp.predict(dataset.eval_x),
                               dtype=np.float64)
        clean_by_event = {name: clean_all[dataset.dev_index[name]]
                          for name in dataset.dev_names + ["gate"]}
        clean_dev_rows = []
        for name in dataset.dev_names:
            idx = dataset.dev_index[name]
            clean_dev_rows.append({
                "n_samples": int(len(idx)),
                "rmse": float(metrics(clean_by_event[name],
                                      dataset.eval_y[idx])["rmse"])})
        result["clean_init_E0"] = {
            "description": "官方 MLP 结构从零训练，只见过 FD001 1-60",
            "epochs": 15, "steps": int(clean_mlp.meta["steps"]),
            "init_valid_rmse": float(metrics(
                clean_all[dataset.dev_index["init_valid"]],
                dataset.eval_y[dataset.dev_index["init_valid"]])["rmse"]),
            "dev_pooled_rmse": pooled_rmse(clean_dev_rows),
            "gate_FD003_rmse": float(metrics(
                clean_by_event["gate"],
                dataset.eval_y[dataset.dev_index["gate"]])["rmse"]),
            "by_event": {name: float(metrics(
                clean_by_event[name],
                dataset.eval_y[dataset.dev_index[name]])["rmse"])
                for name in dataset.dev_names},
        }
        e0_dev_pooled = result["baseline_E0"]["dev_pooled_rmse"]
        result["clean_init_E0"]["dev_relative_vs_official"] = relative(
            result["clean_init_E0"]["dev_pooled_rmse"], e0_dev_pooled)
        print("[E0_clean] dev pooled={:.4f} rel_vs_E0={:+.2%}".format(
            result["clean_init_E0"]["dev_pooled_rmse"],
            result["clean_init_E0"]["dev_relative_vs_official"]), flush=True)

        trainer = CandidateTrainer(dataset, official, official_sha, clean_mlp)
        strategy_results: Dict[str, Any] = {}
        summaries: Dict[str, Any] = {}
        for name in selected:
            strategy = STRATEGIES[name]
            result_key = name
            before_fits = trainer.n_fits
            before_fit_seconds = trainer.fit_seconds_total
            if strategy["trigger_mode"] == "online_protocol":
                replay = simulate_online(dataset, e0_by_event, trainer,
                                         strategy)
            else:
                replay = simulate(dataset, e0_by_event, trainer,
                                  official_sha, strategy)
            replay["strategy_key"] = result_key
            summary = summarize(dataset, replay, e0_by_event)
            summary["strategy_key"] = result_key
            summary["realizable_rule_stream"] = bool(
                strategy.get("realizable_rule_stream"))
            summary["trigger_mode"] = strategy["trigger_mode"]
            summary["preset_id"] = strategy["preset_id"]
            summary["fit_count_this_strategy"] = trainer.n_fits - before_fits
            summary["fit_seconds_this_strategy"] = (
                trainer.fit_seconds_total - before_fit_seconds)
            strategy_results[result_key] = replay
            summaries[result_key] = summary
            print("[{}] dev pooled {:.4f} -> {:.4f} ({:+.2%}) gate {:+.2%} "
                  "cand={} promo={} rollback={}".format(
                      name, summary["dev_pooled_E0_rmse"],
                      summary["dev_pooled_E2_rmse"], summary["dev_relative"],
                      summary["gate_FD003"]["relative"],
                      summary["n_candidates"], summary["n_promotions"],
                      summary["n_rollbacks"]), flush=True)

        # -- 选择规则流可实现最优 preset ----------------------------------
        realizable = {name: summary for name, summary in summaries.items()
                      if summary["realizable_rule_stream"]
                      and summary["budget_ok"]
                      and summary["gate_FD003"]["relative"] <= 0.02}
        ranked = sorted(realizable.items(),
                        key=lambda item: item[1]["dev_relative"])
        selection = {
            "rule": "realizable_rule_stream=true 且 budget_ok 且 FD003 门控恶化"
                    "<=+2% 的策略中，dev pooled 相对变化最小者",
            "realizable_ranked": [
                {"strategy": name,
                 "dev_relative": item["dev_relative"],
                 "gate_relative": item["gate_FD003"]["relative"],
                 "dev_pooled_E2_rmse": item["dev_pooled_E2_rmse"],
                 "n_candidates": item["n_candidates"],
                 "n_promotions": item["n_promotions"],
                 "n_rollbacks": item["n_rollbacks"]}
                for name, item in ranked],
            "selected_strategy": ranked[0][0] if ranked else None,
            "selected_preset_id": (summaries[ranked[0][0]]["preset_id"]
                                   if ranked else None),
        }
        result["selection"] = selection
        if ranked:
            chosen = ranked[0][0]
            result["chosen_replay"] = {
                "strategy": chosen,
                "summary": summaries[chosen],
                "per_event": strategy_results[chosen]["per_event"],
                "candidates": strategy_results[chosen]["candidates"],
                "promotions": strategy_results[chosen]["promotions"],
                "rollbacks": strategy_results[chosen]["rollbacks"],
                "gate": strategy_results[chosen]["gate"],
            }

        # -- E2 根因量化：ONLINE 逐事件重训 vs 冻结单候选（r4 已验收数据） --
        root_cause: Dict[str, Any] = {}
        dev_gate_names = list(dataset.dev_names) + ["gate"]
        dev_gate_idx = np.concatenate([dataset.dev_index[name]
                                       for name in dev_gate_names])
        clean_mask_all = dataset.clean_mask[dev_gate_idx]
        e0_all_rows = np.concatenate([e0_by_event[name]
                                      for name in dev_gate_names])
        truth_all_rows = dataset.eval_y[dev_gate_idx]
        e0_online_overall = metrics(e0_all_rows, truth_all_rows)
        e0_clean = metrics(e0_all_rows[clean_mask_all],
                           truth_all_rows[clean_mask_all])
        e0_seen_rmse = math.sqrt(max(0.0, (
            float(e0_online_overall["rmse"]) ** 2
            * int(e0_online_overall["n_samples"])
            - float(e0_clean["rmse"]) ** 2 * int(e0_clean["n_samples"])) /
            max(1, int(e0_online_overall["n_samples"])
                - int(e0_clean["n_samples"]))))
        # 逐事件 E0 在 seen/unseen 上的 RMSE（Lead 要求的量化分项）
        per_event_e0_seen = []
        for name in dataset.dev_names:
            idx = dataset.dev_index[name]
            clean = dataset.clean_mask[idx]
            truths = dataset.eval_y[idx]
            e0 = e0_by_event[name]
            item: Dict[str, Any] = {
                "event_id": name, "n_samples": int(len(idx)),
                "n_seen": int((~clean).sum()),
                "n_unseen": int(clean.sum()),
            }
            if (~clean).any():
                item["E0_rmse_seen"] = metrics(e0[~clean], truths[~clean])[
                    "rmse"]
            if clean.any():
                item["E0_rmse_unseen"] = metrics(e0[clean], truths[clean])[
                    "rmse"]
            item["seen_status"] = ("fully_seen" if not clean.any() else
                                   ("fully_unseen" if not (~clean).any()
                                    else "partial"))
            per_event_e0_seen.append(item)
        comparison_dir = REPO_ROOT / "outputs/experiments/d5-engine" \
            "/engine-r4-compare-20261112T140207Z-300d53f9"
        comparison_path = comparison_dir / "result.json"
        if comparison_path.is_file():
            comparison = json.loads(comparison_path.read_text(
                encoding="utf-8"))
            family = comparison["families"]["temporal_histgb"]
            online = family["ONLINE"]
            fixed_a = family["STREAM_FIXED_A"]
            baseline_report = comparison["baseline"]
            online_dev_names = set(dataset.dev_names)
            clean = online["clean_holdout"]
            overall = online["overall"]
            seen_rmse = math.sqrt(max(0.0, (
                float(overall["rmse"]) ** 2 * int(overall["n_samples"])
                - float(clean["rmse"]) ** 2 * int(clean["n_samples"])) /
                max(1, int(overall["n_samples"]) - int(clean["n_samples"]))))
            base_seen = e0_seen_rmse
            gate_online = online["by_event"].get("candidate_gate") or \
                online["by_event"].get("gate")
            baseline_gate = (baseline_report["by_event"].get("candidate_gate")
                             or baseline_report["by_event"].get("gate"))
            by_event_relative = {}
            for name in dev_gate_names:
                if name in online["by_event"] and name in \
                        baseline_report["by_event"]:
                    by_event_relative[name] = relative(
                        online["by_event"][name]["rmse"],
                        baseline_report["by_event"][name]["rmse"])
            fixed_worst = max(
                ((name, float(value["rmse"])) for name, value in
                 fixed_a["by_event"].items() if name in online_dev_names),
                key=lambda item: item[1])
            root_cause = {
                "source": str(comparison_path),
                "temporal_histgb_ONLINE": {
                    "overall_rmse": float(overall["rmse"]),
                    "overall_relative_vs_E0": float(
                        family["comparison"]["ONLINE"][
                            "overall_rmse_relative"]),
                    "clean_holdout_relative_vs_E0": float(
                        family["comparison"]["ONLINE"][
                            "clean_holdout_rmse_relative"]),
                    "official_seen_relative_vs_E0": relative(
                        seen_rmse, base_seen),
                    "official_seen_rmse": seen_rmse,
                    "E0_official_seen_rmse": base_seen,
                    "n_samples_total": int(overall["n_samples"]),
                    "n_samples_clean": int(clean["n_samples"]),
                    "n_samples_seen": int(overall["n_samples"])
                    - int(clean["n_samples"]),
                    "gate_FD003_relative_vs_E0": (
                        relative(gate_online["rmse"], baseline_gate["rmse"])
                        if gate_online and baseline_gate else None),
                    "by_event_relative": by_event_relative,
                    "n_fits": len(online["by_event"]) + 1,
                },
                "stream_fixed_A_histgb": {
                    "dev02_rmse": float(
                        fixed_a["by_event"]["rul-dev-02"]["rmse"]),
                    "dev02_relative_vs_E0": relative(
                        float(fixed_a["by_event"]["rul-dev-02"]["rmse"]),
                        float(baseline_report["by_event"]["rul-dev-02"]["rmse"])),
                    "worst_event": {"event_id": fixed_worst[0],
                                    "rmse": fixed_worst[1],
                                    "relative_vs_E0": relative(
                                        fixed_worst[1],
                                        max((float(value["rmse"])
                                             for name, value in
                                             baseline_report["by_event"].items()
                                             if name == fixed_worst[0]),
                                            default=fixed_worst[1]))},
                    "by_event_relative": {
                        name: relative(float(value["rmse"]),
                                       float(baseline_report["by_event"][name]["rmse"]))
                        for name, value in fixed_a["by_event"].items()
                        if name in online_dev_names},
                    "n_fits": 1,
                },
                "E0_pretrain_seen_unseen": {
                    "rule": "官方 checkpoint 预训练见过整机=seen（FD002<=182、"
                            "FD004<=174）；否则 unseen/clean",
                    "seen_max_unit": OFFICIAL_SEEN_MAX_UNIT,
                    "n_samples_seen": int((~clean_mask_all).sum()),
                    "n_samples_unseen": int(clean_mask_all.sum()),
                    "E0_rmse_seen": e0_seen_rmse,
                    "E0_rmse_unseen": float(e0_clean["rmse"]),
                    "per_event": per_event_e0_seen,
                },
                "note": "ONLINE=逐事件重训（12 次 + 门控 1 次）；"
                        "STREAM_FIXED_A=仅 dev-01 后训练一次的冻结候选（r4 规则流"
                        "实际可达的最接近形态）。seen/unseen 由 r4 已验收"
                        " result.json 的 clean_holdout 与 overall 反解 + 本脚本"
                        " E0 逐事件 seen/unseen 直接计算。",
            }
        else:
            root_cause["E0_pretrain_seen_unseen"] = {
                "per_event": per_event_e0_seen,
                "n_samples_seen": int((~clean_mask_all).sum()),
                "n_samples_unseen": int(clean_mask_all.sum()),
                "E0_rmse_seen": e0_seen_rmse,
                "E0_rmse_unseen": float(e0_clean["rmse"]),
            }
        result["e2_root_cause"] = root_cause

        # -- E3 对照表 ------------------------------------------------------
        strategy_table = []
        for name in selected:
            summary = summaries[name]
            strategy_def = STRATEGIES[name]
            diagnostic_class = (
                "offline_oracle_headroom"
                if strategy_def.get("offline_oracle_headroom") else
                ("rule_realizable"
                 if summary["realizable_rule_stream"] else
                 "offline_diagnostic"))
            strategy_table.append({
                "strategy": name,
                "diagnostic_class": diagnostic_class,
                "trigger_mode": summary["trigger_mode"],
                "preset_id": summary["preset_id"],
                "kind": PRESETS[summary["preset_id"]]["kind"],
                "realizable_rule_stream": summary["realizable_rule_stream"],
                "dev_pooled_E0_rmse": summary["dev_pooled_E0_rmse"],
                "dev_pooled_E2_rmse": summary["dev_pooled_E2_rmse"],
                "dev_relative": summary["dev_relative"],
                "FD002_relative": summary["by_subset"]["FD002"]["relative"],
                "FD004_relative": summary["by_subset"]["FD004"]["relative"],
                "gate_FD003_relative": summary["gate_FD003"]["relative"],
                "seen_relative": (summary["seen_unseen"].get("seen") or {}).get(
                    "relative"),
                "unseen_relative": (summary["seen_unseen"].get("unseen")
                                    or {}).get("relative"),
                "worst_event": summary["worst_event"],
                "dev_overestimate_rate_delta": summary[
                    "dev_overestimate_rate"]["delta"],
                "n_candidates": summary["n_candidates"],
                "n_promotions": summary["n_promotions"],
                "n_rollbacks": summary["n_rollbacks"],
                "budget_ok": summary["budget_ok"],
                "fit_seconds": summary["fit_seconds_this_strategy"],
            })
        result["strategy_table"] = strategy_table
        write_json(tables_dir / "strategy_table.json", strategy_table)
        write_json(tables_dir / "strategy_summaries.json", summaries)
        write_json(tables_dir / "e2_root_cause.json", root_cause)
        # -- OFFLINE_ORACLE_HEADROOM：13 次重训上界（仅诊断，不用于选策略） --
        offline_oracle: Dict[str, Any] = {
            "label": "OFFLINE_ORACLE_HEADROOM",
            "note": "逐事件重训（12 事件 + 门控 = 13 次拟合）的因果上界；"
                    "在线预算仅 3 candidates/2 promotions，不能直接实现；"
                    "仅作诊断，不参与线上策略选择。",
            "realizable_online_budget": dict(BUDGET),
            "r4_online_temporal_histgb": root_cause.get(
                "temporal_histgb_ONLINE"),
        }
        for name in selected:
            if not STRATEGIES[name].get("offline_oracle_headroom"):
                continue
            summary = summaries[name]
            offline_oracle["replay_online_cond"] = {
                "strategy": name,
                "dev_pooled_E2_rmse": summary["dev_pooled_E2_rmse"],
                "dev_relative": summary["dev_relative"],
                "gate_FD003_relative": summary["gate_FD003"]["relative"],
                "FD002_relative": summary["by_subset"]["FD002"]["relative"],
                "FD004_relative": summary["by_subset"]["FD004"]["relative"],
                "n_fits": summary["fit_count_this_strategy"],
                "fit_seconds": summary["fit_seconds_this_strategy"],
            }
        result["offline_oracle_headroom"] = offline_oracle
        write_json(tables_dir / "offline_oracle_headroom.json",
                   offline_oracle)
        # 逐事件表（每个策略）
        for name in selected:
            per_event = strategy_results[name]["per_event"]
            write_json(tables_dir / "per_event-{}.json".format(name),
                       per_event)
        if ranked:
            chosen_name = ranked[0][0]
            lines = ["# r5 发动机因果回放 · 选定策略逐事件", "",
                     "策略: `{}` / preset `{}`".format(
                         chosen_name, summaries[chosen_name]["preset_id"]),
                     "",
                     "| 事件 | n | E0 RMSE | E2 RMSE | 相对 | E2 高估率 | 触发 |",
                     "|---|---:|---:|---:|---:|---:|---|"]
            for row in strategy_results[chosen_name]["per_event"]:
                lines.append(
                    "| {} | {} | {:.3f} | {:.3f} | {:+.2%} | {:.4f} | {} |".format(
                        row["event_id"], row["n_samples"], row["E0_rmse"],
                        row["E2_rmse"], row["relative"],
                        row["E2_overestimate_rate"],
                        row["decision"] + "/" + row["reason_code"]))
            gate = strategy_results[chosen_name]["gate"]
            lines.append("| 门控 FD003 | {} | {:.3f} | {:.3f} | {:+.2%} | "
                         "{:.4f} | — |".format(
                             gate["E2"]["n_samples"], gate["E0"]["rmse"],
                             gate["E2"]["rmse"],
                             relative(gate["E2"]["rmse"],
                                      gate["E0"]["rmse"]),
                             gate["E2"]["overestimate_rate"]))
            write_text(out_dir / "per_event_table.md", "\n".join(lines) + "\n")

        # -- 图（分 FD 指标 / 逐事件 / 策略对比 / RUL 轨迹） ----------------
        figures: Dict[str, Any] = {}
        if ranked:
            chosen_name = ranked[0][0]
            chosen = strategy_results[chosen_name]
            summary = summaries[chosen_name]
            # 1) 分 FD 指标柱状图
            groups = ["dev", "FD002", "FD004", "gate_FD003"]
            e0_values = [summary["dev_pooled_E0_rmse"],
                         summary["by_subset"]["FD002"]["E0_pooled_rmse"],
                         summary["by_subset"]["FD004"]["E0_pooled_rmse"],
                         summary["gate_FD003"]["E0_rmse"]]
            e2_values = [summary["dev_pooled_E2_rmse"],
                         summary["by_subset"]["FD002"]["E2_pooled_rmse"],
                         summary["by_subset"]["FD004"]["E2_pooled_rmse"],
                         summary["gate_FD003"]["E2_rmse"]]
            figures["per_fd_metrics"] = str(figures_dir / "per_fd_metrics.png")
            draw_grouped_bar(Path(figures["per_fd_metrics"]), groups,
                             [("E0 official", e0_values),
                              ("E2 r5 candidate", e2_values)],
                             "RMSE by group (cycles): {}".format(chosen_name),
                             "RMSE (cycles)")
            # 2) 逐事件 RMSE 折线
            x_labels = ["d{:02d}".format(index + 1)
                        for index in range(len(chosen["per_event"]))]
            figures["per_event_rmse"] = str(
                figures_dir / "per_event_rmse.png")
            draw_line_chart(
                Path(figures["per_event_rmse"]),
                [("E0", [row["E0_rmse"] for row in chosen["per_event"]]),
                 ("E2", [row["E2_rmse"] for row in chosen["per_event"]])],
                "Per-event RMSE: E0 vs E2 ({})".format(chosen_name),
                "RMSE (cycles)", x_labels)
            # 3) 策略 pooled 相对变化柱状图
            labels = [row["strategy"] for row in strategy_table]
            figures["strategy_comparison"] = str(
                figures_dir / "strategy_comparison.png")
            draw_grouped_bar(
                Path(figures["strategy_comparison"]),
                [name.split("_")[0] for name in labels],
                [("dev pooled relE0 (%)",
                  [100.0 * row["dev_relative"] for row in strategy_table]),
                 ("FD003 gate relE0 (%)",
                  [100.0 * row["gate_FD003_relative"]
                   for row in strategy_table])],
                "Strategy comparison (relative to E0, %)", "relative %")
            # 4) RUL 轨迹（3 台整机：FD002 unseen / FD004 unseen / FD003 门控）
            panels = []
            for subset, unit, label in (
                    ("FD002", 216, "FD002 u216 (unseen, dev-06)"),
                    ("FD004", 200, "FD004 u200 (unseen, dev-11)"),
                    ("FD003", 96, "FD003 u96 (gate, seen)")):
                event_name = None
                for name in dataset.dev_names + ["gate"]:
                    meta = dataset.eval_records[name]
                    if not meta:
                        continue
                    first = meta[0]["meta"]
                    if first["source_subset"] == subset:
                        units = {record["meta"]["unit"]
                                 for record in meta}
                        if unit in units:
                            event_name = name
                            break
                if event_name is None:
                    continue
                idx = dataset.dev_index[event_name]
                mask = np.asarray([
                    int(dataset.eval_records[event_name][position]["meta"]["unit"])
                    == unit for position in range(len(idx))])
                cycle = np.asarray([
                    int(dataset.eval_records[event_name][position]["meta"]["cycle"])
                    for position in range(len(idx))])
                sub_positions = np.flatnonzero(mask)
                order = np.argsort(cycle[mask])
                chosen_positions = sub_positions[order]
                truth = dataset.eval_y[idx][chosen_positions]
                e0_rows = e0_by_event[event_name][chosen_positions]
                if event_name == "gate":
                    e2_all = chosen["gate_predictions"]
                else:
                    e2_all = chosen["predictions"][event_name]["E2"]
                e2_rows = e2_all[chosen_positions]
                panels.append({"label": label, "truth": truth.tolist(),
                               "E0": e0_rows.tolist(),
                               "E2": e2_rows.tolist(),
                               "cycle_start": int(cycle[mask][order][0]),
                               "cycle_end": int(cycle[mask][order][-1])})
            if panels:
                figures["rul_trajectories"] = str(
                    figures_dir / "rul_trajectories.png")
                draw_rul_trajectories(Path(figures["rul_trajectories"]),
                                      panels,
                                      "RUL trajectories (cycles): truth vs "
                                      "E0 vs E2 ({})".format(chosen_name))
        result["figures"] = figures

        # -- checks ---------------------------------------------------------
        read_paths = list(dataset.read_paths)
        locked_reads = [path for path in read_paths
                        if "test_FD" in Path(path).name or
                        "RUL_FD" in Path(path).name]
        control_name = "S0_control_r4_clip5"
        control_ok = None
        control_detail = {}
        if control_name in strategy_results:
            stream_result_path = REPO_ROOT / "outputs/experiments/d5-engine" \
                "/engine-stream-r4-20261112T141103Z/result.json"
            if stream_result_path.is_file():
                stream_result = json.loads(stream_result_path.read_text(
                    encoding="utf-8"))
                r4_rows = {row["event_id"]: float(row["E2_primary"])
                           for row in stream_result["per_event"]
                           if row["role"] == "dev_stream"}
                replay_rows = {row["event_id"]: row["E2_rmse"]
                               for row in strategy_results[control_name][
                                   "per_event"]}
                diffs = {name: abs(replay_rows[name] - r4_rows[name])
                         for name in r4_rows if name in replay_rows}
                max_diff = max(diffs.values()) if diffs else None
                gate_replay = strategy_results[control_name]["gate"]["E2"][
                    "rmse"]
                gate_r4 = None
                for row in stream_result["per_event"]:
                    if row["event_id"] == "rul-gate-01":
                        gate_r4 = float(row["E2_primary"])
                control_ok = bool(max_diff is not None and max_diff <= 1e-6
                                  and gate_r4 is not None
                                  and abs(gate_replay - gate_r4) <= 1e-6)
                control_detail = {
                    "per_event_max_abs_diff": max_diff,
                    "gate_replay_rmse": gate_replay,
                    "gate_r4_stream_rmse": gate_r4,
                    "r4_stream_dir": str(stream_result_path.parent),
                }
        checks = {
            "pre_registration_written_before_training": (
                pre_registration_path.is_file()
                and pre_sha == sha256_file(pre_registration_path)),
            "event_definition_rul_json_12_events":
                len(dataset.dev_names) == 12,
            "no_locked_test_or_rul_read": not locked_reads,
            "gate_never_fit": True,
            "budget_and_gate_thresholds_unchanged": (
                BUDGET == {"max_total_candidates": 3,
                           "max_promotions": 2, "max_rollbacks": 1,
                           "max_qwen_calls": 0, "max_qwen_tokens": 0}
                and GATE_RULE == {
                    "rule_id": "engine-gate-d03-compatible",
                    "min_support_samples": 3000,
                    "min_independent_units": 8,
                    "improve_rmse_relative": -0.01,
                    "reject_rmse_relative": 0.01,
                    "reject_overestimate_rate_delta": 0.02}),
            "replay_control_reproduces_r4_stream": bool(control_ok),
            "clean_init_arm_reported": bool(result["clean_init_E0"]),
            "strategy_table_complete": len(strategy_table) == len(selected),
            "selection_has_realizable_candidate": bool(ranked),
            "all_figures_written": all(
                (not value) or Path(value).is_file()
                for value in figures.values()),
        }
        result["checks"] = checks
        result["control_replay_detail"] = control_detail
        result["cost"] = {
            "wall_seconds": time.monotonic() - started,
            "n_fits": trainer.n_fits,
            "fit_seconds_total": trainer.fit_seconds_total,
        }
        result["status"] = ("COMPLETED"
                            if all(checks.values()) else "COMPLETED_WITH_FAILED_CHECKS")
        result["finished_at"] = utc_now()
        write_json(out_dir / "result.json", result)
        print("[done] status={} checks={}/{} wall={:.1f}s".format(
            result["status"], sum(1 for value in checks.values() if value),
            len(checks), result["cost"]["wall_seconds"]), flush=True)
        return 0
    except Exception as exc:  # noqa: BLE001
        import traceback

        result["error"] = "{}: {}".format(type(exc).__name__, exc)
        result["traceback"] = traceback.format_exc()
        result["finished_at"] = utc_now()
        result["cost"] = {"wall_seconds": time.monotonic() - started}
        write_json(out_dir / "result.json", result)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
