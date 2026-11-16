#!/usr/bin/env python
"""生成并预注册 r5 气体配置（运行前写盘 + 记录 sha256）。

产出：
- ``configs/data_splits/gas_e0e2_mlp_full_r5.json``：r4 冻结计划的 r5 周期副本，唯一差异是
  ``initial_artifact`` 指向 r5 在 init_fit 上重训的新 M0 臂（并登记 r4 官方对照 sha /
  官方 baseline_dir / 证据路径），其余事件序、角色、holdout、样本规则、门控、晋升、回退、
  预算、指标口径逐字不变。
- ``configs/drift/gas_stream_r5.json``：r5 预注册 drift 配置。相对 r4 的变更只有两项：
  ① ``source.plan_config`` 指向 r5 计划（新 M0）；② ``trigger_rule`` 增加
  ``r5_schedule.train_on_scored_events=[1,4]``（机会时点，配对对照 = r4 冻结触发 P0）；
  ③ ``fit_rule.presets`` 增加并置顶 ``c46-heavy-replay-calibrated``（class4/6 重采样，
  总样本数不变），r4 三个预设原样保留在菜单里。
  ``gate_rule / monitoring / rollback_rule / budget / baseline_claim`` 与 r4 逐字相同。
- ``outputs/experiments/d5r5-gas/preregistration/<stamp>/``：预注册清单、两份配置原文快照、
  sha256、离线选参证据引用。

本脚本只写上述新文件，不修改任何既有 r1/r4 配置与 d5 产物。
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

REPO = Path(__file__).resolve().parents[1]
OUT_ROOT = REPO / "outputs" / "experiments" / "d5r5-gas"
PLAN_R4 = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full.json"
DRIFT_R4 = REPO / "configs" / "drift" / "gas_stream_r4.json"
PLAN_R5 = REPO / "configs" / "data_splits" / "gas_e0e2_mlp_full_r5.json"
DRIFT_R5 = REPO / "configs" / "drift" / "gas_stream_r5.json"

OFFICIAL_SHA = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
M0_SHA = "69dbc4ba950c11a50028f573ed1d470c5c784ce76bd98568c87e526ffedbd2aa"
M0_REL = ("outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/"
          "checkpoint.npz")
M0_BYTES = 132128
M0_EVIDENCE = ("outputs/experiments/d5r5-gas/gas-r5-m0-20261112T181159Z/"
               "m0_report.json")
OFFLINE_TRAJ = ("outputs/experiments/d5r5-gas/gas-r5-traj-r5m0-"
                "20261112T181352Z/trajectory.json")
OFFLINE_SANITY = ("outputs/experiments/d5r5-gas/gas-r5-sanity-"
                  "20261112T181126Z/sanity.json")


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build_plan_r5(plan_r4: Dict[str, Any]) -> Dict[str, Any]:
    plan = copy.deepcopy(plan_r4)
    plan["plan_id"] = "GAS-MLP-E0E2-FULL-R5"
    plan["plan_version"] = "zxe-plan/2026-11-13-r5"
    plan["title"] = ("气体官方 MLP 全层续训 E0/E2 独立入口：batch3–8 六事件"
                     "（cycle r5；新 M0 重训臂 + 机会时点触发 + c46-heavy 回放预设）")
    plan["status"] = "pre_registered_before_run"
    plan["status_note"] = (
        "cycle r5 预注册（2026-11-13，gas-opt）：相对 r4 计划，唯一变化是把 "
        "initial_artifact 从官方 checkpoint 换为在 init_fit（batch1+batch2 去 20% "
        "旧域留出 = 1349 行，部署前已获准数据）上重训的 r5 初始 MLP（新 M0 臂，"
        "GT4 重训）；r4 官方 checkpoint 作为对照臂保留（control_artifact_sha256）。"
        "事件序、角色划分、旧域 holdout、样本规则、门控阈值、晋升/回退/预算、"
        "固定六类等权 Macro-F1 口径与 r4 逐字一致。batch3–8 已被历史周期观察，"
        "本周期仍是 DEV_REPLAY 开发回放，不是独立证据；batch9/10 继续锁定。")
    plan["created_at"] = _utc_now()
    plan["author"] = "gas-opt"
    plan["cycle"] = "r5"
    plan["evidence_scope"] = "DEV_REPLAY_OBSERVED_BATCHES"
    plan["independent_evidence"] = False
    plan["independent_evidence_statement"] = (
        "r5 的 batch3–8 已被 r1/r2/r4 及本轮离线因果轨迹观察，属于 DEV_REPLAY，"
        "不是独立证据，不能作为外推/泛化成绩；独立评价只能来自 locked_final "
        "(batch9/10) 或官方 B 流，本轮按授权仍不解锁 batch9/10。r5 结论与 r4 结论"
        "必须分列引用，不得合并成一个数字。")

    initial = copy.deepcopy(plan["initial_artifact"])
    initial.update({
        "selection": "r5_retrained_initial_mlp_from_init_fit",
        "path": M0_REL,
        "sha256": "sha256:" + M0_SHA,
        "bytes": M0_BYTES,
        "format": "contest.cpu-mlp.v1",
        "steps": 330,
        "epochs": 30,
        "seed": 42,
        "hidden": 32,
        "parameter_count": 4326,
        "feature_count": 128,
        "r5_retrained_initial": True,
        "baseline_dir": "outputs/d0-1/baseline/A",
        "control_artifact_sha256": "sha256:" + OFFICIAL_SHA,
        "control_artifact_note": (
            "r4 官方 checkpoint（只用官方 public/train.jsonl=batch1 445 行训练）"
            "作为 r4 对照臂保留；r5 正式 stream 同时复跑 r4 配置作配对对照。"),
        "evidence": M0_EVIDENCE,
        "provenance": {
            "init_fit_rows": 1349,
            "init_fit_class_counts": {"1": 203, "2": 345, "3": 146, "4": 111,
                                      "5": 481, "6": 63},
            "training_semantics": "官方 baselines/model.py Model（classification，"
                                  "hidden=32，128 维特征，Adam，lr=0.003，bs=128，"
                                  "grad clip 5，focal/加权扩展由 r4 已验收的进程内"
                                  "损失实现提供）",
            "hyperparameter_selection": (
                "只用 init_fit 内部 5 折分层 CV（seed=20261113）× seeds {42,7,123} "
                "的验证集 fixed6 macro-F1 均值；选中 official-ce-ep30"
                "（CV macro=0.976016）。batch3–8 任何标签未参与初始模型选择。"),
            "label_scope": "batch1+batch2 的 80% 行（init_fit），部署前已获准公开初始数据",
            "not_seen": ["gas.batch3..gas.batch8", "gas.batch9", "gas.batch10"],
        },
    })
    plan["initial_artifact"] = initial
    plan["roles"]["init_fit"]["r5_note"] = (
        "r5 在该角色数据上重训初始 MLP（新 M0 臂）；旧域 holdout 规则与 r4 相同，"
        "holdout 行仍只做 old_domain_audit，不进入初始模型训练。")
    plan["r5_changes"] = {
        "single_main_change_initial": "initial_artifact 重训（G4，新 M0 臂）",
        "paired_controls": [
            "r4 官方 checkpoint 臂（0.688993，r4 正式 run + 本轮 r4 配置复跑）",
            "r5 M0 + r4 原触发（离线因果轨迹，隔离触发语义）",
            "r5 M0 + 机会触发 + r4 预设（离线，隔离回放预设）"],
        "frozen_unchanged": ["event_rounds", "roles", "holdout_rules", "streams",
                             "gate_rule", "promotion_rule", "rollback_rule",
                             "budget", "metric_policy", "aggregation_policy"],
    }
    return plan


def build_drift_r5(drift_r4: Dict[str, Any]) -> Dict[str, Any]:
    drift = copy.deepcopy(drift_r4)
    drift["config_id"] = "gas-stream-r5"
    drift["description"] = (
        "气体任务第五轮（r5）：batch3-8 六个真实事件。E0 静态臂与 E2 自适应臂同起点，"
        "初始制品= r5 在 init_fit 上重训的新 M0（sha256 69dbc4ba…，r4 官方 checkpoint "
        "作为对照臂保留）。相对 r4 的变更：① 新 M0 初始制品；② trigger_rule 增加"
        "预注册机会时点 r5_schedule.train_on_scored_events=[1,4]（dev-01 bootstrap "
        "用上最早合法释放标签；dev-04 为最后一次晋升仍能影响已评分批的训练机会），"
        "与 r4 冻结触发做同预算配对；③ fit_rule 置顶新预设 c46-heavy-replay-calibrated"
        "（class4/6 重采样回放，总样本数/步数不变），r4 三个预设原样保留。"
        "gate_rule/monitoring/rollback_rule/budget/baseline_claim 与 r4 逐字相同；"
        "batch9/10 锁定未读。")
    drift["preregistered"] = True
    drift["preregistration"] = {
        "created_at": _utc_now(),
        "author": "gas-opt",
        "plan_config": "configs/data_splits/gas_e0e2_mlp_full_r5.json",
        "initial_artifact_sha256": "sha256:" + M0_SHA,
        "control_initial_artifact_sha256": "sha256:" + OFFICIAL_SHA,
        "offline_selection_evidence": {
            "sanity_reproduce_r4": OFFLINE_SANITY,
            "causal_trajectory_matrix": OFFLINE_TRAJ,
            "note": "离线选择基于冻结触发/门控/预算的因果轨迹仿真（DEV_REPLAY）："
                    "新 M0 + dev-01/dev-04 机会时点 + c46-heavy 回放离线 E2 均值 "
                    "0.759286；r4 官方 + r4 触发离线精确复现 0.688993。离线值是"
                    "DEV_REPLAY 预估，不是在线成绩。"},
        "single_changes_vs_r4": [
            "initial_artifact: 官方 checkpoint → r5 重训 M0",
            "trigger_rule: 增加 r5_schedule（[1,4]），原三条 clauses 保留（作为非调度事件的"
            "兜底证据条款，语义不变）",
            "fit_rule.presets: 新增并置顶 c46-heavy-replay-calibrated",],
        "paired_controls": ["r4 官方配置同数据流复跑（configs/drift/gas_stream_r4.json）"],
    }
    drift["source"]["plan_config"] = "configs/data_splits/gas_e0e2_mlp_full_r5.json"
    drift["trigger_rule"] = copy.deepcopy(drift_r4["trigger_rule"])
    drift["trigger_rule"]["rule_id"] = "gas-trigger-r5-scheduled-opportunity"
    drift["trigger_rule"]["r4_clauses_unchanged"] = True
    drift["trigger_rule"]["r5_schedule"] = {
        "rule_id": "gas-r5-opportunity-schedule",
        "train_on_scored_events": [1, 4],
        "rationale": (
            "机会成本/时点门控（只用已评分事件数，不读评估批标签）：事件 1 评分后是"
            "最早合法使用释放标签的时点，训练的第 1 个候选可在事件 2 前向门控、事件 3 "
            "生效；事件 4 是最后一个‘训练→下一事件门控→再下一事件生效（=事件 6，最后一个"
            "已评分批）’仍能影响评分的时点，因此第 2 个候选安排在事件 4。事件 5 训练只能"
            "门控事件 6、无后续生效批，属零收益，故不训练。"),
        "budget_unchanged": True,
        "gate_unchanged": True,
        "paired_r4_trigger": "configs/drift/gas_stream_r4.json trigger_rule"
                             "（r1/r2 冻结条款，无调度）",
        "note": "调度只决定‘何时训练’，是否训练仍受 max_total_candidates=3、"
                "pending candidate、未来事件存在等既有冻结条件约束；候选仍需通过"
                "冻结门控与晋升规则。原三条 clauses 在非调度事件上照常评估（本配置中"
                "它们只在事件 2/3/5/6 兜底，若命中且预算允许仍可训练——与 r4 语义一致，"
                "不在 r5 调度点强制 KEEP）。",
    }
    drift["trigger_rule"]["source"] = (
        "r1/r2 冻结条款（逐字不变）+ r5 预注册机会时点调度（gas-opt 2026-11-13）")

    presets = [
        {
            "preset_id": "c46-heavy-replay-calibrated",
            "description": "class4/6 重采样回放（class4+6 目标占 34%，总样本数/训练步数不变）"
                           "+ label smoothing(0.05) + 逆 sqrt 类权重 + 逐类先验校准"
                           "（甲苯额外增益、乙醛温和提升）：r5 默认路径",
            "epochs": 5,
            "learning_rate": 0.003,
            "batch_size": 128,
            "seed": 42,
            "replay": "class46_heavy",
            "class_weights": {"formula": "inverse_sqrt"},
            "loss_variant": {"label_smoothing": 0.05},
            "predict_calibration": {
                "kind": "prior_boost", "tau": 0.3,
                "per_class_tau": {"4": 0.15}, "extra_boost": {"6": 1.5}},
        },
    ]
    presets.extend(copy.deepcopy(drift_r4["fit_rule"]["presets"]))
    drift["fit_rule"] = copy.deepcopy(drift_r4["fit_rule"])
    drift["fit_rule"]["sample_policy"] = (
        "r5：样本集合/总样本数与 r2/r4 相同（init_fit + 已评分事件，不含门控/未来事件）；"
        "c46-heavy-replay-calibrated 预设先按 class4/6 重采样回放（同总样本数，"
        "只使用拟合池内已获准历史标签），再训练；其余预设不改样本集合。")
    drift["fit_rule"]["presets"] = presets
    drift["decision"]["menu_presets"] = [item["preset_id"] for item in presets]
    drift["decision"]["rule_default_preset"] = presets[0]["preset_id"]
    drift["decision"]["note"] = (
        "rule 路径按冻结规则取 fit_rule 第一个预设（=c46-heavy-replay-calibrated）；"
        "菜单保留 r4 三个预设供 Qwen/Mock 提案引用（本 config 规则路径预注册）。")
    return drift


def main() -> int:
    started = time.time()
    if not (REPO / M0_REL).is_file():
        raise SystemExit("缺少 r5 M0 制品: {}".format(M0_REL))
    plan_r4 = _read_json(PLAN_R4)
    drift_r4 = _read_json(DRIFT_R4)
    plan_r5 = build_plan_r5(plan_r4)
    drift_r5 = build_drift_r5(drift_r4)
    _write_json(PLAN_R5, plan_r5)
    _write_json(DRIFT_R5, drift_r5)
    plan_sha = _sha256(PLAN_R5)
    drift_sha = _sha256(DRIFT_R5)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prereg_dir = OUT_ROOT / "preregistration" / "gas-r5-prereg-{}".format(stamp)
    prereg_dir.mkdir(parents=True, exist_ok=True)
    (prereg_dir / "gas_e0e2_mlp_full_r5.json").write_bytes(PLAN_R5.read_bytes())
    (prereg_dir / "gas_stream_r5.json").write_bytes(DRIFT_R5.read_bytes())
    manifest = {
        "schema": "zxe-gas-r5-preregistration/1.0",
        "created_at": _utc_now(),
        "author": "gas-opt",
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY_OBSERVED_BATCHES",
        "task": "A",
        "configs": {
            "plan": {"path": str(PLAN_R5.relative_to(REPO)),
                     "sha256": plan_sha,
                     "snapshot": "gas_e0e2_mlp_full_r5.json"},
            "drift": {"path": str(DRIFT_R5.relative_to(REPO)),
                      "sha256": drift_sha,
                      "snapshot": "gas_stream_r5.json"},
        },
        "initial_artifacts": {
            "r5_m0": {"path": M0_REL, "sha256": "sha256:" + M0_SHA,
                      "bytes": M0_BYTES, "evidence": M0_EVIDENCE},
            "r4_official_control": {"path": "outputs/d0-1/baseline/A/checkpoint.npz",
                                    "sha256": "sha256:" + OFFICIAL_SHA,
                                    "note": "对照臂保留；正式 run 同时复跑 r4 配置"},
        },
        "frozen_unchanged_vs_r4": {
            "gate_rule": True, "monitoring": True, "rollback_rule": True,
            "budget": {"max_total_candidates": 3, "max_promotions": 2,
                       "max_rollbacks": 1, "max_qwen_calls": 0,
                       "max_qwen_tokens": 0},
            "metric_policy": "gas-fixed6-r2（六类等权 Macro-F1，缺失类按 0）",
            "scoring": "与 r4 相同，未放宽任何门槛/预算/聚合口径",
        },
        "changes_vs_r4": [
            "G4：initial_artifact 换为 r5 在 init_fit 上重训的新 M0（sha 69dbc4ba…）",
            "G1/G3：trigger_rule 增加 r5_schedule.train_on_scored_events=[1,4]"
            "（机会时点；与 r4 冻结触发同预算配对）",
            "候选预设新增并置顶 c46-heavy-replay-calibrated（class4/6 重采样，"
            "总样本数与步数不变；r4 三预设保留）",
        ],
        "offline_selection": {
            "sanity_reproduce_r4": OFFLINE_SANITY,
            "causal_trajectory": OFFLINE_TRAJ,
            "selected_offline_e2_mean": 0.759286,
            "disclaimer": "DEV_REPLAY 离线因果轨迹预估值，不是在线成绩；正式 stream "
                          "结果以 result.json/per_event.json 为准。",
        },
        "run_plan": {
            "command": "./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py "
                       "stream --task A --config configs/drift/gas_stream_r5.json "
                       "--decision-policy rule --out-root outputs/experiments/d5r5-gas "
                       "--experiment-id gas-r5-<UTCstamp>",
            "paired_control_command": "同上，--config configs/drift/gas_stream_r4.json "
                                      "--experiment-id gas-r4-control-<UTCstamp>",
        },
    }
    manifest["configs"]["plan"]["sha256_raw"] = plan_sha
    manifest["configs"]["drift"]["sha256_raw"] = drift_sha
    _write_json(prereg_dir / "preregistration.json", manifest)
    print("PLAN_R5={} sha256={}".format(PLAN_R5.relative_to(REPO), plan_sha))
    print("DRIFT_R5={} sha256={}".format(DRIFT_R5.relative_to(REPO), drift_sha))
    print("PREREG_DIR={}".format(prereg_dir))
    print("WALL={}s".format(round(time.time() - started, 3)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
