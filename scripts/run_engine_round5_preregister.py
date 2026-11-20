"""第五轮发动机正式 stream 配置预注册（先落盘、记录 sha256，再由 harness 运行）。

生成两个新配置文件（不覆盖任何既有 r1/r4 配置）：
- ``configs/drift/engine_stream_r5.json``（主配置：dev pooled 最优的规则流可实现
  preset ``engine-temporal-histgb-cond-r5`` 排在 ``fit_rule.presets[0]``，
  rule 触发默认训练它）；
- ``configs/drift/engine_stream_r5_conservative.json``（保守配置：推理侧工况内
  有界残差校正 preset ``engine-temporal-histgb-cond-residual-r5`` 排第一）。

冻结语义保证（可审计）：
- ``source / baseline_claim / budget / trigger_rule / gate_rule / monitoring /
  rollback_rule / qwen / decision.policy`` 从 ``engine_stream_r4.json``
  **深拷贝**，脚本断言与 r4 逐字段相同（不放宽门槛/预算/评分口径）；
- 只改 ``config_id / description / fit_rule.presets（顺序+新增 preset）/
  decision.menu_presets / preset_evidence``。

预注册记录写到 ``outputs/experiments/d5r5-engine/engine-r5-prereg-<stamp>/``：
两份配置的 sha256、对应离线因果回放证据的 ``pre_registration.json`` /
``result.json`` sha256、冻结字段一致性断言结果、preset→replay 证据映射。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
R4_CONFIG = REPO_ROOT / "configs" / "drift" / "engine_stream_r4.json"
R5_MAIN = REPO_ROOT / "configs" / "drift" / "engine_stream_r5.json"
R5_CONSERVATIVE = (
    REPO_ROOT / "configs" / "drift" / "engine_stream_r5_conservative.json")
REPLAY_RUN = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine" \
    / "engine-r5-replay-02"
ORACLE_RUN = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine" \
    / "engine-r5-oracle-01"
PREREG_ROOT = REPO_ROOT / "outputs" / "experiments" / "d5r5-engine"

# 与 r4 配置逐字相同、运行期不得改动的字段（断言用）
FROZEN_FIELDS = ("source", "baseline_claim", "budget", "trigger_rule",
                 "gate_rule", "monitoring", "rollback_rule")
FROZEN_DECISION_POLICY = "rule"

MAIN_PRESET = {
    "preset_id": "engine-temporal-histgb-cond-r5",
    "description": "工况感知 30 周期因果窗口摘要（21 维工况内归一化传感器 + 6 槽"
                   "工况 one-hot → 191 维摘要）+ HistGB（200 树/depth6/lr0.1/"
                   "min_leaf50/l2=1，与 r4 temporal_histgb 同参，唯一改动=工况"
                   "感知特征）；工况识别只用推理时可得 settings[0..2] 在拟合侧"
                   "确定性 k-means（k<=6, seed42），不使用任何标签。r5 离线因果"
                   "回放：dev pooled −7.95%、FD002/FD004 均改善、FD003 门控 −8.17%"
                   "（2 候选/2 晋升/1 回滚，均在预算内）。",
    "kind": "temporal_histgb_cond",
    "custom_trainer_module": "zhixun_engine.tasks.engine_rul.round5",
    "params": {
        "max_iter": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
        "random_state": 42,
        "window": 30,
        "n_conditions": 6,
    },
}
CONSERVATIVE_PRESET = {
    "preset_id": "engine-temporal-histgb-cond-residual-r5",
    "description": "推理侧工况内校正（不改 base）：官方 MLP 输出 + 工况感知 30 周期"
                   "摘要（191 维）+ 官方预测通道 → HistGB 残差；单样本校正幅度上限"
                   " ±25 cycles。r5 离线因果回放：dev pooled −3.53%、FD002/FD004"
                   " 全事件不劣、FD003 门控 0.00%（1 晋升/1 回滚，预算内）；"
                   "verdict 预计 IMPROVE（无 >+2% 事件）。",
    "kind": "temporal_histgb_cond_residual",
    "custom_trainer_module": "zhixun_engine.tasks.engine_rul.round5",
    "params": {
        "max_iter": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
        "random_state": 42,
        "window": 30,
        "n_conditions": 6,
        "clip_cycles": 25.0,
    },
}
# 保留 r4 已登记 preset（菜单注册；rule 只用 presets[0]）——参数逐字沿用 r4。
R4_PRESET_IDS = ("engine-residual-unitrel-clip5-r4",
                 "engine-residual-unitrel-clip10-r4",
                 "engine-temporal-ridge-r4",
                 "continuation-lr0.0002")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def build_config(*, r4: Mapping[str, Any], preset: Mapping[str, Any],
                 config_id: str, description: str,
                 replay_evidence: Mapping[str, Any]
                 ) -> Dict[str, Any]:
    config = json.loads(json.dumps(r4))  # deep copy（保序）
    config["config_id"] = config_id
    config["description"] = description
    config["preset_evidence"] = dict(replay_evidence)
    presets: List[Dict[str, Any]] = [json.loads(json.dumps(preset))]
    for item in r4["fit_rule"]["presets"]:
        if str(item.get("preset_id")) in {str(preset["preset_id"])}:
            continue
        presets.append(json.loads(json.dumps(item)))
    config["fit_rule"] = dict(r4["fit_rule"])
    config["fit_rule"]["presets"] = presets
    config["fit_rule"]["custom_trainer_module"] = (
        "zhixun_engine.tasks.engine_rul.round5")
    config["decision"] = dict(r4["decision"])
    config["decision"]["menu_presets"] = [
        str(item["preset_id"]) for item in presets]
    return config


def assert_frozen(r5: Mapping[str, Any], r4: Mapping[str, Any]) -> Dict[str, Any]:
    mismatches: List[str] = []
    for field in FROZEN_FIELDS:
        if json.dumps(r5.get(field), ensure_ascii=False, sort_keys=True) != \
                json.dumps(r4.get(field), ensure_ascii=False, sort_keys=True):
            mismatches.append(field)
    if str(r5["decision"].get("policy")) != FROZEN_DECISION_POLICY:
        mismatches.append("decision.policy")
    return {"frozen_fields": list(FROZEN_FIELDS),
            "frozen_fields_identical": not mismatches,
            "mismatches": mismatches,
            "decision_policy": FROZEN_DECISION_POLICY}


def load_oracle_evidence(path: Path) -> Dict[str, Any]:
    """13 次重训 OFFLINE_ORACLE_HEADROOM 证据（仅诊断上界，不作线上策略）。"""

    result_path = path / "result.json"
    prereg_path = path / "pre_registration.json"
    if not result_path.is_file():
        return {"available": False, "path": str(path)}
    result = json.loads(result_path.read_text(encoding="utf-8"))
    oracle = dict(result.get("offline_oracle_headroom") or {})
    summaries = {}
    table_path = path / "tables" / "strategy_summaries.json"
    if table_path.is_file():
        summaries = json.loads(table_path.read_text(encoding="utf-8"))
    cond = dict(summaries.get("S9_oracle_online_histgb_cond") or {})
    return {
        "available": True,
        "path": str(path),
        "label": "OFFLINE_ORACLE_HEADROOM",
        "note": "逐事件因果重训（13 次拟合）的因果上界；受离线预算外训练次数"
                "限制，不能在线实现；仅作诊断，不参与线上策略选择。",
        "result_json_sha256": sha256_file(result_path),
        "pre_registration_sha256": sha256_file(prereg_path),
        "replay_online_cond": {
            "dev_pooled_E2_rmse": cond.get("dev_pooled_E2_rmse"),
            "dev_relative": cond.get("dev_relative"),
            "gate_FD003_relative": (cond.get("gate_FD003") or {}).get(
                "relative"),
            "FD002_relative": (cond.get("by_subset") or {}).get(
                "FD002", {}).get("relative"),
            "FD004_relative": (cond.get("by_subset") or {}).get(
                "FD004", {}).get("relative"),
            "n_fits": cond.get("fit_count_this_strategy"),
            "fit_seconds": cond.get("fit_seconds_this_strategy"),
        } if cond else None,
        "r4_reference_online_temporal_histgb": oracle.get(
            "r4_online_temporal_histgb"),
    }


def load_replay_evidence(path: Path) -> Dict[str, Any]:
    result_path = path / "result.json"
    prereg_path = path / "pre_registration.json"
    if not result_path.is_file():
        raise SystemExit("缺少离线回放结果: {}".format(result_path))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    selection = dict(result.get("selection") or {})
    summaries = {}
    table_path = path / "tables" / "strategy_summaries.json"
    if table_path.is_file():
        summaries = json.loads(table_path.read_text(encoding="utf-8"))
    chosen = selection.get("selected_strategy")

    def summary_for(strategy: str) -> Dict[str, Any]:
        item = dict(summaries.get(strategy) or {})
        return {
            "strategy": strategy,
            "dev_pooled_E2_rmse": item.get("dev_pooled_E2_rmse"),
            "dev_relative": item.get("dev_relative"),
            "FD002_relative": (item.get("by_subset") or {}).get(
                "FD002", {}).get("relative"),
            "FD004_relative": (item.get("by_subset") or {}).get(
                "FD004", {}).get("relative"),
            "gate_FD003_relative": (item.get("gate_FD003") or {}).get(
                "relative"),
            "n_candidates": item.get("n_candidates"),
            "n_promotions": item.get("n_promotions"),
            "n_rollbacks": item.get("n_rollbacks"),
            "budget_ok": item.get("budget_ok"),
            "seen_relative": (item.get("seen_unseen") or {}).get(
                "seen", {}).get("relative"),
            "unseen_relative": (item.get("seen_unseen") or {}).get(
                "unseen", {}).get("relative"),
        }

    return {
        "note": "preset 级离线因果回放证据（与 stream 同一 fit_candidate_payload/"
                "predict_payload 实现、同一事件顺序、同一预算/门控/监测/回滚语义）。",
        "replay_run_dir": str(path),
        "replay_result_json_sha256": sha256_file(result_path),
        "replay_pre_registration_sha256": sha256_file(prereg_path),
        "replay_status": result.get("status"),
        "replay_checks_all_true": all(
            bool(value) for value in (result.get("checks") or {}).values()),
        "selection_rule": selection.get("rule"),
        "selected_strategy": chosen,
        "selected_preset_id": selection.get("selected_preset_id"),
        "main_preset_evidence": summary_for("S2_histgb_cond_r4trigger"),
        "conservative_preset_evidence": summary_for(
            "S7_histgb_cond_residual_r4trigger"),
        "r4_control_evidence": summary_for("S0_control_r4_clip5"),
        "offline_oracle_headroom": result.get("offline_oracle_headroom"),
        "e2_root_cause_summary": {
            "temporal_histgb_online_relative":
                (result.get("e2_root_cause") or {}).get(
                    "temporal_histgb_ONLINE", {}).get(
                    "overall_relative_vs_E0"),
            "clean_init_E0_dev_relative":
                (result.get("clean_init_E0") or {}).get(
                    "dev_relative_vs_official"),
        },
    }


def main(argv: "list[str] | None" = None) -> int:
    parser = argparse.ArgumentParser(description="发动机 r5 stream 配置预注册")
    parser.add_argument("--force", action="store_true",
                        help="允许覆盖已存在但内容不同的 r5 配置（默认拒绝）")
    args = parser.parse_args(argv)
    r4 = json.loads(R4_CONFIG.read_text(encoding="utf-8"))
    for field in FROZEN_FIELDS:
        if field not in r4:
            raise SystemExit("r4 配置缺少冻结字段: {}".format(field))
    evidence = load_replay_evidence(REPLAY_RUN)
    r4_presets = {str(item.get("preset_id")): item
                  for item in r4["fit_rule"]["presets"]}
    missing = [preset_id for preset_id in R4_PRESET_IDS
               if preset_id not in r4_presets]
    if missing:
        raise SystemExit("r4 配置缺少待保留 preset: {}".format(missing))

    main_config = build_config(
        r4=r4, preset=MAIN_PRESET, config_id="engine-stream-r5",
        description=(
            "发动机 C-RUL 第五轮真实漂移数据流（工况感知 + HistGB 30 周期在线化）："
            "dev 事件=configs/data_splits/rul.json streams.dev 12 事件（FD002 1-260 "
            "六批 + FD004 1-249 六批，509 台整机）按到达顺序；init_fit=FD001 train "
            "1-60（11942 行，获准公开训练轨迹）；候选只用 init_fit + 已评分事件整机；"
            "前向门控=下一到达事件中未参与拟合的整机；门控 FD003 86-100 与审计 "
            "FD001 86-100 只做独立门控/审计、不拟合；init_valid=FD001 61-80 只作"
            "拟合验证不参与候选；官方 test/RUL 锁定文件从不打开。第五轮主候选="
            "engine-temporal-histgb-cond-r5（工况感知 30 周期 HistGB）：trigger/"
            "gate/monitoring/rollback/budget 与 r4 逐字冻结语义相同，唯一改动为"
            "fit_rule.presets[0]（rule 默认训练）+ 新增工况感知 preset；离线因果"
            "回放 dev pooled −7.95%、FD003 门控 −8.17%。")
        , replay_evidence=evidence)
    conservative_config = build_config(
        r4=r4, preset=CONSERVATIVE_PRESET,
        config_id="engine-stream-r5-conservative",
        description=(
            "发动机 C-RUL 第五轮真实漂移数据流（保守档：推理侧工况内校正）：与 "
            "engine_stream_r5.json 同数据角色/同冻结语义，唯一改动=fit_rule.presets[0] "
            "为 engine-temporal-histgb-cond-residual-r5（官方 MLP 输出 + 工况感知摘要 "
            "HistGB 残差，单样本校正上限 ±25 cycles，不改 base）；离线因果回放 dev "
            "pooled −3.53%、FD003 门控 0.00%、全事件无 >+2% 恶化。"),
        replay_evidence=evidence)
    frozen_main = assert_frozen(main_config, r4)
    frozen_conservative = assert_frozen(conservative_config, r4)
    if not frozen_main["frozen_fields_identical"] or \
            not frozen_conservative["frozen_fields_identical"]:
        raise SystemExit("冻结字段被意外改动: {} / {}".format(
            frozen_main["mismatches"], frozen_conservative["mismatches"]))
    if R5_MAIN.exists():
        existing = R5_MAIN.read_text(encoding="utf-8")
        candidate = json.dumps(main_config, ensure_ascii=False, indent=2) + "\n"
        if existing != candidate and not args.force:
            raise SystemExit("engine_stream_r5.json 已存在且内容不同；"
                             "预注册后不得改动（--force 仅限开发期）")
    if R5_CONSERVATIVE.exists():
        existing = R5_CONSERVATIVE.read_text(encoding="utf-8")
        candidate = json.dumps(conservative_config, ensure_ascii=False,
                               indent=2) + "\n"
        if existing != candidate and not args.force:
            raise SystemExit("engine_stream_r5_conservative.json 已存在且内容"
                             "不同；预注册后不得改动（--force 仅限开发期）")
    main_sha = write_json(R5_MAIN, main_config)
    conservative_sha = write_json(R5_CONSERVATIVE, conservative_config)

    prereg_dir = PREREG_ROOT / "engine-r5-prereg-{}".format(utc_stamp())
    while prereg_dir.exists():
        prereg_dir = PREREG_ROOT / "engine-r5-prereg-{}".format(utc_stamp())
    record = {
        "schema": "zxe-engine-round5-stream-prereg/1.0",
        "stage": "d5r5-engine",
        "created_at": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "purpose": "预注册第五轮发动机正式 stream 配置（运行前落盘）；"
                   "运行后配置与 sha256 不得改动。",
        "r4_reference_config": {
            "path": str(R4_CONFIG),
            "sha256": sha256_file(R4_CONFIG),
        },
        "frozen_semantics": {
            "rule": "source/baseline_claim/budget/trigger_rule/gate_rule/"
                    "monitoring/rollback_rule 与 engine_stream_r4.json 逐字段"
                    "相同（脚本断言）；decision.policy=rule。",
            "main": frozen_main,
            "conservative": frozen_conservative,
        },
        "configs": {
            "engine_stream_r5": {
                "path": str(R5_MAIN),
                "sha256": main_sha,
                "role": "主配置（dev pooled 最优规则流可实现 preset 排 presets[0]）",
                "presets_order": [str(item["preset_id"])
                                  for item in main_config["fit_rule"]["presets"]],
                "custom_trainer_module":
                    main_config["fit_rule"]["custom_trainer_module"],
            },
            "engine_stream_r5_conservative": {
                "path": str(R5_CONSERVATIVE),
                "sha256": conservative_sha,
                "role": "保守配置（推理侧工况内有界残差校正排 presets[0]）",
                "presets_order": [str(item["preset_id"])
                                  for item in conservative_config["fit_rule"]
                                  ["presets"]],
                "custom_trainer_module":
                    conservative_config["fit_rule"]["custom_trainer_module"],
            },
        },
        "offline_replay_evidence": evidence,
        "offline_oracle_evidence": load_oracle_evidence(ORACLE_RUN),
        "run_plan": [
            "./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py "
            "stream --task C --config configs/drift/engine_stream_r5.json "
            "--decision-policy rule --out-root outputs/experiments/d5r5-engine "
            "--experiment-id engine-r5-main-<UTCstamp>",
            "./.venv/Scripts/python.exe -X utf8 scripts/run_unified_harness.py "
            "stream --task C --config "
            "configs/drift/engine_stream_r5_conservative.json "
            "--decision-policy rule --out-root outputs/experiments/d5r5-engine "
            "--experiment-id engine-r5-conservative-<UTCstamp>",
        ],
        "note": "运行 result.json.config_sha256 必须等于上表 sha256；"
                "运行后本记录不得修改。",
    }
    prereg_path = prereg_dir / "preregistration.json"
    prereg_sha = write_json(prereg_path, record)
    print("[prereg] main  {} sha256={}".format(R5_MAIN, main_sha))
    print("[prereg] cons  {} sha256={}".format(R5_CONSERVATIVE,
                                              conservative_sha))
    print("[prereg] record {} sha256={}".format(prereg_path, prereg_sha))
    print("[prereg] frozen_fields_identical={} / {}".format(
        frozen_main["frozen_fields_identical"],
        frozen_conservative["frozen_fields_identical"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
