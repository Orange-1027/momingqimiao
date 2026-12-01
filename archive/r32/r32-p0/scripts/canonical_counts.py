"""Compute the canonical R32-P0 headline counts from every delivered database.

Outputs data/canonical_counts.json plus a markdown table snippet used by the report.

Sources:
  data/r32p0_experiments.sqlite      unified trajectory DB (required)
  kb/r32p0_kb.sqlite                 knowledge base (optional)
  datasets/datasets.sqlite or         post-training candidate datasets (optional; JSONL counts as fallback)
  datasets/*/summary.json
  work/training_evidence.json        independent training-event counter (optional)
  extraction/**/summary.json         extraction agents' own summaries (for reconciliation)
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def q(con, sql, default=None):
    try:
        row = con.execute(sql).fetchone()
        return row[0] if row else default
    except sqlite3.Error:
        return default


def count_jsonl(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.strip():
                n += 1
    return n


def main() -> int:
    out = {"generated_at": C.now_iso(), "sources": {}, "counts": {}, "definitions": {}, "reconciliation": {}}
    db = C.DATA_DIR / "r32p0_experiments.sqlite"
    if not db.exists():
        print("missing unified DB", db)
        return 1
    con = sqlite3.connect(db)
    out["sources"]["trajectory_db"] = str(db)

    counts = out["counts"]
    # --- coverage / scale -------------------------------------------------
    counts["files_indexed"] = q(con, "SELECT COUNT(*) FROM sources")
    counts["report_assets"] = q(con, "SELECT COUNT(*) FROM report_assets")
    counts["report_assets_docs"] = q(con, "SELECT COUNT(*) FROM report_assets WHERE doc_type != 'git_commit' AND doc_type != 'commit'")
    counts["git_commits"] = q(con, "SELECT COUNT(*) FROM report_assets WHERE doc_type IN ('git_commit','commit')")
    counts["swanlab_runs"] = q(con, "SELECT COUNT(*) FROM swanlab_runs")
    counts["swanlab_runs_by_kind"] = dict(con.execute(
        "SELECT run_kind, COUNT(*) FROM swanlab_runs GROUP BY run_kind").fetchall())

    # --- experiments ------------------------------------------------------
    counts["experiment_units_total"] = q(con, "SELECT COUNT(*) FROM experiments")
    counts["experiment_units_training_related"] = q(
        con, "SELECT COUNT(*) FROM experiments WHERE experiment_kind != 'qwen_session'")
    counts["real_industrial_training_units"] = q(
        con, "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1")
    counts["real_training_by_task"] = dict(con.execute(
        "SELECT COALESCE(task,'unknown'), COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY 1").fetchall())
    counts["real_training_by_round"] = dict(con.execute(
        "SELECT COALESCE(round,'unknown'), COUNT(*) FROM experiments WHERE is_real_industrial_training=1 GROUP BY 1 ORDER BY MIN(round_index)").fetchall())
    counts["experiment_kind_distribution"] = dict(con.execute(
        "SELECT experiment_kind, COUNT(*) FROM experiments GROUP BY 1 ORDER BY 2 DESC").fetchall())
    counts["protocol_distribution"] = dict(con.execute(
        "SELECT protocol, COUNT(*) FROM experiments GROUP BY 1").fetchall())

    # --- recoverable trajectories ----------------------------------------
    counts["recoverable_full_trajectories_q2q3"] = q(
        con, """SELECT COUNT(*) FROM experiments
                WHERE quality_grade IN ('Q2','Q3')
                  AND (n_steps > 0 OR extra_json LIKE '%"recoverability": "full"%')""")
    counts["recoverable_full_trajectories_q3"] = q(
        con, """SELECT COUNT(*) FROM experiments WHERE quality_grade='Q3'
                  AND (n_steps > 0 OR extra_json LIKE '%"recoverability": "full"%')""")
    counts["quality_grade_distribution"] = dict(con.execute(
        "SELECT COALESCE(quality_grade,'unknown'), COUNT(*) FROM experiments GROUP BY 1").fetchall())
    counts["steps"] = q(con, "SELECT COUNT(*) FROM steps")
    counts["candidates"] = q(con, "SELECT COUNT(*) FROM candidates")
    counts["lineage_edges"] = q(con, "SELECT COUNT(*) FROM lineage")
    counts["experiments_with_steps"] = q(con, "SELECT COUNT(DISTINCT experiment_uid) FROM steps")
    counts["promotion_distribution"] = dict(con.execute(
        "SELECT promotion_result, COUNT(*) FROM experiments GROUP BY 1").fetchall())

    # --- qwen -------------------------------------------------------------
    counts["qwen_calls_total"] = q(con, "SELECT COUNT(*) FROM qwen_calls")
    counts["qwen_calls_gateway"] = q(con, "SELECT COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway'")
    counts["qwen_calls_gateway_success"] = q(
        con, "SELECT COUNT(*) FROM qwen_calls WHERE endpoint_kind='gateway' AND status='success'")
    counts["qwen_calls_by_status"] = dict(con.execute(
        "SELECT status, COUNT(*) FROM qwen_calls GROUP BY 1").fetchall())
    counts["qwen_tokens_total"] = q(con, "SELECT SUM(COALESCE(tokens_in,0)+COALESCE(tokens_out,0)) FROM qwen_calls") or 0
    counts["qwen_models"] = dict(con.execute(
        "SELECT model, COUNT(*) FROM qwen_calls GROUP BY 1 ORDER BY 2 DESC").fetchall())
    counts["qwen_calls_by_round"] = dict(con.execute(
        "SELECT COALESCE(round,'unknown'), COUNT(*) FROM qwen_calls GROUP BY 1 ORDER BY MIN(round_index)").fetchall())

    # --- evaluation states ------------------------------------------------
    counts["independent_legal_eval_states"] = q(
        con, """SELECT COUNT(*) FROM (
                 SELECT task, fit_sha256, validation_sha256, protocol
                 FROM experiments WHERE is_real_industrial_training=1
                   AND validation_sha256 IS NOT NULL
                 GROUP BY task, fit_sha256, validation_sha256, protocol)""")
    counts["independent_legal_eval_states_independent_counter"] = None  # filled from work/training_evidence.json below
    counts["independent_legal_eval_states_by_task"] = dict(con.execute(
        """SELECT COALESCE(task,'unknown'), COUNT(*) FROM (
             SELECT task, fit_sha256, validation_sha256, protocol
             FROM experiments WHERE is_real_industrial_training=1 AND validation_sha256 IS NOT NULL
             GROUP BY task, fit_sha256, validation_sha256, protocol) GROUP BY 1""").fetchall())
    counts["eval_items_34"] = q(con, "SELECT COUNT(*) FROM eval_items")
    counts["eval_items_by_stage"] = dict(con.execute(
        "SELECT COALESCE(source_stage,'unknown'), COUNT(*) FROM eval_items GROUP BY 1").fetchall())
    counts["missing_assets"] = q(con, "SELECT COUNT(*) FROM missing_assets")
    counts["dataset_assets"] = q(con, "SELECT COUNT(*) FROM dataset_assets")

    # --- knowledge base ---------------------------------------------------
    kb = C.KB_DIR / "r32p0_kb.sqlite"
    kb_counts = {}
    if kb.exists():
        kcon = sqlite3.connect(kb)
        out["sources"]["kb"] = str(kb)
        kb_counts["knowledge_items"] = q(kcon, "SELECT COUNT(*) FROM knowledge_items")
        try:
            kb_counts["by_category"] = dict(kcon.execute(
                "SELECT category, COUNT(*) FROM knowledge_items GROUP BY 1").fetchall())
            kb_counts["by_task"] = dict(kcon.execute(
                "SELECT task_scope, COUNT(*) FROM knowledge_items GROUP BY 1").fetchall())
            kb_counts["by_grade"] = dict(kcon.execute(
                "SELECT COALESCE(quality_grade,'unknown'), COUNT(*) FROM knowledge_items GROUP BY 1").fetchall())
            kb_counts["items_with_evidence"] = q(kcon, """SELECT COUNT(DISTINCT knowledge_id) FROM evidence""")
        except sqlite3.Error:
            pass
        kcon.close()
    counts["knowledge_items"] = kb_counts.get("knowledge_items")
    counts["knowledge_by_category"] = kb_counts.get("by_category")
    counts["knowledge_by_task"] = kb_counts.get("by_task")
    counts["knowledge_items_with_evidence"] = kb_counts.get("items_with_evidence")

    # --- post-training candidate datasets ---------------------------------
    ds_summary_path = C.DS_DIR / "summary.json"
    ds = {}
    if ds_summary_path.exists():
        ds = C.read_json(ds_summary_path, {}) or {}
    ds_counts = {}
    ds_counts["sft_samples"] = ds.get("sft_samples") or (
        count_jsonl(C.DS_DIR / "sft" / "industrial_facts.jsonl")
        + count_jsonl(C.DS_DIR / "sft" / "diagnosis_planning.jsonl")
        + count_jsonl(C.DS_DIR / "sft" / "feedback_stop.jsonl"))
    ds_counts["preference_pairs_total"] = ds.get("preference_pairs_total") or count_jsonl(C.DS_DIR / "preference" / "pairs.jsonl")
    ds_counts["preference_pairs_valid"] = ds.get("preference_pairs_valid")
    ds_counts["reward_records"] = ds.get("reward_records") or count_jsonl(C.DS_DIR / "reward" / "grpo_counterfactual.jsonl")
    ds_counts["eval_34"] = count_jsonl(C.DS_DIR / "eval" / "specialty_34.jsonl")
    ds_counts["eval_candidates_extra"] = count_jsonl(C.DS_DIR / "eval" / "candidates_extra.jsonl")
    counts["sft_candidates"] = ds_counts["sft_samples"]
    counts["preference_pairs_valid"] = ds_counts["preference_pairs_valid"]
    counts["reward_records"] = ds_counts["reward_records"]
    counts["dataset_counts"] = ds_counts

    # --- independent counter reconciliation ------------------------------
    te = C.read_json(C.WORK_DIR / "training_evidence.json", {}) or {}
    counts["independent_legal_eval_states_db_fitval"] = counts.get("independent_legal_eval_states")
    if te.get("distinct_parent_validation_states") is not None:
        counts["independent_legal_eval_states"] = te["distinct_parent_validation_states"]
        counts["independent_legal_eval_states_independent_counter"] = te["distinct_parent_validation_states"]
        if te.get("parent_states_by_task"):
            counts["independent_legal_eval_states_by_task"] = te["parent_states_by_task"]
        if te.get("parent_states_by_protocol"):
            counts["independent_legal_eval_states_by_protocol"] = te["parent_states_by_protocol"]
        counts["independent_legal_eval_states_by_task_independent"] = te.get("parent_states_by_task")
        counts["independent_legal_eval_states_by_protocol_independent"] = te.get("parent_states_by_protocol")
    out["reconciliation"] = {
        "independent_training_events_deduped": te.get("distinct_training_events"),
        "independent_training_events_by_task": te.get("by_task_events"),
        "independent_distinct_checkpoints": te.get("distinct_checkpoints"),
        "independent_parent_validation_states": te.get("distinct_parent_validation_states"),
        "training_json_files_scanned": te.get("training_json_files"),
        "note": ("independent counter dedupes by (task, train_sha, val_sha, parent, checkpoint, lr, steps); "
                 "experiment_units counts chains/runs as units, so units >= events is expected when a unit "
                 "contains one trained candidate or when several units are copies of one training event."),
    }

    out["definitions"] = {
        "experiment_units_total": "统一实验库中的实验单元总数（含 qwen_session 会话 stub；不含 SwanLab run）",
        "real_industrial_training_units": "有工业数据+训练产物/训练记录+工业验证指标，且非 mock/smoke/preflight/compat/eval-only 的实验单元",
        "recoverable_full_trajectories": "quality_grade Q2/Q3 且至少 1 条轨迹步（或容器完整）的实验单元",
        "independent_legal_eval_states": "按 (task, fit_sha256, validation_sha256, protocol) 去重的可核验评估状态数（不区分是否同一链）",
        "knowledge_items": "知识库中通过证据校验的知识条目数",
        "sft_candidates": "SFT 候选样本总数（全部为候选资产，未用于训练）",
        "preference_pairs_valid": "通过同父/同投影/同预算/同口径校验的严格有效偏好对",
        "qwen_gateway_calls": "真实 PyTRiO Gateway 调用数（local_mock 不计）",
    }
    out["acceptance_gate"] = {
        "qwen_posttraining_ready": False,
        "reasons": [
            "所有训练数据均为候选资产，需 Sol 独立审计后决定准入",
            "偏好对数量与跨任务/跨链留出仍有限，需补充独立合法机会",
            "本轮禁止启动 SFT/DPO/GRPO，未做训练准入验证",
        ],
        "pending_data": [
            "更多同父同预算的真实反事实对（当前仅少量严格有效）",
            "跨设备/跨工况独立合法状态（B/C 的 OOD 与冻结公开验证）",
            "低方差、可重复、计入风险与训练开销的工件级奖励轨迹（GRPO 前提）",
        ],
    }
    C.write_json(C.DATA_DIR / "canonical_counts.json", out)

    lines = [
        "# R32-P0 核心统计（canonical counts）", "",
        f"生成：{out['generated_at']}　脚本：`scripts/canonical_counts.py`　库：`data/r32p0_experiments.sqlite`", "",
        "| 指标 | 数值 | 口径 |", "| --- | ---: | --- |",
    ]
    label_map = [
        ("experiment_units_total", "实验单元总数"),
        ("experiment_units_training_related", "训练相关实验单元（不含 Qwen 会话 stub）"),
        ("real_industrial_training_units", "真实工业训练实验单元数"),
        ("recoverable_full_trajectories_q2q3", "可恢复完整实验轨迹数（Q2/Q3+step）"),
        ("recoverable_full_trajectories_q3", "完整可复核轨迹数（Q3+step）"),
        ("steps", "轨迹步数"),
        ("candidates", "候选工件数"),
        ("knowledge_items", "有效知识条目数"),
        ("sft_candidates", "高质量 SFT 候选样本数（候选资产）"),
        ("preference_pairs_valid", "严格有效偏好候选对数"),
        ("independent_legal_eval_states", "独立合法评估状态数（parent checkpoint × validation 投影，独立计数器口径）"),
        ("independent_legal_eval_states_db_fitval", "独立评估状态（库内 fit+val 散列口径，覆盖不全，下限参考）"),
        ("qwen_calls_gateway", "真实 Qwen Gateway 调用数"),
        ("qwen_calls_gateway_success", "Qwen 成功回执数"),
        ("swanlab_runs", "SwanLab run 数"),
        ("files_indexed", "已索引文件数"),
        ("report_assets_docs", "报告/文档资产数"),
        ("git_commits", "Git 提交数"),
        ("missing_assets", "缺失资产记录数"),
    ]
    for key, label in label_map:
        val = counts.get(key)
        lines.append(f"| {label} | {val if val is not None else '待数据'} | `{key}` |")
    lines += ["", "## 按任务（真实工业训练单元）", "", "| task | n |", "| --- | ---: |"]
    for k, v in (counts.get("real_training_by_task") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 按轮次（真实工业训练单元）", "", "| round | n |", "| --- | ---: |"]
    for k, v in (counts.get("real_training_by_round") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 质量分级", "", "| grade | n |", "| --- | ---: |"]
    for k, v in (counts.get("quality_grade_distribution") or {}).items():
        lines.append(f"| {k} | {v} |")
    lines += ["", "## 独立对账（training.json 证据计数器）", "",
              f"- 去重后独立训练事件：**{out['reconciliation'].get('independent_training_events_deduped')}**"
              f"（A { (te.get('by_task_events') or {}).get('A') } / B { (te.get('by_task_events') or {}).get('B') } / C { (te.get('by_task_events') or {}).get('C') }）",
              f"- 独立 checkpoint：{out['reconciliation'].get('independent_distinct_checkpoints')}",
              f"- 独立父状态×验证集：{out['reconciliation'].get('independent_parent_validation_states')}",
              f"- 说明：{out['reconciliation']['note']}", ""]
    (C.REPORT_DIR / "canonical_counts.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: counts.get(k) for k in (
        "experiment_units_total", "real_industrial_training_units", "recoverable_full_trajectories_q2q3",
        "knowledge_items", "sft_candidates", "preference_pairs_valid",
        "independent_legal_eval_states", "qwen_calls_gateway", "swanlab_runs")},
        ensure_ascii=False, indent=2))
    con.close()
    print(f"wrote {C.DATA_DIR / 'canonical_counts.json'} and {C.REPORT_DIR / 'canonical_counts.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
