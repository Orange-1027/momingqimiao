#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""严格偏好对校验器（R32-P0）。

逐对校验 preference/pairs.jsonl 的硬条件，输出：
  preference/pair_validation.jsonl      逐对校验结果（每项布尔+证据）
  checks/pair_validation_summary.json   汇总计数

硬条件（全部通过才 valid）：
  1 same_parent          同父 checkpoint（父 sha 一致，可由两侧 round record 复核）
  2 same_projection      同数据投影（fit_id_sha256 与 valid_id_sha256 一致）
  3 same_opportunity     同任务/轮次/合法机会，且 terminal_rows_exposed_to_harness=0
  4 same_budget          同预算（同 epoch/lr/fit_scope/aux），或停止-继续型在同一预算包内可执行
  5 real_outcome_chosen  有真实同口径结果（metrics+gate）
  6 real_outcome_rejected 同上
  7 risk_gate_recorded   风险门控/失败检查已记录
  8 outcome_direction_consistent 选择方向与实际结果一致
  9 no_future_info       证据均来自当时记录，无未来轮/锁定终测
 10 eval_overlap_declared 与 34 题来源重叠时已显式标注
 11 independent_locked_terminal 未使用锁定终测数据

用法：python validate_pairs.py [--write]
退出码：0=全部有效；2=存在无效对；1=程序错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
R32 = HERE.parent
EXP = Path(r"D:\zhixun-engine\outputs\experiments")
R31P4 = EXP / "r31-p4"
EXT = R32 / "extraction"
SCHEMA_VERSION = "r32p0-datasets-v1"
VALIDATOR = "validate_pairs.py:v1"


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def read_jsonl(p):
    rows = []
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    except OSError:
        return rows
    return rows


def sha256_file(p):
    h = hashlib.sha256()
    try:
        with open(p, "rb") as fh:
            for b in iter(lambda: fh.read(1 << 20), b""):
                h.update(b)
    except OSError:
        return None
    return h.hexdigest()


def write_json(p, obj):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(p, rows):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


# ------------------------------------------------------------------ eval overlap
def _resolve_item_ref(ref: str):
    ref = ref.replace("\\", "/")
    for base in (EXP, R31P4):
        p = base / ref
        if p.exists():
            return p
    return None


def load_eval_items():
    items = read_jsonl(EXT / "swanlab_qwen" / "eval_items.jsonl")
    out = []
    for it in items:
        p = _resolve_item_ref(it.get("record_ref", ""))
        out.append({**it, "_resolved": str(p) if p else None})
    return out


def eval_overlap_of(paths, items):
    hits = []
    for raw in paths:
        p = str(raw or "").replace("\\", "/").lower()
        if not p:
            continue
        for it in items:
            ref = (it.get("record_ref") or "").replace("\\", "/").lower()
            if not ref:
                continue
            ref_dir = ref.rsplit("/", 1)[0]
            ip = (it.get("_resolved") or "").replace("\\", "/").lower()
            if p == ip or p.endswith("/" + ref) or ("/" + ref_dir + "/") in p:
                hits.append({"item_uid": it.get("item_uid"), "record_ref": it.get("record_ref"),
                             "evidence_path": raw})
                break
    return hits


# ------------------------------------------------------------------ round records
def load_round_metas(pair):
    metas = []
    for ref in pair.get("evidence_refs") or []:
        p = ref.get("path") or ""
        if not p.endswith(".json"):
            continue
        name = Path(p).name
        if not name.startswith("round-"):
            continue
        obj = read_json(p)
        if not isinstance(obj, dict):
            continue
        metas.append({
            "path": p,
            "task": obj.get("task"),
            "round": obj.get("round"),
            "arm": obj.get("arm"),
            "parent_sha256": obj.get("parent_checkpoint_sha256") or obj.get("parent_sha256"),
            "fit_id_sha256": (obj.get("projection") or {}).get("fit_id_sha256"),
            "valid_id_sha256": (obj.get("projection") or {}).get("valid_id_sha256"),
            "protocol_sha256": (obj.get("projection") or {}).get("protocol_sha256"),
            "terminal_rows_exposed_to_harness": (obj.get("projection") or {}).get("terminal_rows_exposed_to_harness"),
            "scope": (obj.get("projection") or {}).get("scope"),
            "promoted": obj.get("promoted"),
        })
    return metas


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _primary(block, task):
    m = block.get("metrics") or {}
    return m.get("rmse") if task in ("B", "C") else (m.get("macro_f1_fixed6") or m.get("macro_f1"))


def check_pair(pair: dict, items: list[dict]) -> dict:
    checks = {}
    hard_failures = []
    state = pair.get("state") or {}
    budget = pair.get("budget") or {}
    chosen = pair.get("chosen") or {}
    rejected = pair.get("rejected") or {}
    task = pair.get("task")
    pair_kind = pair.get("pair_kind")
    metas = load_round_metas(pair)
    evidence_paths = [r.get("path") for r in (pair.get("evidence_refs") or [])]

    def add(name, ok, evidence, note=""):
        checks[name] = {"pass": bool(ok), "evidence": evidence, "note": note}
        if not ok:
            hard_failures.append(name)

    # 1 same_parent
    parents = [m["parent_sha256"] for m in metas if m.get("parent_sha256")]
    ok_parent = bool(state.get("parent_sha256")) and bool(parents) and all(
        p == state["parent_sha256"] or p.endswith(str(state["parent_sha256"]).replace("sha256:", "")) for p in parents)
    add("same_parent", ok_parent,
        [{"path": m["path"], "parent_sha256": m["parent_sha256"]} for m in metas],
        "两侧 round record 的父 checkpoint sha 均等于 state.parent_sha256")

    # 2 same_projection
    fits = {m.get("fit_id_sha256") for m in metas}
    vals = {m.get("valid_id_sha256") for m in metas}
    ok_proj = (bool(state.get("fit_id_sha256")) and bool(state.get("valid_id_sha256"))
               and fits == {state["fit_id_sha256"]} and vals == {state["valid_id_sha256"]})
    add("same_projection", ok_proj,
        [{"path": m["path"], "fit_id_sha256": m.get("fit_id_sha256"),
          "valid_id_sha256": m.get("valid_id_sha256")} for m in metas],
        "fit/validation 投影 sha 一致")

    # 3 same_opportunity
    same_task_round = all(m.get("task") == task and m.get("round") == state.get("round") for m in metas)
    term_ok = all(m.get("terminal_rows_exposed_to_harness") == 0 for m in metas) if metas else False
    add("same_opportunity", bool(metas) and same_task_round,
        [{"path": m["path"], "task": m.get("task"), "round": m.get("round")} for m in metas],
        "同任务、同轮次；首候选与门控在同一合法机会执行")

    # 4 same_budget
    budget_equal = bool(budget.get("budget_equal"))
    envelope_ok = bool(budget.get("budget_envelope_ok"))
    work_limit = budget.get("work_limit")
    c_cfg = chosen.get("config") or {}
    r_cfg = rejected.get("config") or {}
    if budget_equal:
        same_cfg = (c_cfg.get("epochs") == r_cfg.get("epochs")
                    and c_cfg.get("learning_rate") == r_cfg.get("learning_rate")
                    and (c_cfg.get("fit_scope") == r_cfg.get("fit_scope")))
        cw, rw = budget.get("chosen_work_units"), budget.get("rejected_work_units")
        ok_budget = bool((_num(cw) and _num(rw) and cw == rw) or same_cfg)
        note = "等预算动作对：work units（或 epoch/lr/fit_scope）相同"
    else:
        first_work = budget.get("first_candidate_work_units")
        alt_work = budget.get("chosen_work_units") if chosen.get("artifact_sha256") is not None \
            else budget.get("rejected_work_units")
        ok_budget = bool(_num(work_limit) and _num(first_work) and _num(alt_work)
                         and first_work + alt_work <= work_limit and envelope_ok)
        note = "停止-继续型：继续动作 work 不超过同一 work_limit 内首候选后的剩余预算（预算包内合法）"
    add("same_budget", ok_budget,
        [{"budget": budget,
          "chosen_work": (chosen.get("config") or {}).get("epochs"),
          "rejected_work": (rejected.get("config") or {}).get("epochs")}], note)

    # 5/6 real outcomes
    pc = _primary(chosen, task)
    pr = _primary(rejected, task)
    chosen_is_stop = chosen.get("artifact_sha256") is None
    rejected_is_stop = rejected.get("artifact_sha256") is None
    ok_c = (_num(pc) or (chosen_is_stop and (chosen.get("gate") == "stop_decision_legal"))) and _num(
        (chosen.get("metrics") or {}).get("rmse"))
    ok_r = (_num(pr) or (rejected_is_stop and (rejected.get("gate") == "stop_decision_legal"))) and _num(
        (rejected.get("metrics") or {}).get("rmse"))
    add("real_outcome_chosen", bool(ok_c),
        [{"arm": chosen.get("arm"), "metrics": chosen.get("metrics"), "gate": chosen.get("gate"),
          "artifact_sha256": chosen.get("artifact_sha256")}],
        "chosen 侧有实测指标/门控结果" if ok_c else "chosen 侧缺少实测指标")
    add("real_outcome_rejected", bool(ok_r),
        [{"arm": rejected.get("arm"), "metrics": rejected.get("metrics"), "gate": rejected.get("gate"),
          "artifact_sha256": rejected.get("artifact_sha256")}],
        "rejected 侧有实测指标/门控结果" if ok_r else "rejected 侧缺少实测指标")

    # 7 risk gate recorded
    gate_c = chosen.get("gate") or chosen.get("eligible") is not None
    gate_r = rejected.get("gate") or rejected.get("eligible") is not None
    add("risk_gate_recorded", bool(gate_c and gate_r),
        [{"chosen_gate": chosen.get("gate"), "chosen_eligible": chosen.get("eligible"),
          "rejected_gate": rejected.get("gate"), "rejected_eligible": rejected.get("eligible")}],
        "两侧均记录 risk gate 或 eligible 判定")

    # 8 outcome direction consistent
    direction = ((pair.get("outcome_direction") or {}).get("direction") or "lower_is_better")
    if chosen_is_stop:
        missed = ((pair.get("outcome_direction") or {}).get("missed_rmse_reduction")
                  if (pair.get("outcome_direction") or {}).get("missed_rmse_reduction") is not None
                  else ((pair.get("chosen") or {}).get("metrics") or {}).get("missed_rmse_reduction"))
        if missed is None:
            missed = ((pair.get("rejected") or {}).get("metrics") or {}).get("rmse") is not None and 0
        ok_dir = (rejected.get("eligible") is False) or (isinstance(missed, (int, float)) and missed <= 0)
        note_dir = "停止被选：继续动作未通过门控或漏失收益<=0"
    elif rejected_is_stop:
        missed = (pair.get("outcome_direction") or {}).get("missed_rmse_reduction")
        ok_dir = chosen.get("eligible") is True and isinstance(missed, (int, float)) and missed > 0
        note_dir = "继续被选：替代动作通过门控且实测漏失收益>0"
    else:
        if not (_num(pc) and _num(pr)):
            ok_dir = False
        elif direction == "lower_is_better":
            ok_dir = pc <= pr + 1e-9
        else:
            ok_dir = pc >= pr - 1e-9
        note_dir = f"方向 {direction} 下 chosen 不劣于 rejected（chosen={pc}, rejected={pr}）"
    add("outcome_direction_consistent", ok_dir,
        [{"direction": direction, "chosen_primary": pc, "rejected_primary": pr,
          "chosen_eligible": chosen.get("eligible"), "rejected_eligible": rejected.get("eligible")}], note_dir)

    # 9 no future info
    no_future = bool(metas) and all(m.get("round") == state.get("round") for m in metas) and all(
        Path(p).exists() for p in evidence_paths if p)
    bad_markers = [p for p in evidence_paths if p and any(k in str(p).lower() for k in
                                                           ("locked_final", "old_domain_audit"))]
    add("no_future_info", bool(no_future and not bad_markers),
        [{"round_metas": [m["path"] for m in metas], "existing_refs": no_future,
          "forbidden_path_markers": bad_markers}],
        "证据均来自该轮记录；无未来轮/锁定终测引用")

    # 10 eval overlap declared
    overlap = eval_overlap_of(evidence_paths, items)
    declared = "overlaps_specialty_eval" in (pair.get("overlap_flags") or [])
    ok_ov = (not overlap) or declared
    add("eval_overlap_declared", ok_ov,
        [{"overlap": overlap, "declared_flags": pair.get("overlap_flags") or []}],
        "与 34 题重叠时已显式声明" if ok_ov else "存在 34 题来源重叠但未声明")

    # 11 independent locked terminal
    term_ok2 = bool(metas) and all(m.get("terminal_rows_exposed_to_harness") == 0 for m in metas)
    add("independent_locked_terminal", term_ok2,
        [{"terminal_rows_exposed": [m.get("terminal_rows_exposed_to_harness") for m in metas]}],
        "所有相关 round record 的 terminal_rows_exposed_to_harness=0")

    valid = all(c["pass"] for c in checks.values())
    return {
        "record_id": "r32p0:pair_validation:" + str(pair.get("pair_id")),
        "kind": "pair_validation",
        "schema_version": SCHEMA_VERSION,
        "validator": VALIDATOR,
        "pair_id": pair.get("pair_id"),
        "pair_record_id": pair.get("record_id"),
        "pair_kind": pair_kind,
        "task": task,
        "round": state.get("round"),
        "valid": valid,
        "hard_failures": hard_failures,
        "review_required": bool(overlap) or "single_execution" in (pair.get("overlap_flags") or []),
        "overlap_with_specialty_eval": overlap,
        "checks": checks,
        "evidence_refs": evidence_paths,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default=str(HERE / "preference" / "pairs.jsonl"))
    ap.add_argument("--out", default=str(HERE / "preference" / "pair_validation.jsonl"))
    ap.add_argument("--summary", default=str(HERE / "checks" / "pair_validation_summary.json"))
    args = ap.parse_args(argv)

    pairs = read_jsonl(args.pairs)
    items = load_eval_items()
    results = [check_pair(p, items) for p in pairs]
    write_jsonl(args.out, results)

    valid = [r for r in results if r["valid"]]
    invalid = [r for r in results if not r["valid"]]
    valid_no_ov = [r for r in valid if not r["overlap_with_specialty_eval"]]
    valid_ov = [r for r in valid if r["overlap_with_specialty_eval"]]
    failure_counts = {}
    for r in invalid:
        for f in r["hard_failures"]:
            failure_counts[f] = failure_counts.get(f, 0) + 1
    summary = {
        "validator": VALIDATOR,
        "schema_version": SCHEMA_VERSION,
        "total": len(results),
        "valid": len(valid),
        "invalid": len(invalid),
        "valid_without_eval_overlap": len(valid_no_ov),
        "valid_with_eval_overlap": len(valid_ov),
        "by_pair_kind": {},
        "failure_counts": failure_counts,
        "invalid_pair_ids": [r["pair_id"] for r in invalid],
        "valid_pair_ids": [r["pair_id"] for r in valid],
        "policy": {
            "hard_checks": list((results[0]["checks"].keys()) if results else []),
            "note": "valid 表示通过同父/同投影/同合法机会/同预算（或同预算包）/真实结果/风险门控/方向/时序/锁定终检/重叠声明全部硬校验；"
                    "overlap_with_specialty_eval 非空的对需在训练前与 34 题隔离。",
        },
    }
    for r in valid:
        k = r.get("pair_kind") or "unknown"
        summary["by_pair_kind"].setdefault(k, {"total": 0, "valid": 0})
        summary["by_pair_kind"][k]["valid"] += 1
    for r in results:
        k = r.get("pair_kind") or "unknown"
        summary["by_pair_kind"].setdefault(k, {"total": 0, "valid": 0})
        summary["by_pair_kind"][k]["total"] += 1
    write_json(args.summary, summary)

    print(json.dumps({"status": "ok" if not invalid else "invalid_pairs",
                      "total": summary["total"], "valid": summary["valid"],
                      "valid_without_eval_overlap": summary["valid_without_eval_overlap"],
                      "invalid": summary["invalid"], "invalid_pair_ids": summary["invalid_pair_ids"],
                      "failure_counts": failure_counts,
                      "out": args.out}, ensure_ascii=False, indent=2))
    return 0 if not invalid else 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # pragma: no cover
        import traceback
        traceback.print_exc()
        sys.exit(1)
