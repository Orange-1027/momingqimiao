#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R32-P0 数据集时序泄漏 / 来源重叠 / 结构完整性检查。

输出：
  checks/leakage_report.json   逐文件检查结果 + 汇总（summary.pass / n_errors / n_warnings）
  checks/temporal_matrix.json  诊断/反馈样本的时序依据矩阵（可选，随报告写入）

检查项：
  A 结构：JSONL 可解析、record_id 全局唯一、必填字段、messages 角色顺序、label_kind 取值
  B 可追溯：evidence_refs / provenance.source_refs / record_ref 指向的文件存在
  C 时序：诊断/反馈输入只含调用时可见状态（experience 轮次必须早于当前轮；
    第二阶段样本必须含首候选反馈；不得出现未来轮或锁定终测内容）
  D 隔离：terminal_rows_exposed_to_harness=0；preference/reward 状态带同父/同投影；
    不得把 locked_final / old_domain_audit 数据带入训练候选
  E 重叠：与 34 题 record/sha 级重叠必须显式声明（overlap_flags），并报告逐条明细
  F 一致性：pairs 必须全部出现在 pair_validation 且 valid；eval 34 的 sha256 逐条复核

用法：python check_leakage.py
退出码：0=PASS；1=存在错误。
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
R32 = HERE.parent
EXP = Path(r"D:\zhixun-engine\outputs\experiments")
R31P4 = EXP / "r31-p4"
EXT = R32 / "extraction"
SCHEMA_VERSION = "r32p0-datasets-v1"
CHECKER = "check_leakage.py:v1"

DATASET_FILES = [
    "sft/industrial_facts.jsonl", "sft/diagnosis_planning.jsonl", "sft/feedback_stop.jsonl",
    "preference/pairs.jsonl", "preference/pair_validation.jsonl",
    "reward/grpo_counterfactual.jsonl",
    "eval/specialty_34.jsonl", "eval/candidates_extra.jsonl",
]
ALLOWED_LABEL_KINDS = {"raw_fact", "curated_label", "hypothesis"}
FORBIDDEN_PATH_MARKERS = ("locked_final", "old_domain_audit")
ROUND_INDEX = {"R31-P12": 31, "R31-P2": 31, "R31-P3": 31, "R31-P4": 31}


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


def read_json(p, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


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


def _resolve_item_ref(ref: str):
    ref = ref.replace("\\", "/")
    for base in (EXP, R31P4):
        p = base / ref
        if p.exists():
            return p
    return None


def load_eval_items():
    items = []
    for it in read_jsonl(EXT / "swanlab_qwen" / "eval_items.jsonl"):
        p = _resolve_item_ref(it.get("record_ref", ""))
        items.append({**it, "_resolved": str(p) if p else None})
    return items


def overlap_of_paths(paths, items):
    hits = []
    for raw in paths:
        p = str(raw or "").replace("\\", "/").lower()
        if not p:
            continue
        for it in items:
            ref = (it.get("record_ref") or "").replace("\\", "/").lower()
            ip = (it.get("_resolved") or "").replace("\\", "/").lower()
            if not ref:
                continue
            ref_dir = ref.rsplit("/", 1)[0]
            if p == ip or p.endswith("/" + ref) or ("/" + ref_dir + "/") in p:
                hits.append({"item_uid": it.get("item_uid"), "record_ref": it.get("record_ref"),
                             "sha256": it.get("sha256"), "evidence_path": raw})
                break
    return hits


def collect_refs(row: dict) -> list[str]:
    refs = []
    for r in (row.get("evidence_refs") or []):
        if isinstance(r, dict) and r.get("path"):
            refs.append(r["path"])
        elif isinstance(r, str):
            refs.append(r)
    prov = row.get("provenance") or {}
    for r in (prov.get("source_refs") or []):
        if isinstance(r, dict) and r.get("path"):
            refs.append(r["path"])
        elif isinstance(r, str):
            refs.append(r)
    if row.get("record_ref"):
        p = _resolve_item_ref(row["record_ref"])
        if p:
            refs.append(str(p))
    return refs


def parse_packet(text: str):
    if not isinstance(text, str):
        return None
    dec = json.JSONDecoder()
    end_len = len(text.rstrip())
    for i in range(end_len - 1, -1, -1):
        if text[i] != "{":
            continue
        if i != 0 and text[i - 1] != "\n":
            continue
        try:
            obj, end = dec.raw_decode(text[i:end_len])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and len(obj) >= 2:
            return obj
    for i in range(end_len - 1, -1, -1):
        if text[i] != "{":
            continue
        try:
            obj, end = dec.raw_decode(text[i:end_len])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and len(obj) >= 2 and i + end == end_len:
            return obj
    return None


def _round_of(row: dict) -> int | None:
    prov = row.get("provenance") or {}
    label = prov.get("round") or row.get("source_round")
    if label in ROUND_INDEX:
        return ROUND_INDEX[label]
    return prov.get("round_index")


def check_sft_row(row: dict, rel: str, items: list[dict]) -> tuple[list[str], list[str], dict]:
    errors, warnings = [], []
    temporal = {}
    messages = row.get("messages") or []
    if [m.get("role") for m in messages] != ["system", "user", "assistant"]:
        errors.append("messages 角色必须为 system/user/assistant")
    if row.get("label_kind") not in ALLOWED_LABEL_KINDS:
        errors.append(f"非法 label_kind: {row.get('label_kind')}")
    for k in ("record_id", "kind", "dataset", "evidence_refs", "protocol_tag", "task", "source_round"):
        if not row.get(k):
            errors.append(f"缺少字段 {k}")
    refs = collect_refs(row)
    if not refs:
        errors.append("无可追溯 evidence/source_refs")
    missing = [p for p in refs if not Path(p).exists()]
    if missing:
        errors.append(f"引用文件不存在: {missing[:3]}")
    user = messages[1].get("content", "") if len(messages) > 1 else ""
    assistant = messages[2].get("content", "") if len(messages) > 2 else ""
    if "\ufffd" in user or "\ufffd" in assistant:
        errors.append("文本含 UTF-8 替换字符（编码损坏）")
    dataset = row.get("dataset")
    if dataset in ("diagnosis_planning", "feedback_stop"):
        packet = parse_packet(user)
        if not isinstance(packet, dict):
            warnings.append("无法解析 user 末尾的状态 JSON packet（仅做文本级检查）")
        else:
            cur_round = _round_of(row) or 31
            pkt_round = packet.get("round")
            if isinstance(pkt_round, (int, float)) and pkt_round > cur_round + 1:
                errors.append(f"packet.round={pkt_round} 超出当前轮 {cur_round}")
            exp = packet.get("experience") or {}
            exp_rounds = [m.get("round") for m in (exp.get("matches") or []) if isinstance(m, dict)]
            bad = [r for r in exp_rounds if isinstance(r, (int, float)) and isinstance(pkt_round, (int, float))
                   and r >= pkt_round]
            if bad:
                errors.append(f"experience 检索包含不早于当前轮的记录: {bad[:5]}")
            temporal["experience_rounds"] = exp_rounds
            temporal["packet_round"] = pkt_round
            if dataset == "feedback_stop":
                has_fb = any(k in packet for k in
                             ("experiment_feedback", "previous_experiment", "experiment_opportunity"))
                if not has_fb:
                    errors.append("feedback_stop 样本的输入未包含首候选反馈 packet")
                prev = packet.get("previous_experiment") or {}
                if prev and isinstance(pkt_round, (int, float)) and isinstance(prev.get("round"), (int, float)) \
                        and prev["round"] > pkt_round:
                    errors.append("previous_experiment.round 晚于当前轮")
            else:
                if any(k in packet for k in ("experiment_feedback", "previous_experiment")):
                    warnings.append("diagnosis_planning 样本包含反馈 packet（应归入 feedback_stop）")
        # 严禁在决策输入中出现未来轮/锁定终测内容（除协议名词外）
        text_l = (user + "\n" + assistant).lower()
        future_markers = ["locked_final", "rUL_fd001".lower(), "rul_fd002", "rul_fd003", "rul_fd004",
                          "test_fd001", "test_fd002", "test_fd003", "test_fd004"]
        hits = [m for m in future_markers if m in text_l]
        if hits:
            errors.append(f"输入/输出包含锁定终测标记: {hits}")
    return errors, warnings, temporal


def check_pair_row(row: dict, rel: str, items: list[dict], validation: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    state = row.get("state") or {}
    for k in ("parent_sha256", "fit_id_sha256", "valid_id_sha256"):
        if not state.get(k):
            errors.append(f"state 缺少 {k}")
    if state.get("terminal_rows_exposed_to_harness") != 0:
        errors.append("state.terminal_rows_exposed_to_harness != 0（可能使用锁定终测）")
    refs = collect_refs(row)
    missing = [p for p in refs if not Path(p).exists()]
    if missing:
        errors.append(f"引用文件不存在: {missing[:3]}")
    if row.get("label_kind") not in ALLOWED_LABEL_KINDS:
        errors.append("非法 label_kind")
    pid = row.get("pair_id")
    pv = validation.get(pid)
    if pv is None:
        errors.append(f"pair {pid} 未出现在 pair_validation.jsonl")
    elif not pv.get("valid"):
        errors.append(f"pair {pid} 校验未通过: {pv.get('hard_failures')}")
    ov = overlap_of_paths(refs, items)
    declared = "overlaps_specialty_eval" in (row.get("overlap_flags") or [])
    if ov and not declared:
        errors.append(f"pair {pid} 与 34 题来源重叠但未声明 overlap_flags")
    return errors, warnings


def check_reward_row(row: dict, rel: str, items: list[dict]) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    if not row.get("reward_definition"):
        errors.append("reward 记录缺少 reward_definition")
    if row.get("label_kind") not in ALLOWED_LABEL_KINDS:
        errors.append("非法 label_kind")
    refs = collect_refs(row)
    missing = [p for p in refs if not Path(p).exists()]
    if missing:
        errors.append(f"引用文件不存在: {missing[:3]}")
    st = row.get("state") or {}
    grpo = row.get("grpo") or {}
    if "low_variance_condition_met" not in grpo:
        errors.append("reward 记录缺少 grpo.low_variance_condition_met 标注")
    if row.get("record_type") == "counterfactual_reward":
        if st.get("terminal_rows_exposed_to_harness") not in (0, None):
            errors.append("反事实奖励 state 使用锁定终测")
        if "repeatability" not in row:
            errors.append("反事实奖励缺少 repeatability 证据")
    return errors, warnings


def check_eval_row(row: dict, rel: str, items: list[dict]) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    p = _resolve_item_ref(row.get("record_ref") or "")
    if not p:
        errors.append(f"record_ref 无法解析: {row.get('record_ref')}")
        return errors, warnings
    if row.get("sha256") and sha256_file(p) != row.get("sha256"):
        errors.append(f"record_ref sha256 不一致: {row.get('record_ref')}")
    if row.get("source_stage") == "R32-new":
        if not row.get("record_ref") or not row.get("rubric"):
            errors.append("新增评估候选缺少 record_ref/rubric")
        if "dev_only" not in (row.get("overlap_flags") or []):
            errors.append("新增评估候选未标 dev_only")
    if not row.get("use"):
        errors.append("评估题缺少 use 字段")
    return errors, warnings


def main() -> int:
    items = load_eval_items()
    validation_rows = read_jsonl(HERE / "preference" / "pair_validation.jsonl")
    validation = {r.get("pair_id"): r for r in validation_rows}
    all_ids = {}
    files_report = {}
    total_errors = total_warnings = 0
    temporal_matrix = []
    overlap_matrix = {}
    overlap_by_item = {}
    label_dist = Counter()
    quality_dist = Counter()

    for rel in DATASET_FILES:
        path = HERE / rel
        if not path.exists():
            files_report[rel] = {"records": 0, "pass": None, "errors": ["文件不存在"], "warnings": []}
            total_errors += 1
            continue
        rows = read_jsonl(path)
        errors, warnings = [], []
        file_overlap = []
        skip_row_checks = rel in ("preference/pair_validation.jsonl",)
        for i, row in enumerate(rows):
            rid = row.get("record_id")
            if rid in all_ids and all_ids[rid] != rel:
                errors.append(f"record_id 重复: {rid} 同时出现在 {all_ids[rid]} 与 {rel}")
            all_ids[rid] = rel
            if row.get("label_kind"):
                label_dist[row["label_kind"]] += 1
            if row.get("quality_grade"):
                quality_dist[row["quality_grade"]] += 1
            if skip_row_checks:
                continue
            refs = collect_refs(row)
            ov = overlap_of_paths(refs, items)
            if ov:
                file_overlap.extend(ov[:50])
                for h in ov:
                    entry = overlap_by_item.setdefault(h["item_uid"], {
                        "item_uid": h["item_uid"], "record_ref": h.get("record_ref"), "records": []})
                    entry["records"].append({"file": rel, "record_id": rid,
                                             "evidence_path": h.get("evidence_path")})
                declared = (row.get("extra") or {}).get("overlap_flags") or row.get("overlap_flags") or []
                # 34 题自身与 pair_validation 不适用“训练数据重叠声明”
                if rel.startswith("sft/") or rel.startswith("preference/pairs") or rel.startswith("reward/"):
                    if "overlaps_specialty_eval" not in declared:
                        errors.append(f"行 {rid} 与 34 题来源重叠但未在 overlap_flags 声明")
            if rel.startswith("sft/"):
                e, w, temporal = check_sft_row(row, rel, items)
                errors += [f"行{i}: {x}" for x in e]
                warnings += [f"行{i}: {x}" for x in w]
                if temporal:
                    temporal_matrix.append({"record_id": rid, "dataset": row.get("dataset"), **temporal})
            elif rel.startswith("preference/pairs"):
                e, w = check_pair_row(row, rel, items, validation)
                errors += [f"行{i}: {x}" for x in e]
                warnings += [f"行{i}: {x}" for x in w]
            elif rel.startswith("reward/"):
                e, w = check_reward_row(row, rel, items)
                errors += [f"行{i}: {x}" for x in e]
                warnings += [f"行{i}: {x}" for x in w]
            elif rel.startswith("eval/"):
                e, w = check_eval_row(row, rel, items)
                errors += [f"行{i}: {x}" for x in e]
                warnings += [f"行{i}: {x}" for x in w]
        # eval 34 额外校验
        if rel == "eval/specialty_34.jsonl":
            if len(rows) != 34:
                errors.append(f"34 题基线条数={len(rows)}，应为 34")
            if {r.get("source_stage") for r in rows} != {"P3", "P4"}:
                errors.append("34 题 source_stage 必须为 P3/P4")
        if rel == "eval/candidates_extra.jsonl":
            if not all(r.get("source_stage") == "R32-new" for r in rows):
                errors.append("新增评估候选 source_stage 必须为 R32-new")
        overlap_matrix[rel] = {
            "rows": len(rows),
            "overlap_rows": len({o["item_uid"] + "|" + str(o["evidence_path"]) for o in file_overlap}),
            "overlap_items": sorted({o["item_uid"] for o in file_overlap}),
            "details_sample": file_overlap[:20],
        }
        files_report[rel] = {
            "records": len(rows),
            "pass": len(errors) == 0,
            "errors": errors[:50],
            "n_errors": len(errors),
            "warnings": warnings[:50],
            "n_warnings": len(warnings),
            "label_kinds": dict(Counter(r.get("label_kind") for r in rows if r.get("label_kind"))),
            "overlap": overlap_matrix[rel],
        }
        total_errors += len(errors)
        total_warnings += len(warnings)

    # pairs 全部有效 & 数量一致
    pair_rows = read_jsonl(HERE / "preference" / "pairs.jsonl")
    if len(pair_rows) != len(validation_rows):
        total_errors += 1
        files_report.setdefault("preference/pairs.jsonl", {})["errors"] = [
            f"pairs={len(pair_rows)} 与 pair_validation={len(validation_rows)} 数量不一致"]

    summary = {
        "pass": total_errors == 0,
        "n_errors": total_errors,
        "n_warnings": total_warnings,
        "checks": {
            "structure": total_errors == 0,
            "traceability": all(not (f.get("errors") and any("引用文件不存在" in e for e in f.get("errors") or []))
                                for f in files_report.values()),
            "temporal_leakage": not any("experience 检索包含不早于当前轮" in e or "锁定终测标记" in e
                                        for f in files_report.values() for e in (f.get("errors") or [])),
            "terminal_isolation": not any("terminal_rows_exposed" in e for f in files_report.values()
                                          for e in (f.get("errors") or [])),
            "eval_overlap_declared": not any("未在 overlap_flags 声明" in e for f in files_report.values()
                                             for e in (f.get("errors") or [])),
            "pair_validation": (sum(1 for r in validation_rows if r.get("valid")) == len(validation_rows)
                                if validation_rows else None),
            "eval_34_sha256": all((row.get("provenance") or {}).get("sha256_verified")
                                  for row in read_jsonl(HERE / "eval" / "specialty_34.jsonl")),
        },
        "overlap_matrix": overlap_matrix,
        "temporal_matrix": {"samples_with_packet": len(temporal_matrix),
                            "experience_rounds_checked": sum(1 for t in temporal_matrix if t.get("experience_rounds") is not None),
                            "details_sample": temporal_matrix[:30]},
        "label_kind_distribution": dict(label_dist),
        "quality_grade_distribution": dict(quality_dist),
        "record_id_count": len(all_ids),
        "notes": [
            "与 34 题重叠不是致命错误，但必须显式声明并在训练前隔离；未声明才是错误。",
            "warnings 不阻塞 PASS，但需在 DATA_CARD/summary 中披露。",
        ],
    }
    report = {"checker": CHECKER, "schema_version": SCHEMA_VERSION,
              "dataset_dir": str(HERE), "files": files_report, "summary": summary}
    # 逐 34 题反查重叠（record/sha 级），便于训练前按题隔离
    write_json(HERE / "checks" / "eval_overlap_matrix.json", {
        "generated_by": CHECKER, "dataset_dir": str(HERE),
        "items": sorted(overlap_by_item.values(), key=lambda x: str(x["item_uid"])),
        "summary": {
            "items_with_overlap_in_datasets": sum(1 for it in overlap_by_item
                                                  if any(r["file"].startswith(("sft/", "preference/pairs", "reward/"))
                                                         for r in overlap_by_item[it]["records"])),
            "note": "34 题自身与 pair_validation 不计入训练数据重叠；训练前可按题剔除对应 SFT/偏好/奖励行。",
        },
        "note": "每个 34 题条目被哪些数据集行以 record/dir/sha 级引用；用于训练/评估隔离。",
    })
    write_json(HERE / "checks" / "leakage_report.json", report)
    print(json.dumps({
        "status": "pass" if summary["pass"] else "fail",
        "n_errors": summary["n_errors"], "n_warnings": summary["n_warnings"],
        "checks": summary["checks"],
        "overlap": {k: v["overlap_rows"] for k, v in overlap_matrix.items()},
        "report": str(HERE / "checks" / "leakage_report.json"),
    }, ensure_ascii=False, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # pragma: no cover
        import traceback
        traceback.print_exc()
        sys.exit(1)
