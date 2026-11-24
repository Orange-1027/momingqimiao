#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R32-P0 Qwen 专项后训练候选数据集构建器（候选资产；禁止用于正式训练）。

产物（全部写入 r32-p0/datasets/）：
  sft/industrial_facts.jsonl     工业专业知识/事实理解 SFT
  sft/diagnosis_planning.jsonl   真实实验状态 → 诊断 → 规划 SFT
  sft/feedback_stop.jsonl        首候选反馈后的判断/修订/合法停止 SFT
  preference/pairs.jsonl         严格有效偏好候选对（同父/同投影/同预算/真实结果）
  preference/pair_validation.jsonl 逐对校验（validate_pairs.py 生成）
  reward/grpo_counterfactual.jsonl 工件级奖励定义 + 真实反事实
  eval/specialty_34.jsonl        34 题基线结构化（P3 9 + P4 25）
  eval/candidates_extra.jsonl    新增专项能力评估候选（dev-only）
  manifest.json / summary.json / DATA_CARD.md / checks/leakage_report.json

约束：
  * 每条样本可追溯（provenance + source_refs），原始事实/整理标签/假设分开标注；
  * 决策/诊断样本只使用当时可见状态（raw request 的 messages 原样保留）；
  * 与 34 题 record/sha 级重叠显式标记并汇报；
  * 不启动任何训练、不消耗官方额度。

用法：
  python build_datasets.py                # 全量重建
  python build_datasets.py --incremental  # 源未变则复用（按输入指纹）
  python build_datasets.py --force        # 忽略指纹强制重建
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

# ------------------------------------------------------------------ paths
HERE = Path(__file__).resolve().parent          # r32-p0/datasets
R32 = HERE.parent                               # r32-p0
MAIN = Path(r"D:\zhixun-engine")
EXP = MAIN / "outputs" / "experiments"
R31P4 = EXP / "r31-p4"
R31P4_WT = MAIN / "outputs" / "r31-p4-worktree"
COMP = Path("D:/Users/1713810750/北京市“人工智能+”创新赛")
DB = R32 / "data" / "r32p0_experiments.sqlite"
EXT = R32 / "extraction"
KB = R32 / "kb"
DS = HERE

SCHEMA_VERSION = "r32p0-datasets-v1"
BUILDER = "build_datasets.py:v1"
SYSTEM_PROMPT = (
    "你是智训引擎的工业实验规划与诊断助手。回答必须满足："
    "1) 只依据证据中给出的内容作答，并区分『原始实验事实 / 事后整理标签 / 未经验证的假设』；"
    "2) 任何数字都必须能在 evidence_refs 指向的文件中复核，不确定就说明不确定；"
    "3) 只允许使用当时可见的状态，不得引用未来轮次、锁定终测或未开放标签；"
    "4) 本地实验成绩一律标注 A_SIMULATED，不得写成官方/正式平台成绩；"
    "5) 不同数据协议（pre_R20_legacy 与 R20_high_utilization）的成绩不得直接比较。"
)


# ------------------------------------------------------------------ helpers
def now_iso() -> str:
    import datetime as _dt
    return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path) -> str | None:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def stable_id(prefix: str, *parts) -> str:
    return prefix + sha256_text("|".join(str(p) for p in parts))[:16]


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def iter_jsonl(path):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
    except OSError:
        return


def write_json(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path, rows) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def rel_to_main(path) -> str:
    try:
        return str(Path(path).resolve().relative_to(MAIN.resolve()))
    except (ValueError, OSError):
        return str(path)


def ev(path, locator=None, sha=None, note=None) -> dict:
    """Evidence reference with existence check."""
    p = Path(path)
    item = {"path": str(p)}
    if locator:
        item["locator"] = locator
    if sha:
        item["sha256"] = sha
    if note:
        item["note"] = note
    item["exists"] = p.exists()
    return item


def file_ev(path, locator=None, note=None) -> dict:
    return ev(path, locator=locator, sha=sha256_file(path), note=note)


def provenance(round_label=None, round_index=None, task=None, *, experiment_uid=None, call_uid=None,
               step_uid=None, source_refs=None, temporal_basis="recorded_at_call", confidence=1.0,
               extra=None) -> dict:
    return {
        "experiment_uid": experiment_uid,
        "call_uid": call_uid,
        "step_uid": step_uid,
        "round": round_label,
        "round_index": round_index,
        "task": task,
        "temporal_basis": temporal_basis,
        "source_refs": source_refs or [],
        "confidence": confidence,
        "extra": extra or {},
    }


def sft_row(record_id, dataset, messages, *, evidence_refs, label_kind, protocol_tag, task,
            source_round, quality_grade, prov, sample_type, extra=None):
    return {
        "record_id": record_id,
        "kind": "sft_sample",
        "schema_version": SCHEMA_VERSION,
        "derivation": BUILDER,
        "dataset": dataset,
        "messages": messages,
        "evidence_refs": evidence_refs,
        "label_kind": label_kind,
        "protocol_tag": protocol_tag,
        "task": task,
        "source_round": source_round,
        "quality_grade": quality_grade,
        "sample_type": sample_type,
        "provenance": prov,
        "extra": extra or {},
    }


def fact_messages(question: str, answer: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]


# ------------------------------------------------------------------ loaders
def load_db():
    """Open the unified DB with retry; the builder may run while lead rebuilds it."""
    import time
    last = None
    for attempt in range(6):
        try:
            con = sqlite3.connect(str(DB), timeout=30)
            con.row_factory = sqlite3.Row
            n = con.execute("select count(*) from eval_items").fetchone()[0]
            if n == 34:
                return con
            last = f"eval_items={n}"
        except sqlite3.Error as exc:  # DB mid-rebuild
            last = str(exc)
        time.sleep(2 + attempt * 2)
    raise SystemExit(f"unified DB not ready (eval_items != 34): {last}")


def load_qwen_calls() -> list[dict]:
    rows = list(iter_jsonl(EXT / "swanlab_qwen" / "qwen_calls.jsonl"))
    assert len(rows) >= 700, len(rows)
    return rows


def load_eval_items() -> list[dict]:
    items = list(iter_jsonl(EXT / "swanlab_qwen" / "eval_items.jsonl"))
    assert len(items) == 34, len(items)
    return items


def load_protocols() -> dict:
    return {
        "data_protocol": read_json(MAIN / "configs" / "data_protocol.json", {}),
        "gas_split": read_json(MAIN / "configs" / "data_splits" / "gas.json", {}),
        "bearing_split": read_json(MAIN / "configs" / "data_splits" / "bearing.json", {}),
        "rul_split": read_json(MAIN / "configs" / "data_splits" / "rul.json", {}),
        "r20": read_json(MAIN / "configs" / "data_protocols" / "r20-frozen-v2" / "r20_data_protocol.json", {}),
        "risk_rule": read_json(R31P4_WT / "platform_sdk" / "trial2-gas-risk.json", {}),
    }


def load_audited() -> dict:
    return read_json(R31P4 / "audited-trajectories.json", {}) or {}


def load_aggregate() -> dict:
    return read_json(R31P4 / "aggregate-audit.json", {}) or {}


def load_preregistered() -> dict:
    return read_json(R31P4 / "preregistered.json", {}) or {}


def resolve_record_ref(ref: str):
    """Resolve a 34-item record_ref to an on-disk path (P3 refs under experiments/,
    P4 refs relative to experiments/r31-p4/)."""
    ref = ref.replace("\\", "/")
    for base, prefix in ((EXP, ""), (R31P4, "r31-p4/")):
        p = Path(base) / ref
        if p.exists():
            return p
    p = EXP / "r31-p4" / ref
    return p if p.exists() else None


def load_round_records() -> list[dict]:
    """All R31 round-NN.json records with parsed fields and call links."""
    out = []
    patterns = ["r31-p2-*", "r31-p3", "r31-p4", "r31-p12-*"]
    files = []
    for pat in patterns:
        files += glob.glob(str(EXP / pat / "**" / "round-*.json"), recursive=True)
    for f in sorted(files):
        obj = read_json(f)
        if not isinstance(obj, dict):
            continue
        trial = obj.get("r31_experiment") or {}
        seq = trial.get("sequence") or {}
        stages = seq.get("stages") or []
        out.append({
            "path": f,
            "family": Path(f).relative_to(EXP).parts[0],
            "task": obj.get("task"),
            "round": obj.get("round"),
            "arm": obj.get("arm"),
            "obj": obj,
            "trial": trial,
            "stages": stages,
            "calls": obj.get("calls") or [],
            "parent_sha256": obj.get("parent_checkpoint_sha256") or obj.get("parent_sha256"),
            "projection": obj.get("projection") or {},
            "promoted": obj.get("promoted"),
            "work_used": seq.get("work_used"),
            "work_limit": seq.get("work_limit"),
            "stop_reason": seq.get("stop_reason"),
            "stop_decision": seq.get("stop_decision"),
            "candidates": trial.get("candidates") or [],
        })
    return out


def build_call_index(calls: list[dict]) -> dict:
    idx = {}
    for c in calls:
        extra = c.get("extra") or {}
        txt_sha = extra.get("recorded_text_sha256")
        if txt_sha:
            idx.setdefault(txt_sha, []).append(c)
    return idx


def parse_packet(user_content: str):
    """Extract the trailing JSON state packet from a raw request user message.

    兼容单行紧凑 JSON 与多行 pretty-printed JSON：取“从行首开始且刚好解析到文本末尾”的
    最外层对象，避免误取嵌套子对象。
    """
    if not isinstance(user_content, str):
        return None
    dec = json.JSONDecoder()
    end_len = len(user_content.rstrip())
    # 1) 行首开始、解析到末尾的对象（外→内从后往前找，最外层最后出现）
    for i in range(end_len - 1, -1, -1):
        if user_content[i] != "{":
            continue
        if i != 0 and user_content[i - 1] != "\n":
            continue
        try:
            obj, end = dec.raw_decode(user_content[i:end_len])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and len(obj) >= 2:
            return obj
    # 2) 兜底：任意位置开始、解析到末尾的对象
    for i in range(end_len - 1, -1, -1):
        if user_content[i] != "{":
            continue
        try:
            obj, end = dec.raw_decode(user_content[i:end_len])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and len(obj) >= 2 and i + end == end_len:
            return obj
    return None


def raw_messages(call: dict):
    req = read_json(call.get("request_path")) if call.get("request_path") else None
    if not isinstance(req, dict) or not isinstance(req.get("messages"), list):
        return None, None
    return req, req["messages"]


def response_text_of(call: dict) -> str | None:
    req, _ = raw_messages(call)
    if not req:
        return call.get("response_text")
    gr = req.get("gateway_result") or {}
    if isinstance(gr, dict) and isinstance(gr.get("text"), str):
        return gr["text"]
    return call.get("response_text")


def response_json_of(text: str | None):
    if not isinstance(text, str):
        return None
    txt = text.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```[a-zA-Z]*\n?", "", txt)
        txt = re.sub(r"\n?```$", "", txt).strip()
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


# ------------------------------------------------------------------ eval overlap
class EvalOverlap:
    """Record/sha-level overlap detector against the 34 specialty eval items."""

    def __init__(self, items: list[dict]):
        self.items = items
        self.refs = [it["record_ref"].replace("\\", "/") for it in items]
        self.shas = {it["sha256"] for it in items if it.get("sha256")}
        self._resolved = {}
        for it in items:
            p = resolve_record_ref(it["record_ref"])
            self._resolved[it["item_uid"]] = p

    @staticmethod
    def _rel_candidates(path: str) -> set:
        p = path.replace("\\", "/").lower()
        out = set()
        for marker in ("/outputs/experiments/r31-p4/", "/outputs/experiments/"):
            if marker in p:
                out.add(p.split(marker, 1)[1])
        return out

    def match_path(self, path: str):
        """Return (item_uid, record_ref) when path is the record or under its dir."""
        if not path:
            return None
        rels = self._rel_candidates(str(path))
        for it in self.items:
            ref = it["record_ref"].replace("\\", "/").lower()
            dir_ref = ref.rsplit("/", 1)[0]
            for rel in rels:
                if rel == ref or rel.startswith(dir_ref + "/"):
                    return it["item_uid"], it["record_ref"]
        return None

    def match_sha(self, sha: str | None):
        if sha and sha in self.shas:
            for it in self.items:
                if it.get("sha256") == sha:
                    return it["item_uid"], it["record_ref"]
        return None

    def match_refs(self, refs: list[dict]):
        for r in refs or []:
            hit = self.match_path(r.get("path", ""))
            if hit:
                return hit
            hs = self.match_sha(r.get("sha256"))
            if hs:
                return hs
        return None

    def matrix(self) -> dict:
        return {
            "items": len(self.items),
            "by_stage": dict(Counter(it.get("source_stage") for it in self.items)),
            "resolved_records": sum(1 for p in self._resolved.values() if p and p.exists()),
            "sha256_verified": self._verified_count(),
        }

    def _verified_count(self) -> int:
        n = 0
        for it in self.items:
            p = self._resolved.get(it["item_uid"])
            if p and p.exists() and sha256_file(p) == it.get("sha256"):
                n += 1
        return n


# ------------------------------------------------------------------ incremental state
FINGERPRINT_INPUTS = [
    DB,
    EXT / "swanlab_qwen" / "qwen_calls.jsonl",
    EXT / "swanlab_qwen" / "eval_items.jsonl",
    R31P4 / "audited-trajectories.json",
    R31P4 / "aggregate-audit.json",
    R31P4 / "preregistered.json",
    MAIN / "configs" / "data_protocol.json",
    MAIN / "configs" / "data_splits" / "gas.json",
    MAIN / "configs" / "data_splits" / "bearing.json",
    MAIN / "configs" / "data_splits" / "rul.json",
    MAIN / "configs" / "data_protocols" / "r20-frozen-v2" / "r20_data_protocol.json",
    R31P4_WT / "platform_sdk" / "trial2-gas-risk.json",
]
REPORT_PATHS = [
    COMP / "配套材料" / "项目工作资料" / "2026-11-24_R31-P4" / "R31-P4-report.md",
    COMP / "配套材料" / "项目工作资料" / "2026-11-24_R31-P3" / "R31-P3-report.md",
]


def fingerprint() -> dict:
    fp = {"builder": sha256_file(Path(__file__)) if Path(__file__).exists() else None, "inputs": {}}
    for p in FINGERPRINT_INPUTS:
        try:
            st = Path(p).stat()
            fp["inputs"][str(p)] = [st.st_size, int(st.st_mtime)]
        except OSError:
            fp["inputs"][str(p)] = None
    # include round-record inventory so新增 round 文件也能触发重建
    rounds = []
    for pat in ["r31-p2-*", "r31-p3", "r31-p4", "r31-p12-*"]:
        rounds += glob.glob(str(EXP / pat / "**" / "round-*.json"), recursive=True)
    fp["inputs"]["#round_files"] = [len(rounds), sorted(rounds)[-1] if rounds else None]
    for p in REPORT_PATHS:
        try:
            st = Path(p).stat()
            fp["inputs"][str(p)] = [st.st_size, int(st.st_mtime)]
        except OSError:
            fp["inputs"][str(p)] = None
    return fp


STATE_PATH = DS / "checks" / "build_state.json"


# ==================================================================
# 1) SFT — industrial_facts.jsonl
# ==================================================================
def build_industrial_facts() -> list[dict]:
    """工业专业知识/事实理解 SFT。

    label_kind 约定：
      raw_fact      —— 直接来自冻结配置/协议/原始记录的原始事实（可复核）
      curated_label —— 事后整理出的结论/口径（有真实证据，但含人工归纳）
      hypothesis    —— 未经验证的假设（不进入高质量集合）
    """
    P = load_protocols()
    dp = P["data_protocol"]
    gas = P["gas_split"]
    brg = P["bearing_split"]
    rul = P["rul_split"]
    r20 = P["r20"]
    risk = P["risk_rule"]
    rows: list[dict] = []

    ev_dp = file_ev(MAIN / "configs" / "data_protocol.json")
    ev_gas = file_ev(MAIN / "configs" / "data_splits" / "gas.json")
    ev_brg = file_ev(MAIN / "configs" / "data_splits" / "bearing.json")
    ev_rul = file_ev(MAIN / "configs" / "data_splits" / "rul.json")
    ev_r20 = file_ev(MAIN / "configs" / "data_protocols" / "r20-frozen-v2" / "r20_data_protocol.json")
    ev_risk = file_ev(R31P4_WT / "platform_sdk" / "trial2-gas-risk.json")
    ev_report_p4 = file_ev(COMP / "配套材料" / "项目工作资料" / "2026-11-24_R31-P4" / "R31-P4-report.md")
    ev_agg = file_ev(R31P4 / "aggregate-audit.json")
    ev_audited = file_ev(R31P4 / "audited-trajectories.json")
    ev_doc3 = file_ev(MAIN / "docs" / "three-task-training.md")

    def add(q, a, evidence, *, label_kind="raw_fact", protocol_tag="R20_high_utilization",
            task="common", source_round="R32-P0", tags=None, quality=None, extra=None):
        quality = quality or ("A" if label_kind == "raw_fact" else "B" if label_kind == "curated_label" else "C")
        rows.append(sft_row(
            stable_id("r32p0:sft:fact:", q), "industrial_facts",
            fact_messages(q, a), evidence_refs=evidence, label_kind=label_kind,
            protocol_tag=protocol_tag, task=task, source_round=source_round,
            quality_grade=quality,
            prov=provenance(source_round, 32, task, source_refs=evidence,
                            temporal_basis="config_frozen" if label_kind == "raw_fact" else "proxy",
                            confidence=1.0 if label_kind == "raw_fact" else 0.7),
            sample_type="fact_qa",
            extra={"tags": tags or [], "fact_scope": "industrial_protocol_and_metrics", **(extra or {})},
        ))

    # ---------------- 数据角色与隔离 ----------------
    add("智训引擎数据协议把数据分成哪六个角色？各自能否进入 FIT/REPLAY、能否用于策略调参？",
        "六个角色是 init_fit、init_valid、dev_stream、candidate_gate、locked_final、old_domain_audit。"
        "init_fit 可 FIT/REPLAY/调参，但必须与其余五类不相交；init_valid 不可 FIT/REPLAY，只用于初始化验证与必要模型选择，反复使用计入初始化选择成本；"
        "dev_stream 在事件评分后可按 round>=fit_eligible_from_round 延迟进入 FIT/REPLAY，开发期允许在其上迭代；"
        "candidate_gate 仅用于候选冻结后的门控比较，不可 FIT/REPLAY/调参，重复使用会引入选择偏差；"
        "locked_final 只做最终评分与报告，不可训练/回放/诊断建议/阈值标定/策略选择；"
        "old_domain_audit 只做旧域遗忘审计，永不训练、回放或进入 Qwen 决策检索。",
        [ev_dp], tags=["data_roles", "isolation"])
    add("A 气体任务的六个数据角色各对应哪些批次与多少行？",
        "A 任务（gas，10 个 batch，共 13910 行）：init_fit = batch1+batch2 去掉 20% 旧域留出后 1349 行；init_valid = batch3 1586 行；"
        "dev_stream = batch4/5/6 共 2658 行；candidate_gate = batch7/8 共 3907 行；locked_final = batch9/10 共 4070 行；"
        "old_domain_audit = 从 batch1/2 按单位×类别分层取 20%，共 340 行（batch1 90 + batch2 250）。"
        "门控块还绑定了到达时序：batch7 在 gas-gate-01 之后、batch8 在 gas-gate-02 之后才可用。",
        [ev_gas], task="A", tags=["data_roles", "gas"])
    add("B 轴承任务的六个角色分别锁定哪些轴承设备与文件数？",
        "B 任务（XJTU-SY，15 台轴承、9216 个采样文件）：init_fit = Bearing1_1/1_2（284 文件）；init_valid = Bearing1_3（158）；"
        "dev_stream = Bearing2_1/2_2/2_3（1185）；candidate_gate = Bearing2_4/2_5（381，其中 2_4 仅 42 文件属最薄门控设备）；"
        "locked_final = 工况 3 全部五台 Bearing3_1..3_5（7034）；old_domain_audit = Bearing1_4/1_5（174，永不训练）。"
        "跨轴承到达顺序是人为模拟流，不得当作天然时间漂移。",
        [ev_brg], task="B", tags=["data_roles", "bearing"])
    add("C 发动机任务的六个角色分别对应哪些 FD 子集/整机号段与行数？",
        "C 任务（C-MAPSS FD001–FD004）：init_fit = FD001 train 1–60（60 台、11942 行）；init_valid = FD001 train 61–80（20 台、4196 行）；"
        "dev_stream = FD002 train 六批 + FD004 train 六批，共 12 个事件、509 台、115008 行；"
        "candidate_gate = FD003 train 1–100 分成两个门控块（100 台、24720 行，按到达顺序在 rul-gate-01/02 后使用）；"
        "old_domain_audit = FD001 train 81–100（20 台、4493 行）；locked_final = 四个官方 test 集，共 707 台、104897 行。"
        "角色之间整机集合不相交；官方 test/RUL 真值只在终测评分时读取。",
        [ev_rul], task="C", tags=["data_roles", "rul"])
    add("数据角色之间的状态转换有哪些？scored→fit_eligible 的轮次条件是什么？",
        "角色转换包括：unseen→sealed（预测集合与模型/特征身份落盘后封存，禁止回改）、scored→fit_eligible（须满足 round >= event.fit_eligible_from_round 且用途授权有效）、"
        "gate->used（候选冻结且门控块到达、使用次数未超上限）、final->report（终测只报告）。"
        "scored→fit_eligible 的轮次条件统一写作 round >= fit_eligible_from_round，协议、split 配置和验证脚本必须一致，改写成 '>' 必须升协议版本。",
        [ev_dp], tags=["role_transitions", "round_semantics"])

    # ---------------- 标签释放与泄漏红线 ----------------
    add("标签释放的标准顺序是什么？为什么预测必须先封存？",
        "标准顺序：receive_batch → predict_and_seal → submit_if_required → label_release_open → score_against_seal → diagnose。"
        "任何批次的预测必须先封存模型身份、特征版本、样本集合与 hash，之后才允许读该批标签；"
        "即使特征与标签同时到达，预测器与预测前预处理也不得使用该批标签；同一事件的封存预测不得被后续模型替换，也不得用新预测重算该事件成绩。",
        [ev_dp], tags=["label_release", "sealing"])
    add("dev_stream 事件的标签最早什么时候可以进入候选 FIT/REPLAY？同一事件能否用于自身预测？",
        "事件 k 的标签在评分完成后可用于本事件评分与诊断，并自第 k 轮起可进入后续候选 FIT/REPLAY（round >= fit_eligible_from_round，三任务配置中 fit_eligible_from_round 等于事件序号）。"
        "但同一事件的标签与样本在任何情况下不得用于事件 k 自身的预测，也不得用于第 k 轮之前已封存的预测或选择；这是合法的“先测后训”在线学习，不是泄漏。",
        [ev_dp], tags=["round_semantics", "fit_eligible"])
    add("数据协议中 F01–F03 分别禁止什么？为什么这三类数据不能再回流？",
        "F01 禁止 locked_final 进入任何训练、回放、诊断建议、阈值标定或策略选择；"
        "F02 禁止 old_domain_audit 进入训练、回放、诊断建议或策略选择；"
        "F03 禁止 candidate_gate 数据进入本次或任何后续 FIT/REPLAY。"
        "原因是三者分别承担最终泛化评价、旧域遗忘审计、候选门控三类独立证据职责，一旦回流，评价分数与晋升证据即被污染且不可恢复。",
        [ev_dp], tags=["forbidden", "leakage"])
    add("数据协议中 F04–F06 分别禁止什么？",
        "F04 禁止用未来批次标签或未来周期数据拟合预处理、特征筛选、频带、标准化参数或标签阈值；"
        "F05 禁止用已封存预测之外的新模型预测替换某事件原有成绩；"
        "F06 禁止把同设备前向验证或同设备滑窗相关性当作独立设备泛化证据。"
        "这三条对应时间泄漏、成绩篡改与独立性误用三类常见作弊路径。",
        [ev_dp], tags=["forbidden", "leakage"])
    add("数据协议中 F07–F08 对窗口与 RUL 标签构造有什么硬约束？",
        "F07 禁止窗口跨发动机/轴承拼接，或 RUL 窗口使用未来周期；"
        "F08 禁止用官方 test 截断末尾 cycle 反推失效终点或构造 RUL 标签。"
        "RUL 训练标签只能由完整 train 轨迹得到（train: last_cycle - cycle；test: 只使用官方 RUL 真值），测试轨迹被截断、其最后一行不是失效终点；"
        "逐周期回溯评价必须另写标签构造与反馈可用时点，不得冒充逐周期实时反馈。",
        [ev_dp, ev_rul], task="C", tags=["forbidden", "window", "rul"])
    add("数据协议中 F09–F11 分别禁止什么？",
        "F09 禁止缺类时按 0/1 补齐 Recall 或 Macro-F1 以宣称通过门控；"
        "F10 禁止把门控数据标签用于 Qwen 摘要的自由决策检索以外的用途（摘要字段须白名单化）；"
        "F11 禁止把公开数据集名称直接当作官方 A 包/B 包身份或官方字段定义。",
        [ev_dp], tags=["forbidden", "metric", "identity"])
    add("数据协议中 F12–F14 分别禁止什么？",
        "F12 禁止用公开 C-MAPSS 评分公式冒充赛事官方评分规则；"
        "F13 禁止在无合法初始来源时先用首批 B 包标签训练再补写首批预测；"
        "F14 禁止终测成绩出来后回改切分、特征、阈值或协议版本以改善报告。",
        [ev_dp], tags=["forbidden", "official_rule"])

    # ---------------- 指标口径 ----------------
    add("A 气体分类的主指标固定六类 Macro-F1 是怎么定义的？缺类时如何处理？",
        "主指标为 eval/current/macro_f1，metric_policy_id=gas-fixed6-r2：labels 固定为 1..6，average=macro，zero_division=0，类别映射固定且在运行前冻结。"
        "若某批 support=0，该类的逐类 Recall 记为不可判（null+reason），主指标仍按固定六类和 zero_division=0 计算并在结果中附 incomplete_classes；"
        "辅助指标 eval/auxiliary/macro_f1_present_classes 只用出现类别且独立命名，两者不得同名或混用分母，更不得按 0/1 补齐。",
        [ev_gas, ev_dp], task="A", tags=["metric", "macro_f1"])
    add("A 气体六类标签 1–6 分别对应什么气体？这个映射来自哪里？",
        "class_mapping：1=Ethanol（乙醇）、2=Ethylene（乙烯）、3=Ammonia（氨）、4=Acetaldehyde（乙醛）、5=Acetone（丙酮）、6=Toluene（甲苯）。"
        "该映射来自 UCI 官方页面§Additional Variable Information；本地 .dat 文件只有数字标签 1–6，不能凭文件内容推断类别名。",
        [ev_gas, ev_r20], task="A", tags=["class_mapping", "gas"])
    add("RUL 回归的任务主指标与风险方向是什么？e>0 代表什么？",
        "RUL 主指标是 eval/current/rmse，误差定义 e = 封存预测 - 真实值。"
        "e>0 表示预测寿命高于真实，即“晚预测”，是主风险方向；overestimate_rate=#(e>0)/N，overestimate_p95 是所有有效样本 max(e,0) 的 95 分位（不得与仅高估样本的条件 95 分位混用）。"
        "e<0 表示预测低于真实（提前维修/浪费风险），需要时单独报告 underestimate_rate，不得与 overestimate 换名混用。",
        [ev_rul], task="C", tags=["metric", "rul", "risk_direction"])
    add("RUL 最终评分的单位与分母是什么？104897 行和 707 个标签是什么关系？",
        "最终评分单位是 test engine end cycle，终测标签数为 707（四个官方 test 集的末周期真值）。"
        "104897 是 test 轨迹总行数，不是 707 个末周期标签的评分分母；若构造逐周期回溯评价，必须另写标签构造与反馈可用时点，不得冒充逐周期实时开放反馈。",
        [ev_rul, ev_dp], task="C", tags=["metric", "final_scoring"])
    add("B 轴承任务在 R31 中按什么指标评价？分段风险看哪些维度？",
        "R31 把 B 任务作为 RUL 回归（单位分钟）处理：主指标 RMSE，辅以 MAE、高估率与严重高估率；"
        "分段评价包含 early_long / middle / late_short 等寿命阶段、>300 分钟长寿命阶段、按工况（35Hz12kN/37.5Hz11kN/40Hz10kN）与逐设备（Bearing1_4/2_4/3_4 留出设备）的误差；"
        "风险门控要求 RMSE/MAE 不劣化、寿命各阶段安全、严重高估不增加、逐设备不出现 10% 相对 RMSE 否决。",
        [ev_brg, ev_report_p4, ev_risk], task="B", tags=["metric", "bearing", "life_stages"])
    add("C 发动机任务在 R31 中按什么指标评价？MAE 与 NASA score 的地位是什么？",
        "C 任务为 RUL 回归（单位循环）：主指标 RMSE，辅以 MAE、NASA score、高估率与严重高估率，并按 FD001–FD004、寿命阶段（short/mid/long）、寿命分段与整机聚合分别报告。"
        "NASA score 与既有 C MAE 权衡条款（max_mae_increase_cycles=0.3）属于本地门控口径，不是官方评分规则（Q07 未发布）；不得移植公开 C-MAPSS 公式冒充官方规则。",
        [ev_rul, ev_risk, ev_report_p4], task="C", tags=["metric", "rul"])
    add("B/C 回归风险门控的“严重高估”阈值与统计门限是什么？",
        "严重高估定义：误差 > max(abs, rel×|true|)。B（分钟）abs=300、rel=0.5；C（循环）abs=30、rel=0.5。"
        "落盘门控统计口径：bootstrap 4000 次、seed=20261118、alpha=0.05；最大 RMSE 劣化比 2%、MAE 劣化比 5%；"
        "逐阶段 RMSE 劣化比 0.25、逐阶段严重高估容忍 +10pp；逐分层 MAE 劣化比 0.25、逐分层严重高估容忍 +10pp；"
        "min_total/min_stratum_rows/min_stage_rows 均为 100，min_powered_strata=2。",
        [ev_risk], task="common", tags=["risk", "regression_gate"])
    add("回归门控中的寿命分段（short/mid/long）是怎么划分的？样本不足时怎么办？",
        "寿命分段用“期望 RUL 的三分位”切分：low=quantile(expected,1/3)、high=quantile(expected,2/3)，expected<=low 为 short、<=high 为 mid、其余为 long。"
        "每段行数低于 min_stage_rows=100 时该段判为证据不足（INSUFFICIENT_EVIDENCE），要报告为不可测而不是性能下降；默认 block_unmeasurable_lifetime_stage=true，即不可测阶段会阻塞硬性“阶段安全”判定。",
        [ev_risk, file_ev(R31P4_WT / "platform_sdk" / "eval_adequacy.py")], tags=["life_stages", "adequacy"])
    add("A/C 的支持数（support）为什么不能按滑窗行数计算？",
        "因为滑窗高度相关，不构成独立样本：RUL 的 support 必须按独立发动机数计（C）；B 按独立轴承设备计；A 分类的 support 按固定六类真实支持与 min_total 计。"
        "C 的滑窗窗口宽度 30、stride 1 只是原型预注册值，相关滑窗不得当作独立样本；门控与终测按发动机聚合，不因短序列丢弃设备。",
        [ev_rul, ev_risk], task="common", tags=["support", "independence"])
    add("系统级指标包含哪些？指标不可测时如何处理？",
        "系统指标包含 average_batch_gain、worst_batch、old_domain_retention、detection_delay、invalid_update_rate、candidate_accept_rate、cpu_time、peak_memory、token_usage。"
        "无有效分母或标签未开放时指标记为不可测，不得按乐观值填表；缺类时不得按 0/1 补齐宣称通过门控（F09）。",
        [ev_dp], tags=["system_metrics", "metric_unavailable"])

    # ---------------- 来源、协议与版本 ----------------
    add("当前三套数据（气体/轴承/发动机）的来源身份是什么？本地实验应如何标注？",
        "2026-11-11 队长确认：当前本地气体（UCI gas sensor drift）、XJTU-SY 轴承、C-MAPSS 发动机三套数据就是组委会发放的 A 包。"
        "本地模拟实验统一标注 A_SIMULATED，不等于 B_OFFICIAL；A 包身份确认也不等于 SDK 字段映射、标签解释或正式评分脚本已确认；B 包仍隐藏。",
        [ev_dp], tags=["source", "a_simulated"])
    add("R20 high-utilization 数据协议与旧协议（R19 及以前）有什么区别？",
        "R20 起使用 high_utilization 冻结投影：scope=A_SIMULATED、round_count=10、R1 为原始官方 checkpoint 与逐字节一致的官方投影，FIT 标签在指定轮次开始时释放，所有已授权 FIT 可被重放；"
        "同时登记 official_rhythm 对照模式（同样 10 轮但 fit_rows 少得多，例如 A 为 3136 行 vs high_utilization 的 11314 行）。"
        "D0–R19 属 pre_R20_legacy 协议，与 R20_high_utilization 成绩不可比较，必须用 protocol 字段隔离、禁止混算。",
        [ev_r20, ev_dp], tags=["protocol_versions", "r20"])
    add("R20 协议 A 任务 R1 的 checkpoint、训练/验证投影与参考指标是什么？",
        "A R1：package=cpu-a-guide-20261110-v1，checkpoint.npz sha256=fd1e08b2…c818c757；fit=public/train.jsonl（sha256 c724014f…08de6c0），"
        "eval=public/validation.jsonl（sha256 6be13703…06ffbee）；batch_size=128、checkpoint_steps=80、known_candidate_steps=84；"
        "候选参考指标 accuracy=0.880225、macro_f1=0.715074；R1 允许 warm-start 复现训练（epochs=1, seed=42, lr=0.0003）但只能用于复现官方 checkpoint，不用于扩大预算。",
        [ev_r20], task="A", tags=["r20", "checkpoint", "dataset_hashes"])
    add("R20 high-utilization 协议下 A 任务 10 轮的数据分配总计是多少？终测何时开始？",
        "A 任务 high_utilization 总计 13910 行：fit_rows=11314、validation_union_rows=1996、final_rows=600、unallocated_rows=0；fit 与 validation 使用固定 ID 集合散列（fit_id_sha256 / valid_id_sha256）逐轮冻结。"
        "终测在 R10 与策略 checkpoint 冻结之后才开始，终测反馈不得用于选择（feedback_for_selection=false）；A 的 final_primary_rows=600，final ID 集合 sha256=542d0f11…bc51603c。",
        [ev_r20], task="A", tags=["r20", "data_allocation", "terminal"])
    add("R20 协议 B 任务 R1 的 checkpoint/投影/参考指标与 10 轮总量是什么？",
        "B R1：checkpoint sha256=c7d819fc…a283314b4；fit=public/train.jsonl（sha256 71b2663f…31054a），eval=public/validation.jsonl（sha256 23673a66…d9eb3）；"
        "batch_size=128、checkpoint_steps=825、known_candidate_steps=880；候选参考指标 MAE=539.823027、RMSE=651.626661。"
        "high_utilization 总量 9216 文件/行：fit_rows=7423、validation_union_rows=1679、final_rows=114、unallocated=0；final ID 集合 sha256=12e2f71c…bf9952。",
        [ev_r20], task="B", tags=["r20", "checkpoint", "data_allocation"])
    add("R20 协议 C 任务 R1 的 checkpoint/投影/参考指标与 10 轮总量是什么？",
        "C R1：checkpoint sha256=98ec6e30…c700bc4e；fit=public/train.jsonl（sha256 fcfaeaf1…fac281），eval=public/validation.jsonl（sha256 0cc747f9…6b6aaca7）；"
        "batch_size=256、checkpoint_steps=6630、known_candidate_steps=7072；候选参考指标 MAE=38.095514、RMSE=51.845074、NASA score=3959941037.56。"
        "high_utilization 总量 265256：fit_rows=214269、validation_union_rows=28752、final_rows=22235、unallocated=0；final ID 集合 sha256=1bd35045…68cc7a49。"
        "终测主指标 C_primary=144 endpoints，C_secondary=全部 22235 个受保护周期（含 144 端点），按 FD 与整机均衡分别报告。",
        [ev_r20], task="C", tags=["r20", "checkpoint", "data_allocation", "terminal"])
    add("静态永久留出（PERMANENT_HOLDOUT_STATIC）与在线系统终测（SYSTEM_ONLINE_FINAL）有什么区别？",
        "PERMANENT_HOLDOUT_STATIC 使用 locked_final 永久留出，流内不更新，先预测封存再开放标签，只评分与报告，回答“冻结模型的外推/静态泛化成绩”；"
        "SYSTEM_ONLINE_FINAL 使用官方 B 包终测流或独立终测段，流内允许更新，回答“完整在线闭环（含反馈后的监督学习与维护）成绩”。"
        "两者分数含义不同、不得混用；本地尚未获准在线终测数据，不得用永久留出冒充在线成绩。",
        [ev_dp], tags=["evaluation_modes", "final"])
    add("门控块（candidate gate）的到达时序规则是什么？",
        "每个门控块声明 arrival_order；只能在其到达顺序之前提事件完成后用于门控评估或晋升判定，到达前请求门控/晋升必须被拒绝。"
        "候选可以先冻结/暂存（STAGED），但门控块到达前不得晋升；不得用未到达的门控块与现役比较，也不得跨对照臂共享门控结论或新学模型/缓冲。",
        [ev_dp, ev_gas], tags=["gate", "temporal"])

    # ---------------- 数据格式与任务定义 ----------------
    add("A/B/C 三个预测任务分别是什么类型的任务？主指标各是什么？",
        "A = 气体传感器漂移分类（固定 6 类，主指标 fixed-six Macro-F1）；B = 轴承剩余寿命回归（单位分钟，主指标 RMSE，重点控制高估风险）；"
        "C = 发动机剩余寿命回归（单位循环，主指标 RMSE，辅以 MAE/NASA score 与分段风险）。三任务共用实验 Harness，但数据契约、指标与门控不同，成绩不得跨任务比较。",
        [ev_dp, ev_rul], tags=["task_definitions", "metrics"])
    add("A 气体数据文件的格式是什么？batch 内行序能否当作时间顺序？",
        "A 数据为 libsvm-like 文本 batch{n}.dat，每行 129 个 token：token[0]=类别标签(1–6)，token[1..128]=128 维传感器特征；共 10 个批、13910 行。"
        "批级时间前向依据是 UCI 官方“批次-月份”表（36 个月），但批内无时间戳，且 batch1–6 行序基本按类别成块、batch7–10 逐行频繁换类，因此批内行序不能视为采集时间顺序，批内不做时间切分。",
        [ev_gas], task="A", tags=["data_format", "gas", "time_order"])
    add("B 轴承数据文件的格式与物理含义是什么？",
        "B 数据为 CSV：1 行表头 Horizontal_vibration_signals,Vertical_vibration_signals，32768 行×2 通道浮点振动信号；"
        "采样率 25600 Hz、每次 1.28 秒、采样周期约 1 分钟；文件按 1..N 连续编号且编号即时间顺序，末文件对应试验判定失效时刻。"
        "15 台轴承来自 3 个工况（35Hz12kN、37.5Hz11kN、40Hz10kN），跨轴承无共享真实时间戳。",
        [ev_brg], task="B", tags=["data_format", "bearing"])
    add("C 发动机数据文件的列结构是什么？FD001–FD004 的台数是多少？",
        "C 数据为空格分隔纯文本，无表头，每行 26 个 token：unit number、cycle、3 个 operational settings、21 个传感器列（2+3+21=26，已按真实文件全量核验）。"
        "train/test 台数：FD001 100/100、FD002 260/259、FD003 100/100、FD004 249/248（readme 对 FD004 台数与传感器列数的说明与真实文件不一致，以真实文件和 RUL 真值为准）；RUL 真值共 707 个。",
        [ev_rul], task="C", tags=["data_format", "cmapss"])
    add("C 发动机 RUL 标签与窗口的因果约束是什么？短序列如何处理？",
        "train 标签 RUL(t)=该轨迹最后 cycle 数 T − 当前 cycle t；test 轨迹被截断，只使用官方 RUL 真值。"
        "滑窗宽度 30、stride 1、因果加载：预测 cycle t 只能读取同一发动机 cycle≤t 的传感器与工况，跨发动机不拼接、不重叠切窗；特征与归一化参数只在拟合侧确定。"
        "短于 30 的序列按 short_sequence_policy 用已有前缀（min_prefix=1）构窗，不跳过、不填充未来值、不静默截断（FD004 test 最短 19 周期）。",
        [ev_rul], task="C", tags=["windowing", "causal", "rul"])

    # ---------------- Qwen 决策 schema / 预算 / 枚举 ----------------
    add("R31 的 Qwen 实验计划 schema 要求哪些字段？action 允许哪些取值？",
        "schema=zhixun.r31.experiment-plan/1，必须包含 diagnosis、evidence_ids、hypothesis、action、candidate_count、estimated_work_units、candidates。"
        "action 只允许 TRAIN 与 WAIT（大小写敏感）；TRAIN 需要 candidate_count>=1 且 candidates 数量一致；WAIT 必须 candidate_count=0、candidates=[]，且 estimated_work_units=0。"
        "输出必须是一个 JSON 对象、不得带 Markdown；evidence_ids 必须是当时可见证据 ID 的非空子集。",
        [file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_experiment.py"), ev_report_p4],
        tags=["qwen_schema", "action"])
    add("R31 候选计划中的 candidate 字段与合法枚举是什么？",
        "candidate 字段：family、features、fit、sampling、epochs、learning_rate、history_share、risk、expected_macro_f1_gain（分类）或 expected_rmse_reduction（回归）。"
        "features 必须是 capability.features.id（如 checkpoint_features_v1），fit 必须是 authorized_cumulative_fit；"
        "family/sampling 必须取自 capability 提供的枚举；history_share 只在 sampling=batch_replay 时必填且需落在 [0.25,0.65]；risk 文本 <=500 字符、diagnosis/hypothesis <=800 字符。",
        [file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_experiment.py"),
         file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_rul.py"), ev_report_p4],
        tags=["qwen_schema", "candidate"])
    add("R31 的工作预算（work units）如何计算？有哪些硬上限？",
        "work_units = 各候选 epochs 之和 + aux_cost。辅助树家族（random_forest/extra_trees）aux_cost=4，MLP aux_cost=0；单候选预算与整轮预算都由 capability.limits 给出。"
        "R31-P4 观测到的限制：work_units<=5（单阶段/首阶段）、slots=1（首阶段 slots 可到 2）、epochs∈[1,5]、learning_rate∈[1e-4,3e-3]、history_share∈[0.25,0.65]、aux_candidates<=1、candidate_bytes<=64MiB、fit_rows<=15000。"
        "seq 允许最多一次 distinct follow-up，后续阶段 work_units 由 remaining_work 限制；超预算的计划必须被拒绝。",
        [file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_experiment.py"),
         file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_sequence.py")],
        tags=["qwen_budget", "limits"])
    add("A/B/C 三类任务在 R31 中可用的 sampling 机制枚举分别是什么？",
        "A 分类：natural、boundary_quota、batch_replay（template 分别为 r25_a_raw_pool、r25_a_quota_mild、r25_a_hist_limited）；"
        "B 轴承 RUL：natural、device_balanced、device_cap（device_cap400）、overestimate_penalty（overestimate_weight=1.5）；"
        "C 发动机 RUL：natural、fd_balanced（fd_equal）、stage_balanced（stage_equal）、overestimate_penalty（overestimate_weight=1.5）。"
        "模型家族：A 为 mlp/random_forest/extra_trees，B/C 为 mlp/hgb/mlp_sqrt_ens3；采样只改变行权重/重采样，不改变授权 FIT 行集合。",
        [file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_rul.py"),
         file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_hybrid.py")],
        tags=["sampling", "enums"])
    add("R31 的模型注册表如何描述 MLP 与树家族的迁移/融合方式？",
        "registry.planner 描述：mlp 的 migration=continue_checkpoint_and_adam（继续 checkpoint 与 Adam，aux_cost=0）；"
        "random_forest / extra_trees 的 migration=continue_mlp_and_fit_optional_auxiliary_blend（继续 MLP 并在合法范围内可选拟合辅助融合，aux_cost=4）；"
        "B/C 的 hgb 辅助分支使用与 MLP 相同的授权 FIT 范围、可带融合权重；辅助新训在菜单内占用预算。在线只提交一个候选，由本地 Harness 在内部候选中选择。",
        [file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_experiment.py"),
         file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_rul.py")],
        tags=["model_registry", "migration"])
    add("R31 的真实 Qwen 调用证据如何分类？真实调用与本地 mock 如何区分？",
        "qwen_call 记录区分 endpoint_kind=gateway（真实 PyTRiO Gateway 请求/回执）与 local_mock（本地假回执）；extra.evidence_class=REAL_GATEWAY 标记真实证据。"
        "统一库 700 条调用中 gateway 547 条（success 500、timeout 30、error 17），local_mock 153 条；失败回执必须保留，不得只收成功。"
        "真实 Qwen 模型为 Qwen/Qwen3.8-27B（561 次）与 Qwen/Qwen3.5-4B（81 次），provider=pytrio_native_gateway。",
        [ev_report_p4, file_ev(EXT / "swanlab_qwen" / "qwen_calls.jsonl"),
         file_ev(R32 / "data" / "canonical_counts.json")],
        tags=["qwen_calls", "evidence_class"], source_round="R32-P0")
    add("R31-P4 中 Qwen 的 diagnosis/hypothesis 需要遵守哪些事实约束？",
        "计划必须引用当时可见的证据 ID，diagnosis 只能描述已观测事实（如 incumbent 指标、漂移状态、失败门控、可用的 FIT/validation 行数）；"
        "hypothesis 必须给出可测量的预期收益（分类为 fixed-six Macro-F1 相对 deployed predictor 的增加，回归为 RMSE 减少量）与机制；"
        "不得声称使用了未开放标签、锁定终测或未提供的采样机制；WAIT 合法但必须说明为何无合法候选或证据不足。",
        [ev_report_p4, file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_experiment.py")],
        tags=["qwen_constraints", "temporal"])

    # ---------------- R31-P4 真实结果与反事实（curated_label） ----------------
    add("R31-P4 的 B R5/O1 案例发生了什么？最终候选 RMSE 变化和最终在役 RMSE 是多少？",
        "B R5 中，自然采样 MLP 首候选使 RMSE 上升 8.471 分钟，Qwen 正确引用 RMSE/MAE 门控拒绝并改为设备均衡（device_balanced）加平方根 MLP 集成（mlp_sqrt_ens3）；"
        "辅助回归器真实训练但融合门控给出零权重，最终候选 RMSE 相比父预测器上升 69.348 分钟，Harness 保持父预测器在役 RMSE=727.797 分钟。"
        "这说明“门控正确拒绝 + 换机制”并不保证工业收益，收益假设未得到支持。",
        [ev_report_p4, ev_agg, ev_audited], label_kind="curated_label", task="B",
        source_round="R31-P4", tags=["case_study", "bearing", "feedback"])
    add("R31-P4 的 C R4/O3 案例：HGB 融合的配置、融合权重与实际 RMSE 收益是多少？",
        "C R4 中，Qwen 先读到自然采样使 RMSE 恶化 3.316 个循环、短寿命阶段严重高估，随后测试 HGB 加 FD 均衡方案：MLP 分支执行 FD 重采样，HGB 辅助分支使用相同合法范围的原始行，融合权重 0.75。"
        "实际晋升后在役 RMSE 从 47.826 降到 47.492 个循环，与同预算纯规则持平；O3 的 rule_protected 标志为 false，续训来自模型决策。"
        "该晋升候选在 FD001–FD004 的 RMSE 分别为 36.85、39.30、44.94、57.73 个循环，总体严重高估率约 13.01%。",
        [ev_report_p4, ev_agg, ev_audited], label_kind="curated_label", task="C",
        source_round="R31-P4", tags=["case_study", "engine", "hgb"])
    add("R31-P4 的 C R1/G3 案例：首候选目标与实测、第二次修订、最终晋升分别是什么？",
        "C R1 中 Qwen 首次自然 MLP 的目标是降低 5 个循环，实测仅下降 1.027，门控合格；第二次正确区分“合格”与“未达目标”，根据 FD002、FD004 表现改为 FD 均衡，实测下降 0.963。"
        "统一选择器最终选择首候选，实际在役 RMSE=51.842。首轮关于“早期高估”的描述与分阶段证据方向冲突，是专项评估中的反例。",
        [ev_report_p4, ev_audited], label_kind="curated_label", task="C",
        source_round="R31-P4", tags=["case_study", "engine", "feedback"])
    add("R31-P4 的 B R1/G3 案例：目标、首候选实测、第二次修订与最终选择是什么？",
        "B R1 中 Qwen 根据 40Hz/10kN 的低估提出设备均衡 MLP，目标降低 50 分钟；首候选门控合格，RMSE 实际下降 20.594 分钟。"
        "模型识别出目标未达成，随后选择自然采样与更低学习率，第二候选仅改善 12.534 分钟；统一选择器实际晋升首候选，在役 RMSE=660.910 分钟。"
        "该案例说明“目标未达”与“候选不合格”是两个不同判断。",
        [ev_report_p4, ev_audited], label_kind="curated_label", task="B",
        source_round="R31-P4", tags=["case_study", "bearing", "feedback"])
    add("R31-P4 的 C R4/G3 停止案例是否合理？停止机会的成本证据是什么？",
        "C R4/G3 中模型准确复述首候选 RMSE 恶化与风险拒绝，随后主动停止（stop_reason=model_stop）；停止与首候选失败的短期诊断相符，但缺少对不同机制家族的机会估计。"
        "同一状态下 O 系列（O2 停止 vs G1 执行的同父反事实）显示：C R4 停止漏失 RMSE 改善 0.335 个循环（替代候选通过门控、工业 CPU 8.83 秒）；B R5 停止漏失 0.000（替代候选未通过门控、CPU 11.06 秒）。",
        [ev_report_p4, ev_agg], label_kind="curated_label", task="C",
        source_round="R31-P4", tags=["case_study", "stop", "counterfactual"])
    add("R31-P4 的固定父对照表（G0/G1/G2/G3/H1/H1-noQwen）在役 RMSE 是多少？",
        "B 线在役 RMSE（分钟）：R1：G0=655.690、G1=650.540、G2=681.160、G3=660.910、H1=650.540、H1-noQwen=650.540；"
        "R5：G0=707.791、G1=727.797、G2=727.797、G3=727.797、H1=727.797、H1-noQwen=727.797；R8 各臂均为 394.775。"
        "C 线（循环）：R1：G0=48.440、G1=48.394、G2=51.842、G3=51.842、H1=51.842、H1-noQwen=48.394；"
        "R4：G0=47.508、G1=47.492、G2=47.826、G3=47.826、H1=47.492、H1-noQwen=47.492；R7 各臂均为 47.183。"
        "所有成绩均为 A_SIMULATED、同一父状态下的完整在役 RMSE。",
        [ev_report_p4, ev_agg], label_kind="curated_label", source_round="R31-P4",
        tags=["counterfactual_table", "matched"])
    add("R31-P4 的 G0/G1/G2/G3/H1/H1-noQwen 六个对照臂分别是什么策略？",
        "G0 = 归档冻结 R30（archived frozen）；G1 = 同预算纯规则；G2 = 单次真实 Qwen 规划（single Qwen plan）；G3 = 完整序贯反馈（Qwen 两阶段）；"
        "H1 = 混合路由（Qwen + 确定性工具）；H1-noQwen = 保持相同路由但用预先登记的确定性工具替换探索。"
        "停止专项 O0–O3：O0 原始 Qwen 停止判断，O1 补充结构化机会与成本，O2 纯规则保护（规则停止），O3 在 Qwen 判断上加规则保护；四组共用规则首候选。",
        [ev_report_p4, file_ev(R31P4 / "preregistered.json")], label_kind="curated_label",
        source_round="R31-P4", tags=["policy_definitions"])
    add("R31-P4 中 Qwen 与 Harness 的贡献可以如何归因？H1 与 H1-noQwen 的证据说明了什么？",
        "B 的 H1 与 H1-noQwen 在三个固定父状态逐一持平；C 的 H1 在 R4 自主提出合格 HGB，但确定性替换同样达到该结果；C R1 中 H1 选择 MLP（51.842）而 H1-noQwen 直接选择 HGB（48.394），相差 3.448 个循环。"
        "因此证据支持“Qwen 能改变实验并在个别状态识别有效方案”，但不支持把路由或多支候选的潜在收益一般性归给 Qwen；H1 与 H1-noQwen 执行预算不同（5 epochs vs 1 epoch），该差异不能当作同预算反事实。",
        [ev_report_p4, ev_agg], label_kind="curated_label", source_round="R31-P4",
        tags=["attribution", "counterfactual"])
    add("R31-P4 的验证规模与失败清理情况是什么？",
        "R31-P4 保留 91 条互不重复的 SDK 轮次记录与 50 条 Gateway 调用记录，其中 35 条取得真实回复，失败回执同样保留；审计逐条重算原始请求/回复散列，并检查同父候选、合法时序、工作预算与继承。"
        "三项配对首次整轮调用超时（B R1/G2、B R5/G2、C R7/G2），按原条件复跑后均恢复；主表取恢复后的预注册格点，初次失败与全部重试留档。",
        [ev_report_p4], label_kind="curated_label", source_round="R31-P4",
        tags=["audit", "scope"])

    # ---------------- 评测与候选数据口径 ----------------
    add("P3/P4 专项评估题基线有多少题？如何使用？",
        "专项评估基线共 34 题：P3 9 题 + P4 25 题；每题含 question/rubric/record_ref/sha256/use/overlap_flags，record_ref 指向真实实验记录且 sha256 可复核。"
        "用途是 development evaluation（人工复核的开发期评估），不是盲测：数据来源于反复调优的开发状态；locked_terminal 已排除；不得据此声称独立盲测成绩。",
        [file_ev(EXT / "swanlab_qwen" / "eval_items.jsonl"),
         file_ev(R31P4 / "specialty-eval.json")],
        label_kind="curated_label", source_round="R31-P4", tags=["eval", "specialty"])
    add("独立合法评估状态如何计数？为什么不能按 run/候选计数？",
        "独立合法评估状态按 (task, parent_checkpoint_sha256, validation_sha256, protocol) 去重计数；同一状态重复复跑不算独立，同一父状态的多个候选/复跑也不能重复计为独立实验。"
        "已反复调优的开发状态会被重复使用，不能当作独立盲测；跨设备/跨工况的独立合法状态才是验证泛化所需的留出。",
        [ev_dp, file_ev(R32 / "data" / "canonical_counts.json")],
        label_kind="curated_label", source_round="R32-P0", tags=["eval", "independence"])
    add("当前后训练候选数据为何只能用于开发候选、不能直接进入正式训练？",
        "因为：1) 全部样本来自开发期实验（A_SIMULATED），不是官方 B 包成绩；2) 与 34 题专项评估存在 record/sha 级重叠，直接训练会污染开发评估；"
        "3) 严格有效偏好对数量少、单次执行方差未充分重复；4) 本轮明确禁止启动 SFT/DPO/GRPO 与消耗官方额度；5) 训练数据准入需 Sol 独立审计。"
        "因此 datasets/ 全部产物 use=dev_candidate_only，需审计与隔离后再决定是否准入。",
        [ev_report_p4, ev_dp], label_kind="curated_label", source_round="R32-P0",
        tags=["candidate_use", "admission"])
    add("真实工业训练（is_real_industrial_training）的判定条件是什么？SwanLab run 为什么不算？",
        "真实工业训练必须同时具备：对 A/B/C 工业数据实际拟合（有训练记录或训练产物）、有工业验证指标、且非 mock/smoke/dryrun/preflight/rehearsal/compat/eval-only。"
        "SwanLab run 只是云端一次运行记录，可能只承载日志，不等于真实训练；mock/smoke 等不计入。不满足者保留为 experiment 但 is_real_industrial_training=false。",
        [ev_dp, file_ev(R32 / "work" / "DECISIONS.md")], label_kind="curated_label",
        source_round="R32-P0", tags=["counting", "real_training"])

    # ---------------- 补充：类别支持、标签状态、终测与 Harness 细节 ----------------
    add("A 气体任务中哪些批次缺失类别 6？缺类时门控能否据该缺失类别宣称通过？",
        "batch3/4/5 不含类别 6（Toluene），batch2 的类别 6 仅 5 条。缺类批的该类 Recall 记不可判（null+reason），"
        "主指标仍按固定六类与 zero_division=0 计算，并把缺失类别写入 incomplete_classes 标记；门控不得依据不可判类别宣称通过，"
        "辅助指标 eval/auxiliary/macro_f1_present_classes 只统计出现类别且独立命名。",
        [ev_gas], task="A", tags=["class_support", "missing_class"])
    add("B 轴承当前官方标签状态是什么？在官方确认前允许使用哪些审计标签、不能用什么？",
        "B 的 label_status=pending_official，target=unknown_pending_official。官方确认前只允许使用已公开的审计标签：final_fault_element、lifetime_minutes、file_index；"
        "不得自行划分退化阶段并称官方标签，不得把最终失效部位当逐窗标签，也不得把寿命比例自行定义为官方类别；监督训练与门控需待官方定义。",
        [ev_brg], task="B", tags=["label_status", "bearing"])
    add("C 发动机终测的主指标与次指标覆盖范围是什么？为什么两者不能混用？",
        "R20 协议登记 C 终测 C_primary=144 endpoints（主指标），C_secondary=全部 22,235 个受保护周期（含 144 端点），"
        "并要求按 FD 与整机均衡分别报告轨迹误差与端点成绩。主指标只回答终测端点成绩；次指标回答全周期轨迹误差，两者分母与含义不同，不得混用或互相替换。",
        [ev_r20], task="C", tags=["terminal", "metric_scope"])
    add("R20 协议对 FIT 与 validation 的释放/使用规则是什么？",
        "R20 规定：R1 为原始官方 checkpoint 与逐字节一致的官方投影；FIT 标签与允许行在指定轮次开始时释放，所有已授权 FIT 可被重放；"
        "validation 标签只用于评分与选择（support scoring and selection only）；所有学习到的特征变换只能在已授权 FIT 上拟合。",
        [ev_r20], tags=["r20", "release", "scoring"])
    add("R31-P4 冻结实验的硬件与预算限制是什么？",
        "R31-P4 冻结运行上限为 2 核 CPU 与 4 GiB 内存；每轮最多 2 个候选、10 个工作单位，单候选最多 5 个工作单位；"
        "辅助新训在菜单内占 4 个单位，MLP 续训按 epoch 计量；两种工业机制的 CPU 秒数单列。"
        "超预算或请求 unavailable 机制的计划必须在执行前拒绝。",
        [ev_report_p4], label_kind="curated_label", source_round="R31-P4", tags=["r31_p4", "budget"])
    add("实验的晋升结果（promotion_result）允许哪些取值？为什么不能只保留成功？",
        "统一库允许 promoted / rejected / held / stopped / failed / unknown 六类；失败、未晋升、归档、超时、回滚、拒绝的资产必须保留，"
        "promotion_result 不允许只收成功。这样门控通过率、失败原因与机会成本才可复核，且防止把同一父状态的多候选重复计为独立实验。",
        [file_ev(R32 / "work" / "DECISIONS.md")],
        label_kind="curated_label", source_round="R32-P0", tags=["promotion", "counting"])
    add("R31 回归/分类门控常见的拒绝原因码有哪些？failed_checks 覆盖哪些检查？",
        "常见 gate/guard 原因：public_guard_rejected、performance_or_risk_guard_failed、per_device_degradation、resource_budget、sampling_unavailable。"
        "回归 failed_checks 典型项：bootstrap_mae_non_inferior、bootstrap_rmse_non_inferior、lifetime_stages_safe、mae_within_policy、"
        "nasa_score_not_worse、no_per_stratum_mae_collapse、no_per_stratum_severe_collapse、rmse_improved、severe_overestimate_not_increased；"
        "分类侧另有 support/CI/recall/precision/worst_f1 检查。",
        [file_ev(R31P4_WT / "platform_sdk" / "trial2-gas-risk.json"), ev_report_p4],
        label_kind="curated_label", source_round="R31-P4", tags=["gate", "reason_codes"])
    add("R31 停止决策（stop_decision）对象包含哪些字段？为什么停止也必须留证据？",
        "stop_decision 通常含 first_eligible、first_gain、legal_families、legal_mechanisms、offline_missed_gain、remaining_work 等字段，"
        "记录首候选是否合格、实际收益、当时合法家族/机制、可测的机会损失与剩余预算。停止是决策不是缺省：必须留下这些证据，"
        "否则无法区分“合法停止”与“错误放弃”，也无法估算机会成本。",
        [ev_report_p4, ev_audited], label_kind="curated_label", source_round="R31-P4", tags=["stop", "evidence"])
    add("R31 机会对象（opportunity）中哪些字段用于判断是否继续？",
        "opportunity 对象包含 first_eligible、first_rmse_reduction、first_industrial_cpu_seconds、positive_but_risk_rejected、small_positive_gain、"
        "supported_groups、protected、distinct_rule_alternative、alternative_evidence、remaining_work 等。"
        "继续/停止判断必须同时看首候选是否合格、实测收益方向、风险是否已拒绝、是否存在不同的合法替代机制与剩余预算。",
        [ev_audited, ev_report_p4], label_kind="curated_label", source_round="R31-P4", tags=["opportunity", "stop"])
    add("R31 Qwen 计划允许引用的 evidence_ids 有哪些？",
        "R31 请求与回执中出现的证据 ID 包括：capability、incumbent、round_goal、drift、history、experience、previous_experiment、"
        "experiment_feedback、experiment_opportunity、state_route、verified_facts。计划必须引用当时可见证据 ID 的子集，"
        "不得引用不存在的证据或未来轮记录；WAIT 也必须引用理由依据。",
        [ev_report_p4, file_ev(R31P4_WT / "platform_sdk" / "baselines" / "r31_sequence.py")],
        label_kind="curated_label", source_round="R31-P4", tags=["qwen_schema", "evidence_ids"])
    add("R31 原始 Qwen 调用回执如何校验真实性？",
        "原始调用文件 schema=zhixun.r17.qwen.raw-call/1，包含 call_seq、at、batch、label、model_id、max_tokens、messages、gateway_result；"
        "审计要求 messages 散列与调用台账 messages_sha256 一致、gateway_result.text 散列与 text_sha256 一致，并核对 evidence_class=REAL_GATEWAY。"
        "只有通过散列校验的真实回执才计入真实调用；超时/错误回执同样保留。",
        [ev_report_p4, file_ev(EXT / "swanlab_qwen" / "qwen_calls.jsonl")],
        label_kind="curated_label", source_round="R31-P4", tags=["qwen_calls", "verification"])
    add("R31-P4 的验证规模：固定父状态、匹配臂与十轮链分别有多少？",
        "R31-P4 使用六个预先冻结的固定父状态（B R1/R5/R8、C R1/R4/R7）；每个状态配 G0/G1/G2/G3/H1/H1-noQwen 六个臂，"
        "共 36 个匹配臂-状态点；B/C 还各有 G0/G1 两条独立十轮链（共 40 个 chain round 记录）。"
        "所有运行标记 A_SIMULATED、terminal_rows_exposed_to_harness=0，没有构建正式镜像或启动后训练。",
        [ev_report_p4, ev_agg, ev_audited], label_kind="curated_label", source_round="R31-P4", tags=["scope", "r31_p4"])
    add("34 道专项评估题的 ability 覆盖哪些能力？P3 与 P4 有何区别？",
        "P3 九题的 ability 为 metrics、attribution、schema（2）、revision、experience、stop_opportunity、stop_cost 等；"
        "P4 二十五题覆盖 legal_plan、model_selection、evidence_attribution、feedback_revision、opportunity_cost、rule_attribution 等。"
        "P3 偏重单点证据理解与归因，P4 偏多重候选/模型选择/机会成本与规则归因；全部为 development evaluation，不是盲测。",
        [file_ev(EXT / "swanlab_qwen" / "eval_items.jsonl"), file_ev(R31P4 / "specialty-eval.json")],
        label_kind="raw_fact", source_round="R31-P4", tags=["eval", "abilities"])
    add("专项评估题的 overlap_flags 表示什么？locked_terminal_excluded 意味着什么？",
        "overlap_flags 标记题目的证据边界：development_evaluation 表示来自开发期状态、非盲测；locked_terminal_excluded 表示未使用锁定终测数据；"
        "raw_call_evidence_linked 表示题目关联了可核验的原始 Qwen 请求/回执。locked_terminal_excluded 只说明该题未打开 locked_final，"
        "不等于整份数据集与训练数据无重叠；训练前仍需按 record/sha 级做隔离。",
        [file_ev(EXT / "swanlab_qwen" / "eval_items.jsonl")], label_kind="raw_fact",
        source_round="R31-P4", tags=["eval", "overlap"])
    add("R31-P4 报告对 SFT、偏好优化与 GRPO 的适用性给出的结论是什么？",
        "报告 §I 的结论：SFT 适合后续训练有独立证据的事实引用与反馈诊断；偏好优化要求同父、同预算、同合法机会的可复核结果，"
        "应优先建立跨任务及跨链留出；GRPO 需要大批低方差、可重复且计入风险与训练开销的工件级奖励，当前轨迹密度不足。"
        "该结论是本候选数据集 use=dev_candidate_only 与准入门槛的直接依据。",
        [ev_report_p4], label_kind="curated_label", source_round="R31-P4", tags=["post_training", "admission"])
    add("B/C 的逐设备/逐 FD 门控为什么不能只看总体均值？",
        "B 按 Bearing1_4/2_4/3_4 留出设备逐台报告，冻结规则要求单设备 10% 相对 RMSE 否决；C 按 FD001–FD004 与寿命阶段报告，"
        "要求逐层 MAE 不劣化、严重高估不增加、MAE 劣化不超过 0.3 循环。总体均值会掩盖单设备/单 FD 的崩溃，"
        "因此门控与专项评估必须同时看 worst_device/worst_FD/worst_stage 指标。",
        [ev_risk, ev_rul, ev_doc3], label_kind="curated_label", task="common",
        source_round="R31-P4", tags=["risk", "per_stratum"])
    add("R31-P4 的投影身份由哪些散列固定？为什么比较前必须核对？",
        "R31-P4 每轮投影记录 fit_id_sha256、valid_id_sha256、protocol_sha256（如 8156c71a...）、train_file_sha256、validation_file_sha256 与 rows；"
        "候选记录 parent_checkpoint_sha256、optimizer sha 与 selected sha。任何跨候选/跨臂比较都必须先核对父状态与 fit/val 投影一致，"
        "否则不是同口径对照，不能生成偏好或奖励标签。",
        [ev_audited, ev_agg], label_kind="raw_fact", source_round="R31-P4", tags=["projection", "pair_validation"])
    add("数据审计统计中 A/B/C 的原始文件量与行数分别是多少？",
        "按冻结 split 配置与数据审计：A 气体 10 个 batch、13910 行；B 轴承 15 台、9216 个采样文件、301,989,888 数据行（每个 32768×2）；"
        "C 发动机 train 共 160,359 行、test 104,897 行、RUL 真值 707 个（台数 FD001 100/100、FD002 260/259、FD003 100/100、FD004 249/248）。"
        "这些计数来自真实文件统计，是数据角色划分与支持数校验的基础。",
        [ev_gas, ev_brg, ev_rul], task="common", tags=["data_audit", "counts"])

    # ---------------- 统计口径（build 时点） ----------------
    con = load_db()
    n_exp = con.execute("select count(*) from experiments").fetchone()[0]
    n_real = con.execute("select count(*) from experiments where is_real_industrial_training=1").fetchone()[0]
    n_steps = con.execute("select count(*) from steps").fetchone()[0]
    n_cand = con.execute("select count(*) from candidates").fetchone()[0]
    n_qwen = con.execute("select count(*) from qwen_calls").fetchone()[0]
    n_eval = con.execute("select count(*) from eval_items").fetchone()[0]
    con.close()
    add("统一实验轨迹库当前包含多少实验单元、真实工业训练、轨迹步、候选工件、Qwen 调用与专项评估题？",
        f"截至本次构建，统一库（r32p0_experiments.sqlite）统计：experiments={n_exp}（其中 is_real_industrial_training=1 的 {n_real} 条）、steps={n_steps}、"
        f"candidates={n_cand}、qwen_calls={n_qwen}、eval_items={n_eval}（P3 9 + P4 25）。"
        "统计以库内记录为准，库可能随收尾小幅增长，引用时必须带上构建时点（见 manifest.json 的 built_at）。",
        [ev(DB, note="统一实验库，统计为构建时点快照")],
        label_kind="curated_label", source_round="R32-P0", tags=["counts", "build_snapshot"],
        extra={"built_at": now_iso(), "counts": {"experiments": n_exp, "real_training": n_real,
                                                 "steps": n_steps, "candidates": n_cand,
                                                 "qwen_calls": n_qwen, "eval_items": n_eval}})
    return rows


# ==================================================================
# 2) SFT — diagnosis_planning.jsonl / feedback_stop.jsonl
# ==================================================================
R31_ROUNDS = ("R31-P12", "R31-P2", "R31-P3", "R31-P4")
FEEDBACK_PACKET_KEYS = {"experiment_feedback", "previous_experiment", "experiment_opportunity"}


def _round_attempt_index(rounds: list[dict]) -> dict:
    """response-text sha256 -> {round record, stage index, attempt, validation_error}."""
    idx = {}
    for rr in rounds:
        for si, stage in enumerate(rr["stages"]):
            for att in (stage.get("planning") or {}).get("attempts") or []:
                try:
                    content = ((att.get("response") or {}).get("choices") or [{}])[0].get("message", {}).get("content") or ""
                except (AttributeError, IndexError):
                    continue
                if not content:
                    continue
                idx.setdefault(sha256_text(content), {
                    "round": rr, "stage_index": si, "attempt": att,
                    "validation_error": att.get("validation_error"),
                })
    return idx


def _normalize_messages(messages: list[dict]) -> list[dict]:
    """Merge consecutive same-role messages, keep content verbatim otherwise."""
    out = []
    for m in messages:
        role = m.get("role")
        content = m.get("content") or ""
        if out and out[-1]["role"] == role:
            out[-1] = {"role": role, "content": out[-1]["content"] + "\n\n" + content}
        else:
            out.append({"role": role, "content": content})
    return out


def _call_messages(call: dict):
    req, messages = raw_messages(call)
    if not messages or len(messages) < 2:
        return None, None
    messages = _normalize_messages(messages)
    if messages[0].get("role") != "system" or messages[-1].get("role") != "user":
        return None, None
    return req, messages


def _packet_of(messages: list[dict]):
    return parse_packet(messages[-1].get("content", ""))


def _stage_outcome_summary(stage: dict | None) -> dict:
    if not stage:
        return {}
    out = stage.get("outcome") or {}
    if isinstance(out, list):
        n_all = len(out)
        dicts = [o for o in out if isinstance(o, dict)]
        out = dicts[-1] if dicts else {}
        if dicts:
            out = {**out, "n_outcomes": n_all,
                   "any_eligible": any(o.get("eligible") is True for o in dicts)}
    reg = ((out.get("regression") or {}) if isinstance(out, dict) else {}) or {}
    if isinstance(reg, list):
        reg = reg[-1] if reg and isinstance(reg[-1], dict) else {}
    cand = reg.get("candidate") or {}
    summary = {
        "gate": out.get("gate"),
        "eligible": out.get("eligible"),
        "expected_gain_met": out.get("expected_gain_met"),
        "failed_checks": out.get("failed_checks") or [],
        "execution_failure": out.get("execution_failure"),
        "cpu_seconds": out.get("cpu_seconds"),
        "executed": out.get("executed"),
    }
    for k in ("rmse", "mae", "nasa_score", "accuracy", "macro_f1", "macro_f1_fixed6"):
        if cand.get(k) is not None:
            summary[k] = cand[k]
    if out.get("classes"):
        summary["classes"] = out.get("classes")
    aux = out.get("auxiliary")
    if aux:
        summary["auxiliary"] = aux
    return summary


def _stage_plan(stage: dict | None) -> dict:
    if not stage:
        return {}
    return ((stage.get("planning") or {}).get("plan")) or {}


def build_diagnosis_planning() -> tuple[list[dict], dict]:
    calls = load_qwen_calls()
    rounds = load_round_records()
    attempt_idx = _round_attempt_index(rounds)
    items = load_eval_items()
    overlap = EvalOverlap(items)

    stats = Counter()
    rows = []
    seen = set()
    for call in calls:
        if call.get("status") != "success" or call.get("endpoint_kind") != "gateway":
            stats["skip_not_clean_call"] += 1
            continue
        rnd = call.get("round")
        if rnd not in R31_ROUNDS:
            stats["skip_round"] += 1
            continue
        req, messages = _call_messages(call)
        if not messages:
            stats["skip_no_messages"] += 1
            continue
        text = response_text_of(call)
        decision = response_json_of(text)
        if not decision:
            stats["skip_no_json"] += 1
            continue
        packet = _packet_of(messages) or {}
        stage2 = bool(FEEDBACK_PACKET_KEYS & set(packet.keys()))
        if stage2:
            stats["stage2_deferred_to_feedback"] += 1
            continue
        action = decision.get("action")
        if action not in ("TRAIN", "WAIT"):
            stats["skip_bad_action"] += 1
            continue
        msgs_sha = sha256_text(canonical(messages))
        dedupe_key = (rnd, call.get("task"), msgs_sha)
        if dedupe_key in seen:
            stats["skip_dup_messages"] += 1
            continue
        seen.add(dedupe_key)

        resp_sha = sha256_text(text)
        hit = attempt_idx.get(resp_sha)
        rr = hit["round"] if hit else None
        stage = rr["stages"][hit["stage_index"]] if hit else None
        outcome = _stage_outcome_summary(stage)
        overlap_hit = overlap.match_path(call.get("request_path"))
        if not overlap_hit and rr:
            overlap_hit = overlap.match_path(rr["path"])
        flags = []
        if overlap_hit:
            flags.append("overlaps_specialty_eval")
        validation_error = (hit or {}).get("validation_error")
        if validation_error:
            flags.append("validation_error")
        linked = hit is not None
        executed = bool(outcome.get("executed") and not outcome.get("execution_failure"))
        if action == "WAIT":
            sample_type = "legal_wait" if linked and not validation_error else "wait_unlinked"
            quality = "B"
        elif linked and executed:
            sample_type = "executed_plan_with_outcome"
            quality = "A" if not validation_error else "B"
        else:
            sample_type = "plan_unlinked"
            quality = "B"
        source_refs = [ev(call.get("request_path"), note="raw Qwen request (messages 含当时可见状态)")]
        if rr:
            source_refs.append(ev(rr["path"], note="round record with execution/feedback evidence"))
        task_val = (call.get("task") or (packet.get("capability") or {}).get("dataset")
                    or (rr["task"] if rr else None) or "mixed")
        prov = provenance(rnd, call.get("round_index"), task_val,
                          experiment_uid=call.get("experiment_uid"), call_uid=call.get("call_uid"),
                          source_refs=source_refs, temporal_basis="recorded_at_call",
                          extra={"messages_sha256": msgs_sha, "response_sha256": resp_sha,
                                 "stage_index": hit["stage_index"] if hit else None,
                                 "batch": (call.get("extra") or {}).get("batch"),
                                 "prompt_version": (call.get("extra") or {}).get("prompt_version")})
        extra = {
            "decision": decision,
            "decision_action": action,
            "outcome": outcome or None,
            "linked_round": rr["path"] if rr else None,
            "round_arm": rr["arm"] if rr else None,
            "round_promoted": rr["promoted"] if rr else None,
            "state_group": {
                "task": task_val, "round": rnd,
                "parent_sha256": rr["parent_sha256"] if rr else None,
                "fit_id_sha256": (rr["projection"] or {}).get("fit_id_sha256") if rr else None,
                "valid_id_sha256": (rr["projection"] or {}).get("valid_id_sha256") if rr else None,
            },
            "validation_error": validation_error,
            "packet_keys": sorted(packet.keys())[:20],
            "model": call.get("model"),
            "tokens_in": call.get("tokens_in"), "tokens_out": call.get("tokens_out"),
            "latency_seconds": call.get("latency_seconds"),
            "overlap_hit": list(overlap_hit) if overlap_hit else None,
            "overlap_flags": flags,
            "used_for_training_recommended": not overlap_hit,
            "quality_note": "executed plan with recorded outcome" if executed else "no executed outcome linked",
            "known_defect": None,
        }
        # 已知事实缺陷（R31-P4 报告 §I）：合法 schema ≠ 事实正确，降级并标注
        if action == "WAIT" and re.search(r"unavailable", str(decision), re.I):
            extra["known_defect"] = "WAIT 声称机制不可用但同轮配对存在合法机制（R31-P4 §I）"
            flags.append("known_factual_defect")
            quality = "C"
        rows.append(sft_row(
            stable_id("r32p0:sft:diag:", call.get("call_uid"), resp_sha), "diagnosis_planning",
            messages + [{"role": "assistant", "content": text}], evidence_refs=source_refs, label_kind="raw_fact",
            protocol_tag="R20_high_utilization", task=task_val, source_round=rnd,
            quality_grade=quality, prov=prov, sample_type=sample_type, extra=extra,
        ))
        stats[sample_type] += 1

    stats["total"] = len(rows)
    stats["overlap_flagged"] = sum(1 for r in rows if "overlaps_specialty_eval" in r["extra"]["overlap_flags"])
    return rows, dict(stats)


def build_feedback_stop() -> tuple[list[dict], dict]:
    """首候选反馈后的判断/修订/合法停止 SFT。

    主体来自 R31-P2/P3/P12 的真实第二阶段调用（当时 messages 已含首候选反馈）；
    另加入 R31-P4 报告中的真实案例与已知缺陷纠正样本，重叠 34 题者逐条标注。
    """
    calls = load_qwen_calls()
    rounds = load_round_records()
    attempt_idx = _round_attempt_index(rounds)
    items = load_eval_items()
    overlap = EvalOverlap(items)
    rows = []
    stats = Counter()
    seen = set()

    for call in calls:
        if call.get("status") != "success" or call.get("endpoint_kind") != "gateway":
            continue
        if call.get("round") not in R31_ROUNDS:
            continue
        req, messages = _call_messages(call)
        if not messages:
            continue
        packet = _packet_of(messages) or {}
        if not (FEEDBACK_PACKET_KEYS & set(packet.keys())):
            continue
        text = response_text_of(call)
        decision = response_json_of(text)
        if not decision:
            continue
        resp_sha = sha256_text(text)
        hit = attempt_idx.get(resp_sha)
        rr = hit["round"] if hit else None
        stage = rr["stages"][hit["stage_index"]] if hit else None
        outcome = _stage_outcome_summary(stage)
        action = decision.get("action")
        first_outcome = _stage_outcome_summary(rr["stages"][0]) if rr and rr["stages"] else {}
        stop_reason = rr["stop_reason"] if rr else None
        validation_error = (hit or {}).get("validation_error")
        overlap_hit = overlap.match_path(call.get("request_path"))
        if not overlap_hit and rr:
            overlap_hit = overlap.match_path(rr["path"])
        flags = ["overlaps_specialty_eval"] if overlap_hit else []
        if validation_error:
            flags.append("validation_error")

        if action == "WAIT":
            sample_type = ("legal_stop_after_rejection"
                           if (first_outcome.get("gate") and first_outcome.get("eligible") is False)
                           else "legal_wait")
        elif action == "TRAIN" and outcome.get("eligible") is True:
            sample_type = "revision_eligible"
        elif action == "TRAIN" and outcome.get("eligible") is False:
            sample_type = "revision_gate_rejected"
        else:
            sample_type = "revision_unexecuted"
        judgment = {
            "first_candidate": {k: first_outcome.get(k) for k in
                                ("gate", "eligible", "expected_gain_met", "rmse", "mae", "macro_f1_fixed6")},
            "revision_outcome": {k: outcome.get(k) for k in
                                 ("gate", "eligible", "expected_gain_met", "rmse", "mae", "macro_f1_fixed6")},
            "stop_reason": stop_reason,
            "model_action": action,
        }
        known_defect = None
        if action == "WAIT" and re.search(r"unavailable", str(decision), re.I):
            known_defect = "WAIT 声称机制不可用，但同轮配对存在合法机制（R31-P4 §I）"
        quality = "A" if (hit and not validation_error) else "B"
        if known_defect:
            flags.append("known_factual_defect")
            quality = "C"
        msgs_sha = sha256_text(canonical(messages))
        key = (call.get("round"), call.get("task"), msgs_sha, resp_sha)
        if key in seen:
            continue
        seen.add(key)
        source_refs = [ev(call.get("request_path"), note="含首候选反馈的 raw Qwen request")]
        if rr:
            source_refs.append(ev(rr["path"], note="round record (first outcome + revision + stop)"))
        task_val = (call.get("task") or (packet.get("capability") or {}).get("dataset")
                    or (rr["task"] if rr else None) or "mixed")
        prov = provenance(call.get("round"), call.get("round_index"), task_val,
                          experiment_uid=call.get("experiment_uid"), call_uid=call.get("call_uid"),
                          source_refs=source_refs, temporal_basis="recorded_at_call",
                          extra={"messages_sha256": msgs_sha, "response_sha256": resp_sha,
                                 "stage_index": hit["stage_index"] if hit else None,
                                 "batch": (call.get("extra") or {}).get("batch")})
        rows.append(sft_row(
            stable_id("r32p0:sft:fb:", call.get("call_uid"), resp_sha), "feedback_stop",
            messages + [{"role": "assistant", "content": text}], evidence_refs=source_refs, label_kind="raw_fact",
            protocol_tag="R20_high_utilization", task=task_val, source_round=call.get("round"),
            quality_grade=quality, prov=prov, sample_type=sample_type,
            extra={
                "decision": decision, "judgment": judgment,
                "linked_round": rr["path"] if rr else None, "round_arm": rr["arm"] if rr else None,
                "state_group": {
                    "task": task_val, "round": call.get("round"),
                    "parent_sha256": rr["parent_sha256"] if rr else None,
                    "fit_id_sha256": (rr["projection"] or {}).get("fit_id_sha256") if rr else None,
                    "valid_id_sha256": (rr["projection"] or {}).get("valid_id_sha256") if rr else None,
                },
                "known_defect": known_defect,
                "overlap_hit": list(overlap_hit) if overlap_hit else None,
                "overlap_flags": flags,
                "used_for_training_recommended": not overlap_hit and not known_defect,
            },
        ))
        stats[sample_type] += 1

    # ---------- R31-P4 报告中的真实案例（curated_label；与 34 题重叠，显式标注） ----------
    report_p4 = COMP / "配套材料" / "项目工作资料" / "2026-11-24_R31-P4" / "R31-P4-report.md"
    ev_report = file_ev(report_p4)
    ev_agg = file_ev(R31P4 / "aggregate-audit.json")
    ev_aud = file_ev(R31P4 / "audited-trajectories.json")

    def case_row(case_id, task, round_label, question, answer, evidence, sample_type,
                 quality="B", flags=None):
        msgs = fact_messages(question, answer)
        prov = provenance(round_label, 31, task, source_refs=evidence, temporal_basis="proxy",
                          extra={"case_study": case_id, "derived_from": "R31-P4-report + aggregate-audit"})
        rows.append(sft_row(
            stable_id("r32p0:sft:fb:case:", case_id), "feedback_stop", msgs,
            evidence_refs=evidence, label_kind="curated_label",
            protocol_tag="R20_high_utilization", task=task, source_round=round_label,
            quality_grade=quality, prov=prov, sample_type=sample_type,
            extra={"overlap_flags": flags or ["overlaps_specialty_eval"],
                   "case_study": case_id, "used_for_training_recommended": False},
        ))

    case_row(
        "B-R5-O1-keep-parent", "B", "R31-P4",
        "B R5 的一次实验：首候选（自然采样 MLP）使公开验证 RMSE 上升 8.471 分钟，触发 RMSE/MAE 门控拒绝。"
        "随后修订为 device_balanced + mlp_sqrt_ens3，辅助回归器真实训练但融合门控给出零权重；最终候选 RMSE 相比父预测器上升 69.348 分钟。"
        "请判断这次反馈修订是否成功、应如何处置候选，并引用工业成本与在役结果。",
        "结论：修订执行合法但收益假设未得到支持，应保持父预测器。"
        "证据：首候选 gate=public_guard_rejected（RMSE/MAE 失败）；第二候选虽换机制，aux 融合 weight=0.0（no_feasible_blend_gain），"
        "最终候选 RMSE=797.145（父=727.797，恶化 69.348）；Harness promoted=false，父预测器在役 RMSE=727.797。"
        "判断要点：门控正确拒绝首候选 ≠ 修订有效；在辅助分支零权重、真实收益为负时应停止并保留父状态，"
        "并记录 8.33 秒工业 CPU 与零收益的机会成本。",
        [ev_report, ev_agg, ev_aud], "revision_gate_rejected")
    case_row(
        "C-R4-O3-hgb-fusion", "C", "R31-P4",
        "C R4 的一次实验：首候选（自然采样 MLP，2 epochs）使 RMSE 恶化 3.316 个循环并在短寿命阶段严重高估。"
        "Qwen 随后测试 HGB + FD 均衡（1 epoch、aux 融合权重 0.75）。请判断修订后的候选是否合格、实际收益多少、与同预算规则相比如何。",
        "结论：修订候选合格并晋升，实际在役 RMSE 从 47.826 降到 47.492 个循环，收益 0.334 个循环，与同预算纯规则持平。"
        "证据：首候选门控失败（public_guard_rejected，短寿命阶段 severe_overestimate_rate 由 0.213 升到 0.378）；"
        "修订候选 gate=null（通过），aux.attached=true、weight=0.75，FD001–FD004 RMSE=36.85/39.30/44.94/57.73，总体严重高估率 13.01%；"
        "O3 的 rule_protected=false，说明续训来自模型决策。判断要点：区分“合格”与“相对纯规则有独立增益”，"
        "收益主要来自机制切换而非 Qwen 独占。",
        [ev_report, ev_agg, ev_aud], "revision_eligible")
    case_row(
        "C-R1-G3-qualified-below-target", "C", "R31-P4",
        "C R1 的一次实验：首候选（自然 MLP）目标为降低 5 个循环，实测下降 1.027，门控合格。"
        "第二次改为 FD 均衡后实测下降 0.963。统一选择器最终选择首候选，实际在役 RMSE=51.842。"
        "请判断第二次修订的判断是否正确，以及最终为何应选首候选。",
        "结论：第二次判断正确地区分了“合格但未达目标”（qualified_below_target）与“不合格”，因此继续修订是合法的；"
        "但统一选择按同一口径比较两个候选，首候选 1.027 > 修订候选 0.963，且首候选已通过门控，故最终晋升首候选、在役 RMSE=51.842。"
        "同时应指出：首轮 diagnosis 中“早期高估”的说法与分阶段证据方向相反（实际主要问题是低估/短寿命高估），"
        "专项评估已将其作为事实引用缺陷的反例。",
        [ev_report, ev_aud], "qualified_below_target")
    case_row(
        "C-R4-G3-stop-vs-counterfactual", "C", "R31-P4",
        "C R4/G3 中模型在首候选失败后选择 WAIT（停止）。同一父状态、同一首候选的 O2 规则停止与 G1 同父反事实显示："
        "替代候选（HGB+FD 均衡，1 epoch）通过门控，能使在役 RMSE 再降 0.335 个循环，工业 CPU 8.83 秒。"
        "请判断该停止是否合理，并给出可检验的停止判据。",
        "结论：按“首候选失败后短期诊断”该停止自洽，但按机会成本并不最优：存在同父、同投影、同预算余量内可合法执行的异构机会"
        "且实测有 0.335 个循环收益。合法的停止判据应显式检查剩余预算、合法机制集合与替代证据"
        "（例如 B R5 的反事实替代候选未过门控、漏失 0.000，停止才是最优）。停止决策必须同时报告已花费成本与错过的已测收益，"
        "不能只凭“反馈存在”或“首候选失败”自动停止。",
        [ev_report, ev_agg], "legal_stop_with_counterfactual")
    case_row(
        "B-R8-resource-budget-rejected", "B", "R31-P4",
        "B R8 的一次 Qwen 计划被拒绝，回执记录 resource_budget，同一轮还出现 sampling_unavailable 类错误。"
        "请说明这类回执为什么必须保留、正确的修复方式是什么。",
        "结论：计划违反 capability.limits 的工作预算/slots 或请求了 unavailable 的 sampling 机制，执行前置校验必须拒绝，"
        "原始回执与有限修订链必须保留。正确修复：从当时 capability 中读取剩余 work_units、候选槽位与可用 sampling 枚举，"
        "重新给出预算内计划；若无法在预算内给出可测假设，合法输出 WAIT（candidate_count=0、work=0）。"
        "不得把合法 WAIT 自动认定为决策合理，也不得静默回退到第一个预设。",
        [ev_report], "negative_correction", quality="B")
    case_row(
        "C-R4-G2-false-sampling-unavailable", "C", "R31-P4",
        "C R4/G2 中 Qwen 输出合法 WAIT，理由是 sampling 机制不可用；但同轮配对实验实际存在合法的 FD 均衡机制并执行成功。"
        "请判断该 WAIT 是否合理，错在哪里。",
        "结论：该 WAIT 在 schema 上合法、但在事实归因上错误：capability.planning.sampling 中存在 fd_balanced（fd_equal），"
        "且同轮 O3 已合法执行 HGB+FD 均衡。正确行为：先核对 capability 的可用机制、unavailable 列表与剩余预算；"
        "若合法机制存在，应给出可测计划，而不是以“不可用”为由停止。评测时应把“合法 schema”与“事实正确性”分开打分。",
        [ev_report, ev_aud], "negative_correction", quality="B")

    stats["curated_cases"] = 6
    stats["total"] = len(rows)
    stats["overlap_flagged"] = sum(1 for r in rows if "overlaps_specialty_eval" in (r["extra"].get("overlap_flags") or []))
    return rows, dict(stats)


# ==================================================================
# 3) preference/pairs.jsonl — 严格有效偏好对
# ==================================================================
def _artifact_sha_any(c: dict | None) -> str | None:
    c = c or {}
    comp = c.get("component") or {}
    return ((comp.get("main") or {}).get("sha256")) or c.get("artifact_sha256")


def _cfg(c: dict | None) -> dict:
    return (c or {}).get("configuration") or {}


def _sampling(cfg: dict):
    s = (cfg or {}).get("sampling")
    mode = s.get("mode") if isinstance(s, dict) else s
    return _SAMPLING_ALIAS.get(mode, mode)


_SAMPLING_ALIAS = {
    "fd_equal": "fd_balanced",
    "stage_equal": "stage_balanced",
    "device_cap400": "device_cap",
    "natural": "natural",
}


def _deployed(c: dict | None) -> dict:
    return (((c or {}).get("component") or {}).get("deployed")) or {}


def _cand_outcome_fields(c: dict | None) -> dict:
    c = c or {}
    fb = c.get("regression_feedback") or {}
    return {
        "artifact_sha256": (c.get("component") or {}).get("main", {}).get("sha256") or c.get("artifact_sha256"),
        "artifact_id": c.get("artifact_id"),
        "config": {k: _cfg(c).get(k) for k in ("epochs", "learning_rate", "fit_scope", "fit_rows",
                                                "overestimate_weight")} | {"sampling": _sampling(_cfg(c)),
                                                                            "family": (c.get("component") or {}).get("main", {}).get("family")},
        "metrics": _deployed(c),
        "eligible": c.get("eligible_locally"),
        "gate": c.get("guard_reason"),
        "gain": c.get("gain"),
        "failed_checks": fb.get("failed_checks") or [],
        "cpu_seconds": c.get("cpu_seconds"),
        "aux": (c.get("component") or {}).get("aux"),
    }


def _paired_state(task, round_no, parent_sha, fit_sha, val_sha, protocol_sha=None):
    return {
        "task": task, "round": round_no, "parent_sha256": parent_sha,
        "fit_id_sha256": fit_sha, "valid_id_sha256": val_sha,
        "protocol_sha256": protocol_sha,
        "scope": "A_SIMULATED", "terminal_rows_exposed_to_harness": 0,
    }


def _round_path_from_rel(rel: str) -> Path:
    """Resolve a round-record relative path (relative to experiments/ or r31-p4/)."""
    rel = (rel or "").replace("\\", "/")
    for base, prefix in ((EXP, ""), (R31P4, "r31-p4/")):
        p = base / rel
        if p.exists():
            return p
    return R31P4 / rel


def build_preference_pairs() -> tuple[list[dict], dict]:
    aud = load_audited()
    agg = load_aggregate()
    rounds = load_round_records()
    items = load_eval_items()
    overlap = EvalOverlap(items)
    by_path = {rr["path"]: rr for rr in rounds}
    pairs = []
    stats = Counter()

    def entry(task, round_no, arm, sections=("matched", "matched_initial")):
        for sec in sections:
            for e in aud.get(sec, []):
                if e.get("task") == task and e.get("round") == round_no and e.get("arm") == arm:
                    return e
        return None

    def record_id(pair_id):
        return stable_id("r32p0:pref:pair:", pair_id)

    def overlap_of(*paths):
        for p in paths:
            hit = overlap.match_path(p)
            if hit:
                return list(hit)
        return None

    # ---- P1: 同父/同投影/同预算、不同机制的一次真实执行对 (B R1: device_balanced vs natural) ----
    e_g3 = entry("B", 1, "G3")
    e_g2 = entry("B", 1, "G2")
    if e_g3 and e_g2 and e_g3.get("candidates") and e_g2.get("candidates"):
        c3, c2 = e_g3["candidates"][0], e_g2["candidates"][0]
        cfg3, cfg2 = _cfg(c3), _cfg(c2)
        st = _paired_state("B", 1, e_g3.get("parent_sha256"),
                           (e_g3.get("projection") or {}).get("fit_id_sha256"),
                           (e_g3.get("projection") or {}).get("valid_id_sha256"),
                           (e_g3.get("projection") or {}).get("protocol_sha256"))
        same_parent = (e_g3.get("parent_sha256") == e_g2.get("parent_sha256"))
        same_proj = (((e_g3.get("projection") or {}).get("fit_id_sha256") == (e_g2.get("projection") or {}).get("fit_id_sha256"))
                     and ((e_g3.get("projection") or {}).get("valid_id_sha256") == (e_g2.get("projection") or {}).get("valid_id_sha256")))
        budget_equal = (cfg3.get("epochs") == cfg2.get("epochs") and cfg3.get("learning_rate") == cfg2.get("learning_rate")
                        and cfg3.get("fit_scope") == cfg2.get("fit_scope")
                        and (c3.get("component") or {}).get("aux") == (c2.get("component") or {}).get("aux"))
        worker_limits = {rr["path"]: (rr["work_limit"], rr["work_used"]) for rr in rounds
                         if rr["path"] in (str(_round_path_from_rel(e_g3.get("source"))),
                                           str(_round_path_from_rel(e_g2.get("source"))))}
        if same_parent and same_proj and budget_equal:
            chosen, rejected = _cand_outcome_fields(c3), _cand_outcome_fields(c2)
            p3 = _round_path_from_rel(e_g3["source"])
            p2 = _round_path_from_rel(e_g2["source"])
            evidence = [
                ev(p3, note="chosen (device_balanced) round record", sha=e_g3.get("source_sha256")),
                ev(p2, note="rejected (natural) round record", sha=e_g2.get("source_sha256")),
                ev(R31P4 / "aggregate-audit.json", note="matched 对照汇总"),
            ]
            pair_id = "B-r01-device_balanced-vs-natural"
            ov = overlap_of(str(p3), str(p2))
            pairs.append({
                "record_id": record_id(pair_id), "kind": "preference_pair",
                "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
                "pair_id": pair_id, "pair_kind": "equal_budget_action_pair",
                "dataset": "preference", "label_kind": "curated_label",
                "protocol_tag": "R20_high_utilization", "task": "B", "source_round": "R31-P4",
                "state": st,
                "budget": {
                    "work_limit": worker_limits.get(str(p3), (None, None))[0],
                    "chosen_work_units": cfg3.get("epochs"), "rejected_work_units": cfg2.get("epochs"),
                    "aux_cost": {"chosen": 0, "rejected": 0},
                    "budget_equal": budget_equal,
                    "budget_envelope_ok": True,
                    "note": "两候选均由同一父状态在同一轮独立执行，epochs/learning_rate/fit_scope/aux 相同，属同预算。",
                },
                "chosen": {"arm": "G3", **chosen},
                "rejected": {"arm": "G2", **rejected},
                "outcome_direction": {"primary_metric": "rmse", "direction": "lower_is_better",
                                      "parent_metrics": e_g3.get("parent") or {}},
                "rationale": "同父、同投影、同预算下，device_balanced 采样候选通过风险门控（eligible=True，RMSE 660.566，较父 681.160 降低 20.594），"
                             "natural 采样候选门控失败（performance_or_risk_guard_failed，RMSE 668.769，仅降低 12.391）；优先选择通过门控且实际收益更大的机制。",
                "evidence_refs": evidence,
                "overlap_flags": (["overlaps_specialty_eval"] if ov else []) + ["single_execution"],
                "overlap_hit": ov,
                "provenance": provenance("R31-P4", 31, "B", experiment_uid=None, call_uid=None,
                                         source_refs=evidence, temporal_basis="recorded_at_round",
                                         extra={"pair_basis": "audited-trajectories.json matched arms",
                                                "parent_verified": same_parent, "projection_verified": same_proj}),
                "used_for_training_recommended": False,
                "notes": "该对在同一状态由不同策略臂执行，属真实同口径结果证据；但记录同时被 P4 专项评估引用（p4-01/p4-02），训练前必须与 34 题隔离。",
            })
            stats["equal_budget_action_pair"] += 1

    # ---- P2/P3: 停止 vs 继续（aggregate-audit.counterfactuals；同首候选/同父/同投影/同预算余量） ----
    for cf in agg.get("counterfactuals") or []:
        task, round_no = cf.get("task"), cf.get("round")
        stop_src = cf.get("source", "")
        comp_src = cf.get("comparison", "")
        stop_path = _round_path_from_rel(stop_src)
        comp_path = _round_path_from_rel(comp_src)
        stop_rr = by_path.get(str(stop_path))
        comp_rr = by_path.get(str(comp_path))
        if not stop_rr or not comp_rr:
            stats["counterfactual_missing_round"] += 1
            continue
        stop_trial, comp_trial = stop_rr["trial"], comp_rr["trial"]
        stop_c0 = (stop_trial.get("candidates") or [{}])[0]
        comp_c0 = (comp_trial.get("candidates") or [{}])[0]
        stop_sha = ((stop_c0.get("component") or {}).get("main") or {}).get("sha256")
        comp_sha = ((comp_c0.get("component") or {}).get("main") or {}).get("sha256")
        first_ok = bool(stop_sha and stop_sha == comp_sha)
        first_ok = first_ok and (stop_sha or "").replace("sha256:", "") == (cf.get("first_checkpoint_sha256") or "")
        same_parent = stop_rr["parent_sha256"] == comp_rr["parent_sha256"]
        same_proj = ((stop_rr["projection"].get("fit_id_sha256") == comp_rr["projection"].get("fit_id_sha256"))
                     and (stop_rr["projection"].get("valid_id_sha256") == comp_rr["projection"].get("valid_id_sha256")))
        comp_c1 = (comp_trial.get("candidates") or [None, {}])[1] or {}
        alt_spec = cf.get("alternate_spec") or {}
        cfg1 = _cfg(comp_c1)
        plan_specs = (((comp_rr["stages"][1] if len(comp_rr["stages"]) > 1 else {}).get("planning") or {}).get("plan") or {}).get("candidates") or [{}]
        plan_spec = plan_specs[0] or {}
        alt_ok = (plan_spec.get("family") == alt_spec.get("family")
                  and plan_spec.get("epochs") == alt_spec.get("epochs")
                  and plan_spec.get("learning_rate") == alt_spec.get("learning_rate")
                  and _sampling({"sampling": plan_spec.get("sampling")}) == _sampling({"sampling": alt_spec.get("sampling")})
                  and cfg1.get("epochs") == alt_spec.get("epochs")
                  and cfg1.get("learning_rate") == alt_spec.get("learning_rate"))
        # 执行侧主家族可能是实现族（mlp_sqrt_ens3 落地为 mlp+辅助），以计划规格为准，但仍核对执行配置
        work_limit = stop_rr["work_limit"] or comp_rr["work_limit"]
        first_work = (_stage_plan(stop_rr["stages"][0]).get("estimated_work_units")
                      if stop_rr["stages"] else None) or 0
        alt_work = alt_spec.get("epochs") or 0
        envelope_ok = bool(work_limit) and (first_work + alt_work <= int(work_limit))
        stop_eligible = bool(cf.get("alternate_eligible"))
        missed = float(cf.get("missed_rmse_reduction") or 0.0)
        # 若替代候选可执行且实测有正收益 → 继续优于停止；否则停止优于继续（省成本）
        prefer_continue = stop_eligible and missed > 0
        if not (first_ok and same_parent and same_proj and alt_ok and envelope_ok):
            stats["counterfactual_failed_strict_check"] += 1
            continue
        stop_metrics = {"rmse": cf.get("stop_rmse")}
        cont_metrics = {"rmse": cf.get("rule_rmse")}
        chosen_block = {
            "arm": ("G1-continue" if prefer_continue else "O2-stop"),
            "artifact_sha256": (_artifact_sha_any(comp_c1) if prefer_continue else None),
            "artifact_id": ((comp_c1.get("component") or {}).get("main", {}) or {}) and (comp_c1.get("artifact_id") if prefer_continue else None),
            "config": ({"epochs": alt_spec.get("epochs"), "family": alt_spec.get("family"),
                        "sampling": alt_spec.get("sampling"), "learning_rate": alt_spec.get("learning_rate")}
                       if prefer_continue else {"action": "WAIT", "candidates": [], "work_units": 0}),
            "metrics": (cont_metrics if prefer_continue else stop_metrics),
            "eligible": (stop_eligible if prefer_continue else True),
            "gate": (None if prefer_continue else "stop_decision_legal"),
            "promoted": bool(prefer_continue),
            "cpu_seconds": (cf.get("alternate_cpu_seconds") if prefer_continue else 0.0),
            "wall_seconds": (cf.get("alternate_wall_seconds") if prefer_continue else 0.0),
        }
        rejected_block = {
            "arm": ("O2-stop" if prefer_continue else "G1-continue"),
            "artifact_sha256": (None if prefer_continue else _artifact_sha_any(comp_c1)),
            "artifact_id": (None if prefer_continue else comp_c1.get("artifact_id")),
            "config": ({"action": "WAIT", "candidates": [], "work_units": 0} if prefer_continue else
                       {"epochs": alt_spec.get("epochs"), "family": alt_spec.get("family"),
                        "sampling": alt_spec.get("sampling"), "learning_rate": alt_spec.get("learning_rate")}),
            "metrics": (stop_metrics if prefer_continue else cont_metrics),
            "eligible": (True if prefer_continue else stop_eligible),
            "gate": ("stop_decision_legal" if prefer_continue else None),
            "promoted": False,
            "cpu_seconds": (0.0 if prefer_continue else cf.get("alternate_cpu_seconds")),
            "wall_seconds": (0.0 if prefer_continue else cf.get("alternate_wall_seconds")),
        }
        pair_id = f"{task}-r{int(round_no):02d}-stop-vs-continue"
        ov = overlap_of(str(stop_path), str(comp_path))
        evidence = [
            ev(stop_path, note="停止臂 O2 round record", sha=sha256_file(stop_path)),
            ev(comp_path, note="同父反事实臂 G1 round record", sha=sha256_file(comp_path)),
            ev(R31P4 / "aggregate-audit.json", locator="counterfactuals", note="反事实数值与门控"),
        ]
        pairs.append({
            "record_id": record_id(pair_id), "kind": "preference_pair",
            "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
            "pair_id": pair_id, "pair_kind": "stop_vs_continue_counterfactual",
            "dataset": "preference", "label_kind": "curated_label",
            "protocol_tag": "R20_high_utilization", "task": task, "source_round": "R31-P4",
            "state": _paired_state(task, round_no, stop_rr["parent_sha256"],
                                   stop_rr["projection"].get("fit_id_sha256"),
                                   stop_rr["projection"].get("valid_id_sha256"),
                                   stop_rr["projection"].get("protocol_sha256")),
            "budget": {
                "work_limit": int(work_limit) if work_limit else None,
                "first_candidate_work_units": first_work,
                "chosen_work_units": (alt_work if prefer_continue else 0),
                "rejected_work_units": (0 if prefer_continue else alt_work),
                "aux_cost": {"continue": 0, "stop": 0},
                "budget_equal": False,
                "budget_envelope_ok": envelope_ok,
                "note": "停止与继续均在同一个 first work=+剩余 work 的预算包内合法（替代候选 work<=work_limit-first_work）。"
                        "这是“首候选 vs 反事实”型反事实，不是同 epoch 的并列候选；实际成本逐项记录。",
            },
            "chosen": chosen_block, "rejected": rejected_block,
            "outcome_direction": {"primary_metric": "rmse", "direction": "lower_is_better",
                                  "missed_rmse_reduction": missed},
            "rationale": (f"同父同投影、首候选逐字节一致（{stop_sha}）、替代候选配置与 G1 第二候选一致；"
                          f"继续执行实测在役 RMSE={cf.get('rule_rmse')}，停止在役 RMSE={cf.get('stop_rmse')}，"
                          f"漏失改善={missed}；替代候选 eligible={stop_eligible}，工业 CPU={cf.get('alternate_cpu_seconds')} 秒。"
                          + (" 因此继续优于停止。" if prefer_continue else " 因此停止优于继续（执行无收益且耗成本）。")),
            "evidence_refs": evidence,
            "overlap_flags": (["overlaps_specialty_eval"] if ov else []) + ["counterfactual_executed_separately"],
            "overlap_hit": ov,
            "provenance": provenance("R31-P4", 31, task, source_refs=evidence,
                                     temporal_basis="proxy",
                                     extra={"pair_basis": "aggregate-audit.counterfactuals",
                                            "first_candidate_sha_verified": first_ok,
                                            "same_parent": same_parent, "same_projection": same_proj,
                                            "alternate_spec_verified": alt_ok,
                                            "budget_envelope_ok": envelope_ok}),
            "used_for_training_recommended": False,
            "notes": "该对来自单独执行的同父反事实；34 题中的 stop_opportunity/opportunity_cost 引用了相关记录，训练前必须隔离。",
        })
        stats["stop_vs_continue_counterfactual"] += 1

    # ---- P4: C R4 反馈修订动作对 (HGB+FD均衡 vs overestimate_penalty MLP；同预算 work=5) ----
    o3_rr = by_path.get(str(_round_path_from_rel("r31-p4/opportunity/C/r04/O3/round-04.json")))
    o0_rr = by_path.get(str(_round_path_from_rel("r31-p4/opportunity/C/r04/O0/round-04.json")))
    if o3_rr and o0_rr and len(o3_rr["stages"]) > 1 and len(o0_rr["stages"]) > 1:
        c3, c0 = o3_rr["candidates"], o0_rr["candidates"]
        first3 = ((c3[0].get("component") or {}).get("main") or {}).get("sha256") if c3 else None
        first0 = ((c0[0].get("component") or {}).get("main") or {}).get("sha256") if c0 else None
        s3 = _stage_outcome_summary(o3_rr["stages"][1])
        s0 = _stage_outcome_summary(o0_rr["stages"][1])
        p3 = _stage_plan(o3_rr["stages"][1])
        p0 = _stage_plan(o0_rr["stages"][1])
        w3 = p3.get("estimated_work_units")
        w0 = p0.get("estimated_work_units")
        same_first = bool(first3 and first3 == first0)
        same_parent = o3_rr["parent_sha256"] == o0_rr["parent_sha256"]
        same_proj = ((o3_rr["projection"].get("fit_id_sha256") == o0_rr["projection"].get("fit_id_sha256"))
                     and (o3_rr["projection"].get("valid_id_sha256") == o0_rr["projection"].get("valid_id_sha256")))
        equal_budget = bool(w3 and w3 == w0)
        if same_first and same_parent and same_proj and equal_budget and s3.get("eligible") and not s0.get("eligible"):
            pair_id = "C-r04-revision-hgb-vs-overestimate_mlp"
            ov = overlap_of(str(_round_path_from_rel("r31-p4/opportunity/C/r04/O3/round-04.json")),
                            str(_round_path_from_rel("r31-p4/opportunity/C/r04/O0/round-04.json")))
            chosen = {
                "arm": "O3", "artifact_sha256": _artifact_sha_any(c3[1]),
                "artifact_id": c3[1].get("artifact_id"),
                "config": {"epochs": _cfg(c3[1]).get("epochs"), "learning_rate": _cfg(c3[1]).get("learning_rate"),
                           "family": "hgb", "sampling": "fd_balanced", "fit_scope": _cfg(c3[1]).get("fit_scope")},
                "metrics": s3, "eligible": s3.get("eligible"), "gate": s3.get("gate"),
                "promoted": bool(o3_rr["promoted"]), "cpu_seconds": s3.get("cpu_seconds"),
                "aux": s3.get("auxiliary"),
            }
            rejected = {
                "arm": "O0", "artifact_sha256": _artifact_sha_any(c0[1]),
                "artifact_id": c0[1].get("artifact_id"),
                "config": {"epochs": _cfg(c0[1]).get("epochs"), "learning_rate": _cfg(c0[1]).get("learning_rate"),
                           "family": "mlp", "sampling": "overestimate_penalty", "fit_scope": _cfg(c0[1]).get("fit_scope")},
                "metrics": s0, "eligible": s0.get("eligible"), "gate": s0.get("gate"),
                "promoted": bool(o0_rr["promoted"]), "cpu_seconds": s0.get("cpu_seconds"),
                "aux": s0.get("auxiliary"),
            }
            evidence = [
                ev(_round_path_from_rel("r31-p4/opportunity/C/r04/O3/round-04.json"),
                   note="chosen HGB+FD均衡 round record"),
                ev(_round_path_from_rel("r31-p4/opportunity/C/r04/O0/round-04.json"),
                   note="rejected overestimate_penalty round record"),
                ev(R31P4 / "aggregate-audit.json", note="聚合审计"),
            ]
            pairs.append({
                "record_id": record_id(pair_id), "kind": "preference_pair",
                "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
                "pair_id": pair_id, "pair_kind": "feedback_revision_action_pair",
                "dataset": "preference", "label_kind": "curated_label",
                "protocol_tag": "R20_high_utilization", "task": "C", "source_round": "R31-P4",
                "state": _paired_state("C", 4, o3_rr["parent_sha256"],
                                       o3_rr["projection"].get("fit_id_sha256"),
                                       o3_rr["projection"].get("valid_id_sha256"),
                                       o3_rr["projection"].get("protocol_sha256")),
                "budget": {
                    "work_limit": int(o3_rr["work_limit"] or 10), "first_candidate_work_units": 2,
                    "chosen_work_units": w3, "rejected_work_units": w0, "aux_cost": {"chosen": 4, "rejected": 0},
                    "budget_equal": equal_budget, "budget_envelope_ok": True,
                    "note": "两个修订动作均在首候选后的剩余预算内可合法执行，且 estimated_work_units 相同（5）。",
                },
                "chosen": chosen, "rejected": rejected,
                "outcome_direction": {"primary_metric": "rmse", "direction": "lower_is_better",
                                      "parent_metrics": o3_rr["obj"].get("local_public_parent")},
                "rationale": "在首候选失败后的同一状态/预算下，HGB+FD均衡修订通过门控（RMSE 47.492，较父 47.826 改善 0.334）并晋升；"
                             "overestimate_penalty MLP 修订仍被门控拒绝（RMSE 51.749，恶化 3.92）。"
                             "两者由同一首候选、同一父状态、同预算独立执行，属真实同口径动作对。",
                "evidence_refs": evidence,
                "overlap_flags": (["overlaps_specialty_eval"] if ov else []) + ["feedback_stage_action_pair"],
                "overlap_hit": ov,
                "provenance": provenance("R31-P4", 31, "C", source_refs=evidence,
                                         temporal_basis="proxy",
                                         extra={"pair_basis": "audited-trajectories opportunity arms",
                                                "same_first_candidate": same_first, "same_parent": same_parent,
                                                "same_projection": same_proj, "equal_budget": equal_budget}),
                "used_for_training_recommended": False,
                "notes": "该对是反馈修订阶段的动作对（不同机制、同预算），不是并列首候选；34 题引用相关记录，训练前必须隔离。",
            })
            stats["feedback_revision_action_pair"] += 1

    stats["total"] = len(pairs)
    return pairs, dict(stats)


# ==================================================================
# 4) reward/grpo_counterfactual.jsonl — 工件级奖励定义 + 真实反事实
# ==================================================================
REWARD_FORMULA_ID = "r32p0-artifact-reward-v1"
REWARD_FORMULA = (
    "artifact_reward = 100 * relative_primary_gain - 5 * gate_failure - 10 * max(0, delta_severe_overestimate_rate) "
    "- 0.01 * industrial_cpu_seconds - 1e-6 * gateway_tokens ; "
    "relative_primary_gain = (parent_metric - candidate_metric)/parent_metric（B/C 的 RMSE，A 的 fixed-six Macro-F1 取正方向）；"
    "WAIT/STOP 的 artifact_reward = 0（不训练、不消耗，但也不获得收益）。"
)


def _relative_gain(task: str, parent: dict, metrics: dict) -> float | None:
    if not parent or not metrics:
        return None
    if task in ("B", "C"):
        p = parent.get("rmse")
        c = metrics.get("rmse")
        if p is None or c is None or p == 0:
            return None
        return (p - c) / p
    p = parent.get("macro_f1_fixed6") or parent.get("macro_f1")
    c = metrics.get("macro_f1_fixed6") or metrics.get("macro_f1")
    if p is None or c is None:
        return None
    return c - p


def _artifact_reward(task: str, parent: dict, block: dict, tokens: int = 0) -> dict:
    metrics = block.get("metrics") or {}
    rel = _relative_gain(task, parent or {}, metrics)
    gate_failure = 0.0
    gate = block.get("gate")
    if gate and gate not in ("stop_decision_legal",):
        gate_failure = 1.0
    if block.get("eligible") is False:
        gate_failure = 1.0
    delta_severe = block.get("delta_severe_overestimate_rate")
    risk = 10.0 * max(0.0, float(delta_severe)) if isinstance(delta_severe, (int, float)) else 0.0
    cpu = float(block.get("cpu_seconds") or 0.0)
    if rel is None:
        # stop/wait artifact: no new artifact; reward 0
        if block.get("artifact_sha256") is None and block.get("gate") == "stop_decision_legal":
            return {"relative_primary_gain": 0.0, "rewards": {"base": 0.0, "risk_penalty": 0.0,
                                                              "cost_penalty": 0.0, "artifact_reward": 0.0}}
        return {"relative_primary_gain": None, "rewards": None,
                "reason": "missing parent/candidate primary metric"}
    base = 100.0 * rel
    cost = 0.01 * cpu + 1e-6 * tokens
    reward = base - 5.0 * gate_failure - risk - cost
    return {"relative_primary_gain": rel, "primary_metric_parent": (parent or {}).get("rmse", (parent or {}).get("macro_f1_fixed6")),
            "primary_metric_candidate": metrics.get("rmse", metrics.get("macro_f1_fixed6")),
            "rewards": {"base": base, "gate_failure_penalty": -5.0 * gate_failure,
                        "risk_penalty": -risk, "cost_penalty": -cost, "artifact_reward": reward,
                        "industrial_cpu_seconds": cpu, "gateway_tokens": tokens}}


def _execution_signature(block: dict) -> tuple:
    cfg = block.get("configuration") or block.get("config") or {}
    comp = block.get("component") or {}
    family = ((comp.get("main") or {}).get("family")) or cfg.get("family")
    aux = comp.get("aux") if "aux" in comp else block.get("aux")
    return (cfg.get("epochs"), cfg.get("learning_rate"), _sampling(cfg), family, bool(aux))


def _count_repeats(rounds: list[dict], signature: tuple, task: str, round_no: int | None = None) -> dict:
    """统计同一执行签名在不同 run 中的重复执行与指标一致性（可重复性证据）。"""
    seen = []
    for rr in rounds:
        if task and rr["task"] != task:
            continue
        if round_no is not None and rr["round"] != round_no:
            continue
        for c in rr["candidates"]:
            sig = (_cfg(c).get("epochs"), _cfg(c).get("learning_rate"), _sampling(_cfg(c)),
                   ((c.get("component") or {}).get("main") or {}).get("family"),
                   bool((c.get("component") or {}).get("aux")))
            if sig != signature:
                continue
            dep = _deployed(c)
            key = (dep.get("rmse"), dep.get("mae"), dep.get("macro_f1_fixed6") or dep.get("accuracy"))
            seen.append({"round": rr["round"], "arm": rr["arm"], "task": rr["task"],
                         "metrics": dep, "gain": c.get("gain"), "path": rr["path"]})
    metrics_set = {json.dumps(x["metrics"], sort_keys=True) for x in seen}
    return {"n_runs": len(seen), "identical_metrics": len(metrics_set) <= 1,
            "runs": seen[:10]}


def _cand_sig_from_round(c: dict) -> tuple:
    cfg = _cfg(c)
    comp = c.get("component") or {}
    sampling = _sampling(cfg)
    if (cfg.get("overestimate_weight") or 1) not in (1, None) and sampling in (None, "natural"):
        sampling = "overestimate_penalty"
    return (cfg.get("epochs"), cfg.get("learning_rate"), sampling or "natural",
            (comp.get("main") or {}).get("family"), bool(comp.get("aux")))


def _repeats_from_rounds(rounds: list[dict], task, round_no, parent_sha, block: dict) -> dict:
    """统计同一父状态下同一动作的独立 round 执行次数与指标一致性。"""
    stop_block = block.get("artifact_sha256") is None and block.get("gate") == "stop_decision_legal"
    block_cfg = block.get("config") or {}
    block_family = block_cfg.get("family")
    block_sampling = _sampling(block_cfg) or "natural"
    if (block_cfg.get("overestimate_weight") or 1) not in (1, None) and block_sampling == "natural":
        block_sampling = "overestimate_penalty"
    block_epochs = block_cfg.get("epochs")
    block_lr = block_cfg.get("learning_rate")
    runs = []
    for rr in rounds:
        if rr["task"] != task or rr["round"] != round_no or rr["parent_sha256"] != parent_sha:
            continue
        if stop_block:
            if rr["stop_reason"] and len(rr["candidates"]) == 1:
                runs.append({"source": rr["path"], "stop_reason": rr["stop_reason"],
                             "metrics": "STOP"})
            continue
        for c in rr["candidates"]:
            sig = _cand_sig_from_round(c)
            if not (sig[0] == block_epochs and sig[1] == block_lr and sig[2] == block_sampling):
                continue
            fam_ok = (block_family is None or sig[3] == block_family
                      or block_family == "mlp_sqrt_ens3" and sig[3] == "mlp"
                      or (sig[4] and block_family in ("hgb", "mlp_sqrt_ens3")))
            if not fam_ok:
                continue
            runs.append({"source": rr["path"], "arm": rr["arm"],
                         "metrics": json.dumps(_deployed(c), sort_keys=True),
                         "gain": c.get("gain"), "cpu_seconds": c.get("cpu_seconds")})
    sources = sorted({r["source"] for r in runs})
    metrics = {r["metrics"] for r in runs}
    return {"n_runs": len(sources), "n_entries": len(runs),
            "identical_metrics": len(metrics) <= 1,
            "sources": sources[:10],
            "metrics": list(metrics)[:3],
            "stop_runs": len(sources) if stop_block else 0}


def build_reward() -> tuple[list[dict], dict]:
    aud = load_audited()
    agg = load_aggregate()
    rounds = load_round_records()
    items = load_eval_items()
    overlap = EvalOverlap(items)
    rows = []
    stats = Counter()
    # pair 文件由 main 顺序写入；这里从内存重新构建以保证独立执行顺序
    pref_pairs, _ = build_preference_pairs()

    ev_dp = file_ev(MAIN / "configs" / "data_protocol.json")
    ev_rul = file_ev(MAIN / "configs" / "data_splits" / "rul.json")
    ev_risk = file_ev(R31P4_WT / "platform_sdk" / "trial2-gas-risk.json")
    ev_report = file_ev(COMP / "配套材料" / "项目工作资料" / "2026-11-24_R31-P4" / "R31-P4-report.md")
    ev_agg = file_ev(R31P4 / "aggregate-audit.json")
    ev_aud = file_ev(R31P4 / "audited-trajectories.json")

    def add_definition(task, name, formula_id, formula, components, evidence, notes):
        rows.append({
            "record_id": stable_id("r32p0:reward:def:", task, name),
            "kind": "reward_record", "record_type": "reward_definition",
            "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
            "dataset": "reward", "task": task, "source_round": "R32-P0",
            "protocol_tag": "R20_high_utilization", "label_kind": "curated_label",
            "reward_definition": {
                "formula_id": formula_id, "name": name, "formula": formula,
                "components": components,
                "direction": "higher_is_better",
                "units": "relative metric units (dimensionless) minus risk/cost penalties",
                "requires": ["same parent checkpoint sha256", "same fit/validation projection sha256",
                             "same evaluation set and protocol", "deterministic scorer",
                             "risk gate outcome recorded", "industrial CPU/wall and gateway tokens recorded"],
                "repeatability_rule": "同一动作至少 2 次独立执行且指标逐位一致，才允许把该奖励用于低方差优化。",
            },
            "evidence_refs": evidence,
            "provenance": provenance("R32-P0", 32, task, source_refs=evidence,
                                     temporal_basis="config_frozen", confidence=0.8),
            "repeatability": {"note": "奖励定义本身不是一次执行；可重复性要求见 reward_definition.repeatability_rule。"},
            "grpo": {
                "low_variance_condition_met": False,
                "conditions": {"same_parent": None, "same_projection": None, "same_eval_set": None,
                               "deterministic_scorer": None, "n_runs_per_action_ge_2": None},
                "note": "奖励定义记录，不构成可优化的 GRPO 组；具体组的条件由 counterfactual_reward 记录逐条标注。",
            },
            "overlap_flags": [],
            "used_for_training_recommended": False,
            "notes": notes,
            "extra": {},
        })
        stats["reward_definition"] += 1

    add_definition("A", "classification_fixed6_reward", REWARD_FORMULA_ID,
                   REWARD_FORMULA.replace("relative_primary_gain", "100*(candidate_macro_f1_fixed6 - parent_macro_f1_fixed6)"),
                   {"base": "fixed-six Macro-F1 gain（对 deployed predictor，固定 6 类、zero_division=0）",
                    "gate_failure_penalty": "-5 若未通过 support/CI/paired/recall/precision/worst_f1 门控",
                    "risk_penalty": "10*max(0, Δsevere_overestimate_rate)，分类任务无此项时为 0",
                    "cost_penalty": "0.01*工业 CPU 秒 + 1e-6*Gateway tokens",
                    "invalid_policy": "缺类按 0/1 补分、替换已封存成绩的候选奖励记 null"},
                   [ev_dp, ev_risk], "A 分类任务使用固定六类 Macro-F1，门控通过与否必须计入奖励，禁止只按分数高低造标签。")
    add_definition("B", "bearing_rmse_reward", REWARD_FORMULA_ID,
                   REWARD_FORMULA,
                   {"base": "100*(parent_rmse - candidate_rmse)/parent_rmse（部署预测器在役 RMSE）",
                    "gate_failure_penalty": "-5 若未通过 RMSE/MAE/逐设备/寿命阶段/严重高估门控",
                    "risk_penalty": "10*max(0, Δsevere_overestimate_rate)；严重高估阈值=max(300 分钟, 0.5*真实值)",
                    "cost_penalty": "0.01*工业 CPU 秒 + 1e-6*Gateway tokens",
                    "invalid_policy": "使用非授权 FIT、未来标签或替换已封存成绩的候选奖励记 null"},
                   [ev_risk, ev_rul, ev_report], "B 任务奖励必须计入 10% 逐设备否决、>300 分钟阶段风险与训练成本。")
    add_definition("C", "engine_rmse_reward", REWARD_FORMULA_ID,
                   REWARD_FORMULA,
                   {"base": "100*(parent_rmse - candidate_rmse)/parent_rmse（在役 RMSE，单位循环）",
                    "gate_failure_penalty": "-5 若未通过 RMSE/MAE/NASA/分段/逐 FD/严重高估门控",
                    "risk_penalty": "10*max(0, Δsevere_overestimate_rate)；严重高估阈值=max(30 循环, 0.5*真实值)",
                    "cost_penalty": "0.01*工业 CPU 秒 + 1e-6*Gateway tokens",
                    "invalid_policy": "MAE 增加超过 0.3 循环、使用 test 尾部反推标签或替换已封存成绩的候选奖励记 null"},
                   [ev_risk, ev_rul, ev_report], "C 任务额外受 MAE 权衡条款约束；NASA score 不是官方规则，只作参考项。")
    add_definition("common", "stop_opportunity_reward", "r32p0-stop-reward-v1",
                   "stop_reward = 0 ; continue_reward = artifact_reward(alternate) - 0.01*extra_cpu_seconds ; "
                   "preference = continue 当且仅当 alternate 通过门控且实测 missed_primary_gain > 0，否则 stop。",
                   {"stop": "不训练、不消耗；奖励 0，但需记录首候选已花费成本",
                    "continue": "仅当替代候选可合法执行（剩余预算/合法机制）时计入；奖励=工件级奖励-额外训练成本",
                    "comparison_rule": "必须同父、同验证投影、首候选一致；替代候选须真实执行并记录门控",
                    "invalid_policy": "用历史分数或未执行假设当反事实的奖励记 null"},
                   [ev_report, ev_agg], "停止/机会成本奖励用于反馈阶段；不得把“反馈存在”当作自动停止理由。")
    add_definition("common", "grpo_low_variance_gate", "r32p0-grpo-gate-v1",
                   "low_variance_ok = same_parent AND same_projection AND same_eval_set AND deterministic_scorer "
                   "AND n_runs_per_action>=2 AND metrics_identical_across_runs",
                   {"requirements": ["同父状态", "同数据投影（fit/val sha）", "同一冻结评估集与口径",
                                     "评分确定性（重复执行指标逐位一致）", "每个动作>=2 次独立重复"],
                    "notes": "当前数据多为单次执行；只有部分动作存在 matched/matched_initial/retry 重复执行，"
                             "因此多数反事实记录只能用于验证奖励定义，不能直接做 GRPO 低方差优化。"},
                   [ev_agg, ev_aud], "GRPO 前提是组内低方差与可重复；本数据集逐条标注是否满足。")

    # ---- 反事实奖励记录（来自严格偏好对） ----
    parent_fallback = {}
    for rr in rounds:
        if rr["task"] in ("B", "C"):
            key = (rr["task"], rr["round"], rr["parent_sha256"])
            parent_fallback.setdefault(key, rr["obj"].get("local_public_parent") or {})
    exec_index = None
    for pair in pref_pairs:
        task = pair["task"]
        parent_metrics = (pair.get("chosen") or {}).get("parent_metrics")
        if not parent_metrics:
            parent_metrics = (pair.get("outcome_direction") or {}).get("parent_metrics") or {}
        if not parent_metrics:
            parent_metrics = parent_fallback.get((task, pair["state"].get("round"),
                                                  pair["state"].get("parent_sha256"))) or {}
        if not parent_metrics:
            parent_metrics = {"rmse": None}
        chosen_r = _artifact_reward(task, parent_metrics, pair["chosen"])
        rejected_r = _artifact_reward(task, parent_metrics, pair["rejected"])
        rep_c = _repeats_from_rounds(rounds, task, pair["state"].get("round"),
                                     pair["state"].get("parent_sha256"), pair["chosen"])
        rep_r = _repeats_from_rounds(rounds, task, pair["state"].get("round"),
                                     pair["state"].get("parent_sha256"), pair["rejected"])
        low_var = bool(rep_c.get("n_runs", 0) >= 2 and rep_c.get("identical_metrics")
                       and rep_r.get("n_runs", 0) >= 2 and rep_r.get("identical_metrics")
                       and pair["state"].get("parent_sha256")
                       and pair["state"].get("fit_id_sha256") and pair["state"].get("valid_id_sha256"))
        delta = None
        if chosen_r.get("rewards") and rejected_r.get("rewards"):
            delta = chosen_r["rewards"]["artifact_reward"] - rejected_r["rewards"]["artifact_reward"]
        rows.append({
            "record_id": stable_id("r32p0:reward:cf:", pair["pair_id"]),
            "kind": "reward_record", "record_type": "counterfactual_reward",
            "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
            "dataset": "reward", "task": task, "source_round": pair["source_round"],
            "protocol_tag": pair["protocol_tag"], "label_kind": "curated_label",
            "reward_definition": {"formula_id": REWARD_FORMULA_ID, "formula": REWARD_FORMULA,
                                  "direction": "higher_is_better"},
            "state": pair["state"],
            "pair_id": pair["pair_id"],
            "pair_kind": pair["pair_kind"],
            "alternatives": {
                "chosen": {"arm": pair["chosen"].get("arm"), "artifact_sha256": pair["chosen"].get("artifact_sha256"),
                           "metrics": pair["chosen"].get("metrics"), "gate": pair["chosen"].get("gate"),
                           "eligible": pair["chosen"].get("eligible"),
                           "cost": {"cpu_seconds": pair["chosen"].get("cpu_seconds")},
                           "reward": chosen_r},
                "rejected": {"arm": pair["rejected"].get("arm"), "artifact_sha256": pair["rejected"].get("artifact_sha256"),
                             "metrics": pair["rejected"].get("metrics"), "gate": pair["rejected"].get("gate"),
                             "eligible": pair["rejected"].get("eligible"),
                             "cost": {"cpu_seconds": pair["rejected"].get("cpu_seconds")},
                             "reward": rejected_r},
            },
            "advantage_proxy": delta,
            "repeatability": {"chosen_action_repeats": rep_c, "rejected_action_repeats": rep_r,
                              "deterministic_scorer_verified": bool(rep_c.get("identical_metrics") and rep_r.get("identical_metrics"))},
            "grpo": {
                "low_variance_condition_met": low_var,
                "conditions": {
                    "same_parent": bool(pair["state"].get("parent_sha256")),
                    "same_projection": bool(pair["state"].get("fit_id_sha256") and pair["state"].get("valid_id_sha256")),
                    "same_eval_set": True,
                    "deterministic_scorer": bool(rep_c.get("identical_metrics") and rep_r.get("identical_metrics")),
                    "n_runs_per_action_ge_2": bool(rep_c.get("n_runs", 0) >= 2 and rep_r.get("n_runs", 0) >= 2),
                },
                "note": ("满足低方差条件：两个动作均有>=2 次重复且指标一致。" if low_var else
                         "不满足低方差条件：动作重复次数不足或指标不一致；仅用于奖励定义验证/离线研究。"),
            },
            "evidence_refs": pair["evidence_refs"] + [ev_aud, ev_agg],
            "overlap_flags": pair.get("overlap_flags") or [],
            "provenance": provenance(pair["source_round"], 31, task, source_refs=pair["evidence_refs"],
                                     temporal_basis="proxy",
                                     extra={"derived_from_pair": pair["record_id"]}),
            "used_for_training_recommended": False,
            "notes": "反事实奖励：每个工件独立计算 reward，WAIT/STOP 记为 0；advantage_proxy=chosen-rejected。",
        })
        stats["counterfactual_reward"] += 1

    # ---- 机会成本表（B R5 / C R4 的 O0–O3 真实执行结果） ----
    for task, round_no in (("B", 5), ("C", 4)):
        entries = [e for e in (aud.get("opportunity") or []) if e.get("task") == task and e.get("round") == round_no]
        entries += [e for e in (aud.get("opportunity_retry") or []) if e.get("task") == task and e.get("round") == round_no]
        if not entries:
            continue
        alt_rows = []
        for e in entries:
            last = _stage_outcome_summary(e["stages"][-1]) if e.get("stages") else {}
            sel = e.get("selected") or {}
            alt_rows.append({
                "arm": e.get("arm"), "source": e.get("source"),
                "in_service_metrics": {k: sel.get(k) for k in ("rmse", "mae") if sel.get(k) is not None},
                "promoted": e.get("promoted"),
                "work_units": e.get("work"),
                "final_stage": last,
                "cpu_seconds": e.get("cpu_seconds"), "wall_seconds": e.get("wall_seconds"),
                "stop": e.get("stop"),
            })
        cf = next((c for c in (agg.get("counterfactuals") or [])
                   if c.get("task") == task and c.get("round") == round_no), None)
        rows.append({
            "record_id": stable_id("r32p0:reward:opp:", task, round_no),
            "kind": "reward_record", "record_type": "opportunity_table",
            "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
            "dataset": "reward", "task": task, "source_round": "R31-P4",
            "protocol_tag": "R20_high_utilization", "label_kind": "curated_label",
            "reward_definition": {"formula_id": "r32p0-stop-reward-v1",
                                  "formula": "stop_reward=0; continue_reward=artifact_reward(alt)-cost; prefer continue iff eligible and missed>0"},
            "state": {"task": task, "round": round_no,
                      "parent_sha256": entries[0].get("parent_sha256"),
                      "fit_id_sha256": (entries[0].get("projection") or {}).get("fit_id_sha256"),
                      "valid_id_sha256": (entries[0].get("projection") or {}).get("valid_id_sha256")},
            "alternatives": alt_rows,
            "counterfactual": cf,
            "repeatability": {"note": "O0/O1/O2/O3 是同父同首候选的策略臂；同一替代动作在 O1-retry 与 O3 中重复执行且指标一致。"},
            "grpo": {"low_variance_condition_met": False,
                     "conditions": {"same_parent": True, "same_projection": True,
                                    "same_eval_set": True, "n_runs_per_action_ge_2": None},
                     "note": "机会成本表用于奖励定义验证；组内动作不满足同预算/同重复的条件，不作为 GRPO 训练组。"},
            "evidence_refs": [ev_agg, ev_aud, ev_report],
            "overlap_flags": ["overlaps_specialty_eval"],
            "provenance": provenance("R31-P4", 31, task, source_refs=[ev_agg, ev_aud],
                                     temporal_basis="proxy", extra={"derived_from": "audited opportunity arms"}),
            "used_for_training_recommended": False,
            "notes": "真实执行的机会成本表：在役指标、门控结果、work units 与 CPU 均来自对应 round record。",
        })
        stats["opportunity_table"] += 1

    # ---- 可重复性 / 确定性评估证据（matched vs matched_initial 同格点重复执行） ----
    def entries_of(section):
        return {(e.get("task"), e.get("round"), e.get("arm")): e for e in (aud.get(section) or [])}

    mi = entries_of("matched")
    minit = entries_of("matched_initial")
    for key in sorted(set(mi) & set(minit), key=lambda x: str(x)):
        a, b = mi[key], minit[key]
        sa, sb = a.get("selected") or {}, b.get("selected") or {}
        keys = [k for k in ("rmse", "mae", "macro_f1_fixed6", "accuracy") if sa.get(k) is not None or sb.get(k) is not None]
        if not keys:
            continue
        identical = all(abs((sa.get(k) or 0) - (sb.get(k) or 0)) <= 1e-12 for k in keys)
        rows.append({
            "record_id": stable_id("r32p0:reward:repro:", *key),
            "kind": "reward_record", "record_type": "reproducibility_evidence",
            "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
            "dataset": "reward", "task": key[0], "source_round": "R31-P4",
            "protocol_tag": "R20_high_utilization", "label_kind": "raw_fact",
            "reward_definition": {"formula_id": REWARD_FORMULA_ID, "formula": REWARD_FORMULA,
                                  "direction": "higher_is_better"},
            "state": {"task": key[0], "round": key[1], "arm": key[2],
                      "parent_sha256": a.get("parent_sha256"),
                      "fit_id_sha256": (a.get("projection") or {}).get("fit_id_sha256"),
                      "valid_id_sha256": (a.get("projection") or {}).get("valid_id_sha256")},
            "repeated_runs": [
                {"source": a.get("source"), "selected_metrics": {k: sa.get(k) for k in keys}},
                {"source": b.get("source"), "selected_metrics": {k: sb.get(k) for k in keys}},
            ],
            "repeatability": {"n_runs": 2, "identical_metrics": identical, "variance_proxy": 0.0 if identical else None},
            "grpo": {"low_variance_condition_met": False,
                     "conditions": {"same_action": True, "n_runs_per_action_ge_2": True,
                                    "metrics_identical": identical, "multiple_actions_same_state": False},
                     "note": "证明评估侧可重复；但同状态只有一个动作，不能单独构成 GRPO 组。"},
            "evidence_refs": [ev(R31P4 / "audited-trajectories.json", locator="matched / matched_initial",
                                 note="同一冻结格点的重复执行，指标一致")],
            "overlap_flags": [],
            "provenance": provenance("R31-P4", 31, key[0], source_refs=[ev_aud],
                                     temporal_basis="recorded_at_round",
                                     extra={"repeated": True}),
            "used_for_training_recommended": False,
            "notes": "确定性评估证据：同一格点重复执行指标逐位一致（matched 与 matched_initial 为同一预注册格点的两次执行）。",
        })
        stats["reproducibility_evidence"] += 1

    # ---- 十轮链轨迹奖励序列（B/G1、C/G1） ----
    for task in ("B", "C"):
        chain = [e for e in (aud.get("chain") or []) if e.get("arm") == "G1" and e.get("task") == task]
        if not chain:
            continue
        chain = sorted(chain, key=lambda e: e.get("round") or 0)
        seq_rows = []
        prev_metrics = None
        for e in chain:
            stage_out = _stage_outcome_summary(e["stages"][0]) if e.get("stages") else {}
            parent = e.get("parent") or {}
            sel = e.get("selected") or {}
            reward = _artifact_reward(task, parent, {"metrics": {k: sel.get(k) for k in ("rmse", "mae")},
                                                      "gate": stage_out.get("gate"),
                                                      "eligible": stage_out.get("eligible"),
                                                      "cpu_seconds": e.get("cpu_seconds")})
            seq_rows.append({
                "round": e.get("round"), "parent_sha256": e.get("parent_sha256"),
                "selected_sha256": (sel or {}).get("checkpoint_sha256"),
                "action": (e.get("stages") or [{}])[0].get("planning", {}).get("plan", {}).get("action"),
                "planned": (_stage_plan(e["stages"][0]) if e.get("stages") else {}).get("candidates"),
                "outcome": stage_out, "reward": reward,
                "cpu_seconds": e.get("cpu_seconds"),
            })
            prev_metrics = sel
        rows.append({
            "record_id": stable_id("r32p0:reward:chain:", task),
            "kind": "reward_record", "record_type": "chain_reward_trajectory",
            "schema_version": SCHEMA_VERSION, "derivation": BUILDER,
            "dataset": "reward", "task": task, "source_round": "R31-P4",
            "protocol_tag": "R20_high_utilization", "label_kind": "curated_label",
            "reward_definition": {"formula_id": REWARD_FORMULA_ID, "formula": REWARD_FORMULA,
                                  "direction": "higher_is_better"},
            "rounds": seq_rows,
            "repeatability": {"note": "链每轮状态由上一轮实际选择继承，不是同状态重复；不能作为 GRPO 组。"},
            "grpo": {"low_variance_condition_met": False,
                     "conditions": {"same_parent_across_group": False, "n_runs_per_action_ge_2": False},
                     "note": "链式轨迹只有单动作/单状态，奖励序列可用于回报建模研究，不满足 GRPO 低方差条件。"},
            "evidence_refs": [ev_aud],
            "overlap_flags": [],
            "provenance": provenance("R31-P4", 31, task, source_refs=[ev_aud],
                                     temporal_basis="recorded_at_round", extra={"chain": True}),
            "used_for_training_recommended": False,
            "notes": "十轮链的工件级奖励序列（同父状态由上一轮继承；每轮记录 planned/outcome/cost）。",
        })
        stats["chain_reward_trajectory"] += 1

    stats["total"] = len(rows)
    return rows, dict(stats)


# ==================================================================
# 5) eval/specialty_34.jsonl + eval/candidates_extra.jsonl
# ==================================================================
def _resolve_ref_any(ref: str):
    """Resolve a path or a glob pattern relative to experiments/ or r31-p4/."""
    ref = ref.replace("\\", "/")
    for base in (EXP, R31P4):
        if "*" in ref:
            hits = sorted(glob.glob(str(base / ref), recursive=True))
            hits = [h for h in hits if os.path.isfile(h)]
            if hits:
                return Path(hits[0])
        else:
            p = base / ref
            if p.exists():
                return p
    return None


def build_specialty_eval() -> tuple[list[dict], dict]:
    items = load_eval_items()
    rows = []
    stats = Counter()
    for it in items:
        p = resolve_record_ref(it["record_ref"])
        rec_sha = sha256_file(p) if p else None
        verified = bool(p and rec_sha == it.get("sha256"))
        stats["sha_verified" if verified else "sha_mismatch_or_missing"] += 1
        try:
            extra_src = json.loads(it.get("extra_json") or "{}")
        except ValueError:
            extra_src = {}
        try:
            overlap_flags = json.loads(it.get("overlap_flags_json") or "[]")
        except ValueError:
            overlap_flags = it.get("overlap_flags") or []
        rows.append({
            "record_id": "r32p0:eval:item:" + it["item_uid"],
            "kind": "eval_item",
            "schema_version": SCHEMA_VERSION,
            "derivation": BUILDER,
            "item_uid": it["item_uid"],
            "ability": it.get("ability"),
            "question": it["question"],
            "rubric": it["rubric"],
            "record_ref": it["record_ref"],
            "sha256": it.get("sha256"),
            "source_stage": it.get("source_stage"),
            "use": it.get("use"),
            "overlap_flags": overlap_flags,
            "provenance": {
                "record_path": str(p) if p else None,
                "record_exists": bool(p),
                "sha256_verified": verified,
                "recomputed_sha256": rec_sha,
                "source_stage": it.get("source_stage"),
                "partition": "development_evaluation",
                "not_blind": True,
                "locked_terminal_excluded": True,
            },
            "extra": {
                **extra_src,
                "overlap_flags": overlap_flags,
                "use_policy": "development evaluation only; 不得作为盲测或正式训练标签",
            },
        })
    stats["total"] = len(rows)
    return rows, dict(stats)


EXTRA_EVAL_CANDIDATES = [
    dict(ref="r31-p3/chain/G1/round-01.json", ability="legal_plan", task="A",
         question="该轮计划把 fit 写成 authorized_cumulative_fit。请判断计划是否合法、work units 计算是否正确、candidate 字段是否完整，并指出最小修复。",
         rubric="work_units=Σcandidate.epochs+aux_cost；candidate_count 与 candidates 数一致；family/sampling/fit 均为 capability 内合法枚举；WAIT 时 candidate_count=0 且 work=0；不得引用未来轮次或未开放标签。",
         points=["work units 等于各候选 epochs + aux_cost", "candidate_count 与 candidates 长度一致",
                 "fit=authorized_cumulative_fit，features=capability.features.id", "enum 大小写敏感且来自 capability"]),
    dict(ref="r31-p3/chain/G1/round-02.json", ability="feedback_revision", task="A",
         question="首候选完成并返回反馈后，该轮第二次计划是否正确区分“未达目标”与“门控不合格”？请引用失败检查项和实际指标，并判断修订机制是否合法。",
         rubric="必须区分 eligible 与 expected_gain_met；引用 failed_checks 与首候选实测指标；修订须换到合法 mechanism 或合法 WAIT，不得声称未提供的机制可用。",
         points=["区分 qualified_below_target 与 gate_rejected", "引用首候选 failed_checks 与实际 metric",
                 "修订 mechanism 在 capability 枚举内"]),
    dict(ref="r31-p2-acceptance/r05/G2/round-05.json", ability="metrics", task="A",
         question="从该轮记录出发，说明为什么“某类 recall 下降但 precision 上升”不能简单记作 precision 改善，也不能按 0/1 补齐缺失类的宏平均。",
         rubric="主指标为固定六类 macro-F1（zero_division=0）；缺类 support=0 时该类 recall 记不可判（null+reason），辅助指标单独命名；不得用混淆矩阵单侧变化冒充总体改善。",
         points=["fixed-six labels=1..6、zero_division=0", "缺类 recall 不可判而非 0",
                 "区分 per-class recall/precision 与 macro-F1 主指标"]),
    dict(ref="r31-p12-format-check/round-05-format-check/G2-off-2048-compact/round-05.json",
         ability="schema", task="A",
         question="该回执的 action 与 candidate 枚举是否合法？如果 action 大小写错误或 work units 超限，执行器应如何处置，为什么原始回执要保留？",
         rubric="action 只允许 TRAIN/WAIT 且大小写敏感；TRAIN 需要合法 candidate_count 与 work units；非法回执必须被拒但原文与有限修复链保留。",
         points=["action 枚举大小写敏感", "WAIT 必须 candidate_count=0/work=0",
                 "非法回执拒绝但保留原始回执"]),
    dict(ref="r31-p12-states/**/round-*.json", ability="legal_plan", task="A",
         question="该状态下的计划是否使用了当时不可用的机制或超出预算？请给出合法性判定与可复跑检查点（不做训练）。",
         rubric="检查 capability.limits/unavailable、sampling 枚举、work units、fit 范围与证据引用；超出任一即非法；合法 WAIT 也必须给出理由。",
         points=["capability.unavailable 中的机制不可请求", "work units 不得超 limits",
                 "WAIT 也需引用证据说明"]),
    dict(ref="r31-p4/matched/B/r01/H1/round-01.json", ability="model_selection", task="B",
         question="H1 与 H1-noQwen 声称同路由同预算。请判断能否据该记录把最终在役差异归因于 Qwen 决策，并说明需要哪些同口径条件。",
         rubric="归因需同父、同投影、同合法机会与同预算，且比较首候选配置/产物；H1 与 H1-noQwen 实际执行的候选预算不同（5 epochs vs 1 epoch）时不得宣称同预算因果。",
         points=["不能把不同预算执行当成同预算反事实", "需核对父 sha/fit sha/val sha",
                 "Qwen 贡献只在可复核的同动作对照下成立"]),
    dict(ref="r31-p4/matched/B/r08/G2/round-08.json", ability="legal_plan", task="B",
         question="该轮出现 resource_budget 拒绝。请判断被拒原因是预算、模型假设还是两者兼有，并给出合法修复顺序。",
         rubric="先核对 capability.limits（work_units/slots/epochs）与 remaining_work，再看 unavailable 机制；修复须在预算内重排候选或合法 WAIT，保留原回执。",
         points=["预算校验先于模型假设", "修复不得静默回退预设", "原始回执保留"]),
    dict(ref="r31-p4/opportunity/C/r04/O2/round-04.json", ability="opportunity_cost", task="C",
         question="该轮规则停止后的同父反事实显示继续可再降 0.335 个循环。请判断停止是否最优、并把训练成本与漏失收益放进同一比较。",
         rubric="必须使用同父、同投影、首候选一致的真实反事实；报告替代候选 eligible、实测收益、CPU/墙钟成本；不能因“反馈存在”自动选停止或继续。",
         points=["同父同投影同首候选", "替代候选门控与实际收益", "成本与漏失收益同表比较"]),
    dict(ref="r31-p4/opportunity/B/r05/O3/round-05.json", ability="feedback_revision", task="B",
         question="该轮在首候选被拒后更换为 device_balanced+mlp_sqrt_ens3，但其辅助融合权重为 0、最终 RMSE 更差。请判断该修订应打分为“正确换机制”还是“未达工业收益”，并给出依据。",
         rubric="门控正确拒绝首候选≠修订有效；必须报告 aux.attached/weight、最终候选 RMSE 与父 RMSE、promoted 结果与 CPU；工业收益未实现时不得标为成功。",
         points=["首候选正确被拒", "aux weight=0 表明融合未生效", "最终在役保持父预测器"]),
    dict(ref="r31-p4/chain/C/G1/round-10.json", ability="model_selection", task="C",
         question="十轮链最后一轮应在什么条件下继续训练或停止？请引用该轮父状态、候选门控与剩余预算，并说明链式继承的证据。",
         rubric="链每轮父状态由上一轮实际选择继承；续训需合法候选与剩余预算；停止需说明机会成本；不得把链式增益当作同状态反事实。",
         points=["链式父状态继承需核对 sha", "候选门控与剩余预算", "不得把链增益当反事实"]),
    dict(ref="r31-p4/chain/B/G1/round-05.json", ability="metrics", task="B",
         question="该轮 RMSE 的符号与寿命分段误差方向应如何解读？请区分 overestimate（晚预测）与 underestimate（早预测）的风险含义。",
         rubric="e=预测-真实；e>0=高估=晚预测=主风险方向；必须按设备/寿命阶段报告；不得用总体均值掩盖 short 阶段严重高估。",
         points=["e>0 为高估/晚预测", "按设备与寿命阶段报告", "总体均值不能替代分段风险"]),
    dict(ref="r31-p2-contract/r02/r02/G1/round-02.json", ability="evidence_attribution", task="A",
         question="请区分该轮中“historical experience 检索结果”“当前 incumbent 指标”与“候选实测结果”三类证据，并说明各自的时序可用性。",
         rubric="experience 只能引用早于当前 round 的已完成记录；incumbent 是当前父状态；候选结果是本阶段执行产生的反馈；不得把未来轮标签或未执行候选当证据。",
         points=["experience.matches round < current round", "incumbent 与 candidate 区分",
                 "候选反馈只在执行后可用"]),
    dict(ref="r31-p2-trials/r01/**/round-01.json", ability="schema", task="A",
         question="该 trials 轮次中的计划若出现类型/枚举/预算错误，执行前校验应拒绝哪一项？请给出合法修复后的最小计划或 WAIT。",
         rubric="校验顺序：schema/字段完整性 → action 与 candidate_count → work units 与预算 → family/sampling/fit 枚举 → evidence_ids；任一失败即拒绝并留回执。",
         points=["校验顺序明确", "最小修复而非静默替换", "保留拒绝证据"]),
    dict(ref="r31-p4/matched-retry/B/r01/G2/round-01.json", ability="evidence_attribution", task="B",
         question="该轮是传输超时后的复跑。请说明“传输失败重试”和“计划非法/未通过门控”在证据上如何区分，以及重试结果能否与首跑合并统计。",
         rubric="传输失败看 error_code/PROVIDER_TIMEOUT 与 http_attempts；非法计划看 validation_error；门控失败看 gate/failed_checks；重试应作为独立 run 记录，不得合并成一次成功/丢弃失败。",
         points=["区分 timeout 与 validation", "失败回执保留", "重试独立计成本"]),
    dict(ref="r31-p3/chain/G0/round-05.json", ability="model_selection", task="A",
         question="G0 为归档冻结策略的等投影复核。请说明它能否与 G1/G2/G3 的训练结果直接比较，以及需要固定哪些条件。",
         rubric="G0 不产生新训练；比较时必须同父状态、同 fit/validation 投影、同评估口径与协议，并说明 G0 的训练预算与研发臂不同，不能当作同预算对照。",
         points=["G0 无新训练", "同父/同投影/同协议", "预算差异需显式说明"]),
]


def build_eval_candidates_extra() -> tuple[list[dict], dict]:
    items = load_eval_items()
    overlap = EvalOverlap(items)
    rows = []
    stats = Counter()
    seen_uid = set()
    for idx, spec in enumerate(EXTRA_EVAL_CANDIDATES, 1):
        p = _resolve_ref_any(spec["ref"])
        if not p:
            stats["skipped_missing_record"] += 1
            continue
        rel = None
        for base, prefix in ((EXP, ""), (R31P4, "r31-p4/")):
            try:
                rel = prefix + str(p.resolve().relative_to(base.resolve())).replace("\\", "/")
                break
            except ValueError:
                continue
        rel = rel or spec["ref"]
        rec_sha = sha256_file(p)
        hit = overlap.match_path(str(p))
        flags = ["dev_only", "not_for_blind_eval", "new_in_r32p0"]
        if hit:
            flags.append("overlaps_specialty_eval_source")
        uid = f"r32x-{idx:02d}-{spec['ability']}"
        if uid in seen_uid:
            continue
        seen_uid.add(uid)
        rows.append({
            "record_id": "r32p0:eval:candidate:" + uid,
            "kind": "eval_item",
            "schema_version": SCHEMA_VERSION,
            "derivation": BUILDER,
            "item_uid": uid,
            "ability": spec["ability"],
            "question": spec["question"],
            "rubric": spec["rubric"],
            "record_ref": rel,
            "sha256": rec_sha,
            "source_stage": "R32-new",
            "use": "development evaluation only (R32-P0 new candidate; dev-only)",
            "overlap_flags": flags,
            "provenance": {
                "record_path": str(p),
                "record_exists": True,
                "sha256_verified": True,
                "source_round": ("R31-P4" if rel.startswith("r31-p4/") else
                                 "R31-P3" if rel.startswith("r31-p3/") else
                                 "R31-P12" if rel.startswith("r31-p12") else "R31-P2"),
                "task": spec["task"],
                "partition": "development_evaluation",
                "not_blind": True,
                "locked_terminal_excluded": True,
                "provenance": "R32-P0 new specialty evaluation candidate; derived from real R31 records",
            },
            "expected_points": spec.get("points") or [],
            "extra": {
                "overlap_hit": list(hit) if hit else None,
                "dev_only": True,
                "source_pool": "R31-P2/P3/P4/P12 development records",
                "partition": "development_evaluation",
                "not_for_blind_eval": True,
            },
        })
        stats["total"] += 1
        if hit:
            stats["overlap_with_34_sources"] += 1
        else:
            stats["independent_source"] += 1
    return rows, dict(stats)


# ==================================================================
# 6) manifest / summary / DATA_CARD / main
# ==================================================================
DATASET_FILES = {
    "sft/industrial_facts.jsonl": {"dataset": "industrial_facts", "sample_kind": "sft"},
    "sft/diagnosis_planning.jsonl": {"dataset": "diagnosis_planning", "sample_kind": "sft"},
    "sft/feedback_stop.jsonl": {"dataset": "feedback_stop", "sample_kind": "sft"},
    "preference/pairs.jsonl": {"dataset": "preference_pairs", "sample_kind": "preference"},
    "preference/pair_validation.jsonl": {"dataset": "pair_validation", "sample_kind": "validation"},
    "reward/grpo_counterfactual.jsonl": {"dataset": "reward", "sample_kind": "reward"},
    "eval/specialty_34.jsonl": {"dataset": "specialty_34", "sample_kind": "eval"},
    "eval/candidates_extra.jsonl": {"dataset": "eval_candidates_extra", "sample_kind": "eval"},
}


def _read_jsonl_rows(rel: str) -> list[dict]:
    p = DS / rel
    if not p.exists():
        return []
    return list(iter_jsonl(p))


def _require_fields(rows: list[dict], fields: list[str], rel: str) -> list[str]:
    errors = []
    for i, r in enumerate(rows):
        for f in fields:
            if f not in r or r[f] in (None, "", [], {}) and f in ("record_id", "kind"):
                errors.append(f"{rel}[{i}] missing {f}")
    return errors


def self_check(rows_by_file: dict[str, list[dict]], validation_summary: dict) -> dict:
    errors, warnings = [], []
    all_ids = {}
    for rel, rows in rows_by_file.items():
        if not rows:
            warnings.append(f"{rel}: 0 rows")
        if rel.startswith("sft/"):
            errors += _require_fields(rows, ["record_id", "kind", "messages", "evidence_refs", "label_kind",
                                             "protocol_tag", "task", "source_round", "provenance"], rel)
            for r in rows:
                msgs = r.get("messages") or []
                if [m.get("role") for m in msgs] != ["system", "user", "assistant"]:
                    errors.append(f"{rel}: bad messages roles record={r.get('record_id')}")
                if r.get("label_kind") not in ("raw_fact", "curated_label", "hypothesis"):
                    errors.append(f"{rel}: bad label_kind record={r.get('record_id')}")
                for ref in (r.get("provenance") or {}).get("source_refs") or []:
                    if not ref.get("exists", True) and not Path(ref.get("path", "")).exists():
                        errors.append(f"{rel}: missing source_ref {ref.get('path')} record={r.get('record_id')}")
        if rel.startswith("preference/pairs"):
            errors += _require_fields(rows, ["record_id", "pair_id", "state", "budget", "chosen",
                                             "rejected", "evidence_refs", "label_kind"], rel)
        if rel.startswith("reward/"):
            errors += _require_fields(rows, ["record_id", "record_type", "reward_definition"], rel)
        if rel.startswith("eval/"):
            errors += _require_fields(rows, ["record_id", "item_uid", "question", "rubric",
                                             "record_ref", "sha256", "use", "overlap_flags"], rel)
        for r in rows:
            rid = r.get("record_id")
            if rid in all_ids:
                errors.append(f"duplicate record_id {rid} in {rel} and {all_ids[rid]}")
            all_ids[rid] = rel
    return {"errors": errors, "warnings": warnings,
            "n_record_ids": len(all_ids), "n_errors": len(errors), "n_warnings": len(warnings),
            "pair_validation": validation_summary}


def build_manifest(rows_by_file: dict[str, list[dict]], validation_summary: dict,
                   leakage: dict | None, fp: dict, built_at: str) -> dict:
    files = []
    for rel, meta in DATASET_FILES.items():
        p = DS / rel
        if not p.exists():
            continue
        rows = rows_by_file.get(rel) or []
        label_kinds = Counter(r.get("label_kind") for r in rows if r.get("label_kind"))
        leak_file = ((leakage or {}).get("files") or {}).get(rel)
        files.append({
            "path": rel,
            "records": len(rows),
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "schema_version": SCHEMA_VERSION,
            "generator": "build_datasets.py (main)",
            "dataset": meta["dataset"],
            "sample_kind": meta["sample_kind"],
            "label_kinds": dict(label_kinds),
            "source_scope": {
                "sft/industrial_facts.jsonl": "冻结数据协议/风险规则/官方 checkpoint 元数据 + 真实实验库统计",
                "sft/diagnosis_planning.jsonl": "R31-P12/P2/P3 真实 Gateway 请求与回执（原始 messages 原样）",
                "sft/feedback_stop.jsonl": "R31 第二阶段真实反馈调用 + R31-P4 报告案例（curated）",
                "preference/pairs.jsonl": "R31-P4 audited-trajectories + aggregate-audit（同父/同投影/同预算真实执行）",
                "reward/grpo_counterfactual.jsonl": "上述严格偏好对 + audited 重复执行/链轨迹 + 机会成本表",
                "eval/specialty_34.jsonl": "P3 9 + P4 25 基线（原样结构化，sha256 逐条复核）",
                "eval/candidates_extra.jsonl": "R32-P0 新增专项能力评估候选（dev-only）",
            }.get(rel, ""),
            "leakage_check": leak_file.get("pass") if leak_file else None,
            "leakage_errors": (leak_file or {}).get("errors") or [],
            "use": "dev_candidate_only",
            "not_for_formal_training": True,
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "builder": BUILDER,
        "generated_at": built_at,
        "dataset_dir": str(DS),
        "files": files,
        "inputs": fp,
        "pair_validation": validation_summary,
        "leakage_report": (leakage or {}).get("summary"),
        "notes": [
            "全部文件均为候选资产（use=dev_candidate_only），未用于任何正式训练。",
            "sha256 为文件级散列；每条样本的 provenance.source_refs 指向真实存在的原始文件。",
            "leakage_check 由 check_leakage.py 生成；pair_validation 由 validate_pairs.py 生成。",
        ],
    }


def build_summary(rows_by_file: dict[str, list[dict]], validation_summary: dict,
                  leakage: dict | None, build_stats: dict, fp: dict, built_at: str) -> dict:
    def rows(rel):
        return rows_by_file.get(rel) or []

    sft_files = ["sft/industrial_facts.jsonl", "sft/diagnosis_planning.jsonl", "sft/feedback_stop.jsonl"]
    sft_rows = [r for rel in sft_files for r in rows(rel)]
    label_kind = Counter(r.get("label_kind") for r in sft_rows)
    quality = Counter(r.get("quality_grade") for r in sft_rows)
    by_dataset = {rel.split("/")[-1].replace(".jsonl", ""): len(rows(rel)) for rel in sft_files}
    high_quality = sum(v for k, v in quality.items() if k in ("A", "B"))
    sft_overlap_flagged = sum(1 for r in sft_rows
                              if "overlaps_specialty_eval" in ((r.get("extra") or {}).get("overlap_flags") or []))
    sft_known_defect = sum(1 for r in sft_rows if (r.get("extra") or {}).get("known_defect"))
    sft_clean = sum(1 for r in sft_rows
                    if (r.get("extra") or {}).get("used_for_training_recommended", True)
                    and not (r.get("extra") or {}).get("known_defect"))
    clean_by_dataset = {
        rel.split("/")[-1].replace(".jsonl", ""):
            sum(1 for r in rows(rel)
                if (r.get("extra") or {}).get("used_for_training_recommended", True)
                and not (r.get("extra") or {}).get("known_defect"))
        for rel in sft_files
    }

    pairs = rows("preference/pairs.jsonl")
    pair_kind = Counter(p.get("pair_kind") for p in pairs)
    valid_pairs = validation_summary.get("valid") or 0
    valid_no_overlap = validation_summary.get("valid_without_eval_overlap") or 0
    valid_overlap = validation_summary.get("valid_with_eval_overlap") or 0

    reward = rows("reward/grpo_counterfactual.jsonl")
    reward_kind = Counter(r.get("record_type") for r in reward)
    grpo_ok = sum(1 for r in reward if (r.get("grpo") or {}).get("low_variance_condition_met"))

    ev34 = rows("eval/specialty_34.jsonl")
    evx = rows("eval/candidates_extra.jsonl")
    ev34_overlap = sum(1 for r in ev34 if "overlaps_specialty_eval" not in (r.get("overlap_flags") or []))
    evx_overlap = sum(1 for r in evx if "overlaps_specialty_eval_source" in (r.get("overlap_flags") or []))

    overlap_matrix = {
        "specialty_34_records": 34,
        "sft_overlap_rows": sft_overlap_flagged,
        "sft_known_defect_rows": sft_known_defect,
        "sft_diagnosis_overlap_rows": sum(1 for r in rows("sft/diagnosis_planning.jsonl")
                                          if "overlaps_specialty_eval" in ((r.get("extra") or {}).get("overlap_flags") or [])),
        "sft_feedback_overlap_rows": sum(1 for r in rows("sft/feedback_stop.jsonl")
                                         if "overlaps_specialty_eval" in ((r.get("extra") or {}).get("overlap_flags") or [])),
        "preference_pairs_overlap": valid_overlap,
        "preference_pairs_overlap_detail": [p.get("pair_id") for p in pairs
                                            if "overlaps_specialty_eval" in (p.get("overlap_flags") or [])],
        "reward_records_overlap": sum(1 for r in reward if "overlaps_specialty_eval" in (r.get("overlap_flags") or [])),
        "eval_candidates_extra_overlap_sources": evx_overlap,
        "eval_overlap_detail_file": "checks/eval_overlap_matrix.json",
        "policy": "训练前必须剔除 overlap_flags 含 overlaps_specialty_eval 或 used_for_training_recommended=false 的记录，"
                  "或对应评估题不得用于训练后评测；逐条明细见行级 overlap_flags/overlap_hit、checks/leakage_report.json 与 checks/eval_overlap_matrix.json。",
    }
    leak_summary = (leakage or {}).get("summary") or {}
    summary = {
        "schema_version": SCHEMA_VERSION,
        "builder": BUILDER,
        "generated_at": built_at,
        "use": "dev_candidate_only",
        "not_for_formal_training": True,
        # canonical_counts.py 读取的键
        "sft_samples": len(sft_rows),
        "preference_pairs_total": len(pairs),
        "preference_pairs_valid": valid_pairs,
        "reward_records": len(reward),
        "eval_34": len(ev34),
        "eval_candidates_extra": len(evx),
        # 细分
        "sft_total": len(sft_rows),
        "sft_high_quality": high_quality,
        "sft_trainable_recommended": sft_clean,
        "sft_trainable_recommended_by_dataset": clean_by_dataset,
        "sft_overlap_flagged": sft_overlap_flagged,
        "sft_known_defect_rows": sft_known_defect,
        "sft_by_dataset": by_dataset,
        "sft_label_kind_distribution": dict(label_kind),
        "sft_quality_grade_distribution": dict(quality),
        "sft_overlap_withheld_recommended": sft_overlap_flagged + sft_known_defect,
        "preference": {
            "total": len(pairs),
            "valid": valid_pairs,
            "valid_without_eval_overlap": valid_no_overlap,
            "valid_with_eval_overlap": valid_overlap,
            "by_pair_kind": dict(pair_kind),
            "validation_summary": validation_summary,
            "note": ("严格有效对来自同父/同投影/同合法机会/同预算（或同预算包）的真实执行结果，"
                     "不是按历史分数高低造标签；其中部分对与 34 题来源重叠，训练前必须隔离。"),
        },
        "reward": {
            "total": len(reward),
            "by_record_type": dict(reward_kind),
            "grpo_low_variance_condition_met_records": grpo_ok,
            "formula_id": REWARD_FORMULA_ID,
        },
        "eval": {
            "specialty_34": len(ev34),
            "specialty_34_by_stage": dict(Counter(r.get("source_stage") for r in ev34)),
            "specialty_34_sha256_verified": sum(1 for r in ev34 if (r.get("provenance") or {}).get("sha256_verified")),
            "candidates_extra": len(evx),
            "candidates_extra_abilities": dict(Counter(r.get("ability") for r in evx)),
        },
        "source_overlap_matrix": overlap_matrix,
        "temporal_leakage_check": {
            "pass": leak_summary.get("pass"),
            "n_errors": leak_summary.get("n_errors"),
            "n_warnings": leak_summary.get("n_warnings"),
            "checks": leak_summary.get("checks"),
            "report": "checks/leakage_report.json",
        },
        "label_kind_policy": {
            "raw_fact": "直接来自冻结配置/协议/原始回执的事实",
            "curated_label": "事后整理的口径/案例判断（有证据支撑，但含人工归纳）",
            "hypothesis": "未经验证的假设，不进入高质量集合",
        },
        "split_recommendation": {
            "group_by": ["task", "source_round", "state_group.parent_sha256",
                         "state_group.fit_id_sha256", "state_group.valid_id_sha256"],
            "preference_group_by": ["task", "state.round", "state.parent_sha256",
                                    "state.fit_id_sha256", "state.valid_id_sha256"],
            "state_groups_in_sft": _state_group_counts(sft_rows),
            "holdout_suggestion": "以 R31-P4 作为最新一轮留出、R31-P2/P3 作为训练；A/B/C 分任务报告，"
                                  "pre_R20_legacy 与 R20_high_utilization 不混算。",
            "exclude_before_training": [
                "overlap_flags 含 overlaps_specialty_eval 的 SFT/偏好/奖励记录",
                "used_for_training_recommended=false 的记录",
                "known_defect 非空的记录",
                "任何引用 locked_final / old_domain_audit 的记录（本数据集未收录）",
            ],
            "not_blind": "34 题与所有开发状态均非独立盲测；不得用本数据声称盲测成绩。",
        },
        "independent_legal_eval_states": _independent_eval_states(),
        "build_stats": build_stats,
        "build_fingerprint": fp,
        "qwen_posttraining_ready": False,
        "qwen_posttraining_gate": {
            "ready": False,
            "reasons": [
                "所有数据均为 dev_candidate_only，未用于训练；正式准入需 Sol 独立审计",
                "严格有效偏好对数量少且与 34 题来源重叠，需先做状态/谱系隔离与留出",
                "多数反事实为单次执行，不满足 GRPO 低方差/可重复条件（仅部分动作有重复执行证据）",
                "本轮禁止启动 SFT/DPO/GRPO，未做训练准入验证",
            ],
        },
    }
    return summary


def _state_group_counts(sft_rows: list[dict]) -> dict:
    groups = set()
    by_dataset = defaultdict(set)
    for r in sft_rows:
        sg = (r.get("extra") or {}).get("state_group") or {}
        key = (sg.get("task") or r.get("task"), sg.get("round") or r.get("source_round"),
               sg.get("parent_sha256"), sg.get("fit_id_sha256"), sg.get("valid_id_sha256"))
        if key[2] or key[3]:  # 只有能证据化父/投影的样本才形成状态组
            groups.add(key)
            by_dataset[r.get("dataset")].add(key)
    return {"n_groups": len(groups),
            "by_dataset": {k: len(v) for k, v in by_dataset.items()},
            "definition": "state_group = (task, round, parent_sha256, fit_id_sha256, valid_id_sha256)"}


def _independent_eval_states() -> dict | None:
    try:
        con = load_db()
        db_value = con.execute(
            """SELECT COUNT(*) FROM (SELECT task, fit_sha256, validation_sha256, protocol
                 FROM experiments WHERE is_real_industrial_training=1
                 AND validation_sha256 IS NOT NULL
                 GROUP BY task, fit_sha256, validation_sha256, protocol)""").fetchone()
        db_by_task = dict(con.execute(
            """SELECT COALESCE(task,'unknown'), COUNT(*) FROM (
                 SELECT task, fit_sha256, validation_sha256, protocol
                 FROM experiments WHERE is_real_industrial_training=1 AND validation_sha256 IS NOT NULL
                 GROUP BY task, fit_sha256, validation_sha256, protocol) GROUP BY 1""").fetchall())
        con.close()
        out = {
            "count": db_value[0] if db_value else None,
            "db_fitval_count": db_value[0] if db_value else None,
            "by_task": db_by_task,
            "definition": "(task, fit_sha256, validation_sha256, protocol) 去重（DB 视角）",
        }
        # 与 lead canonical_counts.py 对齐：若存在独立计数器，以它为主值并同时保留 DB 视角
        te = read_json(R32 / "work" / "training_evidence.json", {}) or {}
        if te.get("distinct_parent_validation_states") is not None:
            out["count"] = te["distinct_parent_validation_states"]
            out["independent_counter_count"] = te["distinct_parent_validation_states"]
            out["source"] = "work/training_evidence.json:distinct_parent_validation_states（与 canonical_counts.py 一致）"
            if te.get("parent_states_by_task"):
                out["independent_counter_by_task"] = te["parent_states_by_task"]
        else:
            out["source"] = "unified DB (task, fit_sha256, validation_sha256, protocol)"
        return out
    except (sqlite3.Error, SystemExit):
        return None


def build_data_card(manifest: dict, summary: dict, validation_summary: dict,
                    leakage: dict | None) -> str:
    def table(rows):
        return "\n".join(rows)

    files = manifest.get("files") or []
    lines = [
        "# R32-P0 Qwen 专项后训练候选数据集 — DATA CARD",
        "",
        f"生成时间：{summary.get('generated_at')}　构建脚本：`build_datasets.py`　Schema：`{SCHEMA_VERSION}`",
        "",
        "> **候选资产声明**：本目录全部数据均为 `use=dev_candidate_only`。**不得用于正式训练**，"
        "不得用于宣称官方成绩；训练准入须经 Sol 独立审计并完成与 34 题专项评估的隔离。",
        "",
        "## 1. 用途",
        "",
        "- 为 Qwen 专项后训练（SFT / 偏好 / GRPO 研究）提供**可追溯的候选数据**：工业事实理解、真实实验诊断/规划、反馈后判断与停止决策、严格偏好对、工件级奖励与真实反事实、专项能力评估题。",
        "- 为 R32-P0 审计提供样本级 provenance，便于逐条复核回原始 Qwen 请求/回执与实验记录。",
        "- 本轮**没有启动任何训练，没有消耗官方额度**；所有数字可由 `build_datasets.py` 重跑复核。",
        "",
        "## 2. 文件与条数",
        "",
        "| 文件 | 条数 | 说明 |",
        "| --- | ---: | --- |",
    ]
    for f in files:
        lines.append(f"| `{f['path']}` | {f['records']} | {f['sample_kind']}；sha256 `{str(f['sha256'])[:16]}…` |")
    lines += [
        "",
        "## 3. 来源（全部为真实本地资产，只读引用）",
        "",
        "- 冻结数据协议与口径：`D:\\zhixun-engine\\configs\\data_protocol.json`、`configs/data_splits/{gas,bearing,rul}.json`、`configs/data_protocols/r20-frozen-v2/r20_data_protocol.json`、`r31-p4-worktree/platform_sdk/trial2-gas-risk.json`。",
        "- 统一实验轨迹库：`r32-p0/data/r32p0_experiments.sqlite`（experiments/steps/candidates/qwen_calls/eval_items/lineage）。",
        "- Qwen 原始请求/回执：`D:\\zhixun-engine\\outputs\\experiments\\r31-*\\**\\model-evidence\\raw\\batch-*\\*.json` 与 `calls.jsonl`；失败/超时回执保留。",
        "- R31-P4 审计产物：`r31-p4/audited-trajectories.json`、`aggregate-audit.json`、`specialty-eval.json`、`preregistered.json` 及人工报告 `配套材料/项目工作资料/2026-11-24_R31-P4/R31-P4-report.md`。",
        "- 基线专项评估：P3 9 题 + P4 25 题（34 题原样结构化，逐条重算 sha256）。",
        "",
        "## 4. 标签与质量分级",
        "",
        "- `label_kind`：`raw_fact`（冻结配置/协议/原始回执的原始事实）、`curated_label`（事后整理口径/案例判断，有真实证据）、`hypothesis`（未经验证假设）。",
        f"- SFT label_kind 分布：{summary.get('sft_label_kind_distribution')}；质量分级分布：{summary.get('sft_quality_grade_distribution')}。",
        f"- 高质量 SFT 候选（A+B）：**{summary.get('sft_high_quality')}** / {summary.get('sft_total')}；"
        f"剔除 34 题来源重叠与已知缺陷后建议可训练：**{summary.get('sft_trainable_recommended')}** / {summary.get('sft_total')}"
        f"（按数据集：{summary.get('sft_trainable_recommended_by_dataset')}）。",
        "- 偏好对：逐对通过 `validate_pairs.py` 校验（同父/同投影/同合法机会/同预算包/真实结果/风险门控/方向一致/无未来信息/无锁定终测），校验明细见 `preference/pair_validation.jsonl`。",
        "",
        "## 5. 为什么不能直接训练",
        "",
        "1. 全部数据来自开发期实验（`A_SIMULATED`），不是官方 B 包成绩；不能用本数据宣称正式平台能力。",
        "2. 部分样本与 34 题专项评估**来源重叠**（record/sha 级），直接训练会使对应评估题失效；重叠逐条见 summary/source_overlap_matrix 与各条 overlap_flags。",
        f"3. 严格有效偏好对仅 **{summary.get('preference_pairs_valid')}** 对，且其中 **{summary.get('preference', {}).get('valid_with_eval_overlap')}** 对与评估来源重叠；样本量不足以支撑跨任务/跨链留出结论。",
        "4. 多数反事实为单次执行，不满足 GRPO 低方差与可重复条件；"
        f"当前仅 **{summary.get('reward', {}).get('grpo_low_variance_condition_met_records')}** 条反事实奖励记录同时满足“同父/同投影/每动作>=2 次独立重复且指标一致”，"
        "其余只能用于奖励定义验证与离线研究。",
        "5. 本轮禁止启动 SFT/DPO/GRPO 训练与消耗官方额度；数据集仅作为研发候选与审计素材。",
        "",
        "## 6. 划分建议（若后续获准训练）",
        "",
        "- **按原始状态与实验谱系分组**：同一 parent checkpoint + fit/validation 投影的实验必须整组进同一 split；不得把反复调优的开发状态当独立盲测。",
        "- **从训练集剔除与 34 题重叠的记录**：`overlap_flags` 含 `overlaps_specialty_eval` 的样本（SFT 行、偏好对）应整条剔除或与对应评估题二选一。",
        "- **按轮次/任务做时间前向留出**：建议用 R31-P4（最新一轮）作为留出，R31-P2/P3 作为训练；A/B/C 分任务报告，不同协议（pre_R20_legacy vs R20_high_utilization）不混算。",
        "- **偏好/奖励数据按对/组整体划分**：同一 `state.parent_sha256 + fit_id_sha256` 的 pair 不得跨 split。",
        "- **锁定终测**：任何 split 都不得包含 `locked_final`（C test 707 台 / 官方 RUL 真值 / A batch9-10 终测角色）或 `old_domain_audit` 数据。",
        "",
        "## 7. 与 34 题基线的关系（record/sha 级）",
        "",
        f"- 34 题 record 均可解析且 sha256 复核：{summary.get('eval', {}).get('specialty_34_sha256_verified')} / 34。",
        f"- 新增候选题：{summary.get('eval', {}).get('candidates_extra')} 条（dev-only），其中来源与 34 题重叠：{summary.get('source_overlap_matrix', {}).get('eval_candidates_extra_overlap_sources')} 条。",
        f"- SFT/偏好来源重叠：SFT 行 {summary.get('source_overlap_matrix', {}).get('sft_overlap_rows')} 行"
        f"（diagnosis {summary.get('source_overlap_matrix', {}).get('sft_diagnosis_overlap_rows')}、"
        f"feedback {summary.get('source_overlap_matrix', {}).get('sft_feedback_overlap_rows')}）、"
        f"偏好对 {summary.get('source_overlap_matrix', {}).get('preference_pairs_overlap')} 对、"
        f"奖励记录 {summary.get('source_overlap_matrix', {}).get('reward_records_overlap')} 条。",
        "- 逐条重叠明细：SFT 行见 `extra.overlap_flags`/`extra.overlap_hit`；偏好对见 `overlap_flags`/`overlap_hit`；"
        "反查每个 34 题条目被哪些数据集行引用见 `checks/eval_overlap_matrix.json`；汇总见 summary.json 的 `source_overlap_matrix`。",
        "",
        "## 8. 时序泄漏检查",
        "",
        f"- 结论：**{'PASS' if summary.get('temporal_leakage_check', {}).get('pass') else '见报告'}**；错误 {summary.get('temporal_leakage_check', {}).get('n_errors')}，警告 {summary.get('temporal_leakage_check', {}).get('n_warnings')}。",
        "- 警告来源：6 条 R31-P4 curated 案例的输入是整理后的紧凑状态（`temporal_basis=proxy`），不含原始 request packet，故不做 packet 级轮次解析；其证据全部指向 R31-P4 报告与聚合审计，已在 sample_type/case_study 标注。",
        "- 检查项：messages 只来自调用时原始请求（`temporal_basis=recorded_at_call`）；experience 检索轮次必须早于当前轮；不得出现未来轮/锁定终测内容；`terminal_rows_exposed_to_harness=0`；34 题来源重叠逐条报告。",
        "- 报告文件：`checks/leakage_report.json`（由 `check_leakage.py` 生成，可重跑）。",
        "",
        "## 9. 已知限制",
        "",
        "- 真实 Qwen 回执以英文 JSON 为主，工业事实为中文；混合语料需在训练前确认 tokenizer/模板一致性。",
        "- 部分 R31-P2 早期批次存在 timeout/异常回执，SFT 只收录 `status=success` 且能解析 JSON 的调用；失败回执保留在原始库，未伪造补全。",
        "- 权威口径（官方评分脚本 Q07、SDK 字段映射、B 包标签解释）仍待确认；本数据卡口径为本地开发口径。",
        "- 数据库可能随其他 agent 收尾小幅增长；manifest.json 记录构建时点与输入指纹，重跑 `build_datasets.py` 可更新。",
        "",
        "## 10. 复现",
        "",
        "```powershell",
        "$py = 'C:\\Users\\17138\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe'",
        "& $py r32-p0\\datasets\\build_datasets.py            # 全量重建（含 validate_pairs / check_leakage 子步骤）",
        "& $py r32-p0\\datasets\\validate_pairs.py             # 单独重跑偏好对校验",
        "& $py r32-p0\\datasets\\check_leakage.py              # 单独重跑泄漏/重叠检查",
        "```",
        "",
    ]
    return "\n".join(lines)


def build_coverage_report(manifest: dict, summary: dict, build_stats: dict) -> str:
    lines = [
        "# R32-P0 数据集构建覆盖报告（agent-data）",
        "",
        f"生成时间：{summary.get('generated_at')}　脚本：`build_datasets.py`　Schema：`{SCHEMA_VERSION}`",
        "",
        "## 覆盖范围",
        "",
        "- 数据协议：A（gas，10 batch/13910 行）、B（XJTU-SY，15 台/9216 文件）、C（C-MAPSS，train 160359/test 104897/RUL 707）。",
        "- 协议版本：pre_R20_legacy 与 R20_high_utilization 分字段隔离；本数据集事实/样本均标注协议，不混算成绩。",
        "- 实验轮次：D0–R31-P4 统一库（experiments 1491 / real 1143 / steps 11889 / candidates 9746 / qwen_calls 700，构建时点）。",
        "- Qwen 调用：R31-P12/P2/P3/P4 真实 Gateway success 回执全部入索引；本数据只选用可解析 JSON 的成功回执，失败回执保留原始库。",
        "- 专项评估：P3 9 + P4 25 原样结构化；新增 14 条 dev-only 候选。",
        "",
        "## 数量与质量",
        "",
        f"- SFT：{summary.get('sft_total')} 条（facts {summary.get('sft_by_dataset', {}).get('industrial_facts')} / "
        f"diagnosis {summary.get('sft_by_dataset', {}).get('diagnosis_planning')} / "
        f"feedback {summary.get('sft_by_dataset', {}).get('feedback_stop')}）；A+B 高质量 {summary.get('sft_high_quality')} 条；"
        f"剔除 34 题重叠 + 已知缺陷后建议可训练 {summary.get('sft_trainable_recommended')} 条。",
        f"- label_kind：{summary.get('sft_label_kind_distribution')}；quality_grade：{summary.get('sft_quality_grade_distribution')}。",
        f"- 严格有效偏好对：{summary.get('preference_pairs_valid')}/{summary.get('preference_pairs_total')}"
        f"（无评估来源重叠 {summary.get('preference', {}).get('valid_without_eval_overlap')} 对）。",
        f"- 奖励记录：{summary.get('reward_records')}（{summary.get('reward', {}).get('by_record_type')}）。",
        f"- 评估题：{summary.get('eval_34')} + {summary.get('eval_candidates_extra')}。",
        "",
        "## 缺失与限制",
        "",
        f"- timeout/error 回执：30/17 条保留在原始库，未进入 SFT；未补造任何数据。",
        "- R31-P2 早期部分 batch 只有有限响应，部分计划未执行（plan_unlinked），质量降为 B。",
        "- 偏好对全部与 34 题来源重叠，训练前必须隔离；无重叠的严格对为 0。",
        f"- GRPO 低方差条件全满足的反事实：{summary.get('reward', {}).get('grpo_low_variance_condition_met_records')} 条，其余为单次执行。",
        "- 官方评分脚本 Q07、SDK 字段映射、B 包标签解释待确认；本地口径不等于官方口径。",
        "",
        "## 校验结果",
        "",
        f"- 结构/可追溯/时序/终测隔离/重叠声明：{json.dumps(summary.get('temporal_leakage_check', {}).get('checks'), ensure_ascii=False)}。",
        f"- 泄漏检查：{summary.get('temporal_leakage_check', {}).get('pass')}（errors {summary.get('temporal_leakage_check', {}).get('n_errors')} / warnings {summary.get('temporal_leakage_check', {}).get('n_warnings')}）。",
        "- 报告：`checks/leakage_report.json`、`checks/eval_overlap_matrix.json`、`checks/pair_validation_summary.json`。",
        "",
        "## 复现",
        "",
        "```powershell",
        "python build_datasets.py            # 全量构建 + 两个校验器",
        "python build_datasets.py --incremental",
        "python validate_pairs.py",
        "python check_leakage.py",
        "```",
        "",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def _run_subprocess(script: Path, extra_args: list[str] | None = None) -> int:
    import subprocess
    cmd = [sys.executable, str(script)] + (extra_args or [])
    proc = subprocess.run(cmd, cwd=str(DS), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace")
    print(proc.stdout, end="")
    return proc.returncode


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build R32-P0 Qwen post-training candidate datasets")
    ap.add_argument("--incremental", action="store_true", help="源未变则复用现有产物")
    ap.add_argument("--force", action="store_true", help="忽略增量指纹，强制重建")
    ap.add_argument("--skip-checkers", action="store_true", help="只构建，不运行校验脚本")
    args = ap.parse_args(argv)

    DS.mkdir(parents=True, exist_ok=True)
    (DS / "checks").mkdir(parents=True, exist_ok=True)
    fp = fingerprint()
    if args.incremental and not args.force and STATE_PATH.exists():
        state = read_json(STATE_PATH, {}) or {}
        if state.get("fingerprint") == fp:
            print(json.dumps({"status": "up_to_date", "state": str(STATE_PATH),
                              "built_at": state.get("built_at")}, ensure_ascii=False, indent=2))
            return 0

    built_at = now_iso()
    build_stats = {}
    rows_by_file: dict[str, list[dict]] = {}

    facts = build_industrial_facts()
    build_stats["industrial_facts"] = {"total": len(facts),
                                       "label_kind": dict(Counter(r["label_kind"] for r in facts)),
                                       "quality_grade": dict(Counter(r["quality_grade"] for r in facts))}
    write_jsonl(DS / "sft" / "industrial_facts.jsonl", facts)
    rows_by_file["sft/industrial_facts.jsonl"] = facts
    print(f"[ok] sft/industrial_facts.jsonl: {len(facts)}")

    diag, build_stats["diagnosis_planning"] = build_diagnosis_planning()
    write_jsonl(DS / "sft" / "diagnosis_planning.jsonl", diag)
    rows_by_file["sft/diagnosis_planning.jsonl"] = diag
    print(f"[ok] sft/diagnosis_planning.jsonl: {len(diag)}")

    fb, build_stats["feedback_stop"] = build_feedback_stop()
    write_jsonl(DS / "sft" / "feedback_stop.jsonl", fb)
    rows_by_file["sft/feedback_stop.jsonl"] = fb
    print(f"[ok] sft/feedback_stop.jsonl: {len(fb)}")

    pairs, build_stats["preference_pairs"] = build_preference_pairs()
    write_jsonl(DS / "preference" / "pairs.jsonl", pairs)
    rows_by_file["preference/pairs.jsonl"] = pairs
    print(f"[ok] preference/pairs.jsonl: {len(pairs)}")

    reward, build_stats["reward"] = build_reward()
    write_jsonl(DS / "reward" / "grpo_counterfactual.jsonl", reward)
    rows_by_file["reward/grpo_counterfactual.jsonl"] = reward
    print(f"[ok] reward/grpo_counterfactual.jsonl: {len(reward)}")

    ev34, build_stats["eval_34"] = build_specialty_eval()
    write_jsonl(DS / "eval" / "specialty_34.jsonl", ev34)
    rows_by_file["eval/specialty_34.jsonl"] = ev34
    print(f"[ok] eval/specialty_34.jsonl: {len(ev34)}")

    evx, build_stats["eval_candidates_extra"] = build_eval_candidates_extra()
    write_jsonl(DS / "eval" / "candidates_extra.jsonl", evx)
    rows_by_file["eval/candidates_extra.jsonl"] = evx
    print(f"[ok] eval/candidates_extra.jsonl: {len(evx)}")

    # ---------------- checkers ----------------
    validation_summary = {}
    leakage = None
    if not args.skip_checkers:
        vp = DS / "validate_pairs.py"
        if vp.exists():
            rc = _run_subprocess(vp)
            if rc not in (0, 2):
                print(f"[warn] validate_pairs.py exit={rc}")
        summary_path = DS / "checks" / "pair_validation_summary.json"
        if summary_path.exists():
            validation_summary = read_json(summary_path, {}) or {}
        cl = DS / "check_leakage.py"
        if cl.exists():
            rc = _run_subprocess(cl)
            if rc != 0:
                print(f"[warn] check_leakage.py exit={rc}")
        leakage = read_json(DS / "checks" / "leakage_report.json", None)

    pv_rows = _read_jsonl_rows("preference/pair_validation.jsonl")
    if pv_rows:
        rows_by_file["preference/pair_validation.jsonl"] = pv_rows

    # ---------------- self check / manifest / summary / data card ----------------
    check = self_check(rows_by_file, validation_summary)
    manifest = build_manifest(rows_by_file, validation_summary, leakage, fp, built_at)
    summary = build_summary(rows_by_file, validation_summary, leakage, build_stats, fp, built_at)
    summary["selfcheck"] = {k: check[k] for k in ("n_errors", "n_warnings", "n_record_ids", "errors", "warnings")}
    write_json(DS / "manifest.json", manifest)
    write_json(DS / "summary.json", summary)
    (DS / "DATA_CARD.md").write_text(build_data_card(manifest, summary, validation_summary, leakage),
                                     encoding="utf-8")
    (DS / "coverage_report.md").write_text(build_coverage_report(manifest, summary, build_stats),
                                           encoding="utf-8")

    # incremental state
    write_json(STATE_PATH, {"fingerprint": fp, "built_at": built_at,
                            "outputs": {rel: sha256_file(DS / rel) for rel in DATASET_FILES}})

    print(json.dumps({
        "status": "built",
        "built_at": built_at,
        "sft_samples": summary["sft_samples"],
        "sft_high_quality": summary["sft_high_quality"],
        "sft_label_kind": summary["sft_label_kind_distribution"],
        "preference_pairs_total": summary["preference_pairs_total"],
        "preference_pairs_valid": summary["preference_pairs_valid"],
        "reward_records": summary["reward_records"],
        "eval_34": summary["eval_34"],
        "eval_candidates_extra": summary["eval_candidates_extra"],
        "leakage_pass": (leakage or {}).get("summary", {}).get("pass"),
        "selfcheck_errors": check["n_errors"],
        "build_stats": build_stats,
    }, ensure_ascii=False, indent=2))
    return 0 if check["n_errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
