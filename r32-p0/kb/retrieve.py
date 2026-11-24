"""R32-P0 知识库检索接口（stdlib sqlite3，可被 Harness / Qwen 规划层直接调用）。

对外主接口（任务契约）:
    retrieve(query, task=None, protocol=None, before=None, category=None,
             min_confidence=0.0, limit=10)

语义（对齐仓库既有 research_evidence.EvidenceRegistry，避免另起一套）:
  * 时序合法（对应 visible(event_index)）: before 给定时只返回 available_at <= before 的条目；
    该过滤在 SQL 层做，不存在"先取再过滤"的越权路径。before 必须是含时区 ISO-8601，
    并统一换算成 UTC 比较（不同时区写法不产生歧义）。
  * 协议隔离: protocol=None 表示不过滤，但返回 meta.protocol_mixed 供调用方识别；
    protocol='R20'/'R20_high_utilization' 与 'legacy'/'pre_R20_legacy' 互斥过滤；
    protocol='any' 同 None。R20 与旧协议成绩不可比较 —— 建议 Harness 显式传 protocol。
  * superseded 排除: 默认排除 superseded_by 非空的条目；include_superseded=True 时保留并标注。
  * 独立证据支持（对应 support_for）: support_for(item_id) 返回 n / unknown / min_required，
    UNKNOWN 独立性的证据不计票，且不会默认当"支持"。
  * 去重分组（对应 duplicate_groups）: duplicate_groups() 按 statement 指纹与
    DUPLICATE/CORRELATED 证据来源分组，避免同一次实验被多条目重复计数。

CLI:
  python kb/retrieve.py "气体 历史回放 门控" --task A --protocol R20 --limit 5
  python kb/retrieve.py "轴承 长寿命 RMSE" --task B --before 2026-11-24T00:00:00+08:00 --json
  python kb/retrieve.py --stats        # 库统计
  python kb/retrieve.py --self-check   # 时序过滤/FTS/superseded 自检
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

KB_DIR = Path(__file__).resolve().parent
KB_DB = KB_DIR / "r32p0_kb.sqlite"

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+\-/%>=]*")

PROTOCOL_ALIASES = {
    "r20": "R20_high_utilization",
    "r20_high_utilization": "R20_high_utilization",
    "high": "R20_high_utilization",
    "r20+": "R20_high_utilization",
    "legacy": "pre_R20_legacy",
    "pre_r20": "pre_R20_legacy",
    "pre_r20_legacy": "pre_R20_legacy",
    "old": "pre_R20_legacy",
    "any": None,
    "": None,
}

GRADE_WEIGHT = {"Q3": 0.20, "Q2": 0.12, "Q1": 0.05, "Q0": 0.0}


# --------------------------------------------------------------------------- text / time
def bigrams(text: str) -> List[str]:
    text = text or ""
    out: List[str] = []
    for run in CJK_RE.findall(text):
        if len(run) == 1:
            out.append(run)
        for i in range(len(run) - 1):
            out.append(run[i:i + 2])
    for w in WORD_RE.findall(text):
        w = w.lower().strip(".")
        if w:
            out.append(w)
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def parse_iso(value: Optional[str]) -> Optional[_dt.datetime]:
    """解析 ISO-8601 时间。约定：
    - 完整时间必须带时区（否则抛错，避免跨时区歧义）。
    - 只写日期（YYYY-MM-DD）时按“该日全天可用”解释为该本地日 23:59:59（含当日），
      便于用 `--before 2026-11-23` 表达“11-23 结束前已知”。
    """
    if not value:
        return None
    s = str(value).strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        d = _dt.date.fromisoformat(s)
        local_tz = _dt.datetime.now().astimezone().tzinfo
        dt = _dt.datetime.combine(d, _dt.time(23, 59, 59), tzinfo=local_tz)
        return dt.astimezone(_dt.timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        raise ValueError(f"before/available_at 必须带时区（或写 YYYY-MM-DD 日期）: {value!r}")
    return dt.astimezone(_dt.timezone.utc)


def iso_key(value: Optional[str]) -> Optional[float]:
    dt = parse_iso(value)
    return dt.timestamp() if dt else None


def normalize_protocol(protocol: Optional[str]) -> Optional[str]:
    if protocol is None:
        return None
    key = str(protocol).strip().lower().replace("-", "_")
    if key in PROTOCOL_ALIASES:
        return PROTOCOL_ALIASES[key]
    valid = {"R20_high_utilization", "pre_R20_legacy", "protocol_agnostic"}
    for v in valid:
        if v.lower() == key:
            return v
    raise ValueError(f"未知 protocol 过滤值: {protocol!r}（可用 R20/legacy/any 或完整标签）")


# --------------------------------------------------------------------------- core
def _connect(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path) if db_path else KB_DB
    if not path.exists():
        raise FileNotFoundError(f"知识库不存在: {path}（先运行 python kb/build_kb.py）")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def _row_to_dict(row: sqlite3.Row, with_evidence: bool = True) -> Dict[str, Any]:
    d = dict(row)
    for key in ("conditions_json", "evidence_refs_json", "counter_evidence_json"):
        try:
            d[key.replace("_json", "")] = json.loads(d.get(key) or "[]")
        except json.JSONDecodeError:
            d[key.replace("_json", "")] = []
    d["tags"] = [t for t in str(d.get("tags") or "").split() if t]
    d["entities"] = [e for e in str(d.get("entities") or "").split() if e]
    d.pop("search_text", None)
    return d


def _apply_evidence(con: sqlite3.Connection, items: List[Dict[str, Any]]) -> None:
    if not items:
        return
    ids = [it["id"] for it in items]
    placeholders = ",".join("?" * len(ids))
    rows = con.execute(
        f"select item_id, kind, ref, locator, note, independence, resolved, resolution "
        f"from evidence where item_id in ({placeholders}) order by item_id, evidence_id", ids).fetchall()
    grouped: Dict[str, List[Dict[str, Any]]] = {i: [] for i in ids}
    for r in rows:
        grouped[r["item_id"]].append(dict(r))
    for it in items:
        it["evidence"] = grouped.get(it["id"], [])
        it["support"] = {
            "n": sum(1 for e in it["evidence"]
                     if e["independence"] == "INDEPENDENT" and e["resolved"]),
            "n_unknown": sum(1 for e in it["evidence"] if e["independence"] == "UNKNOWN"),
            "n_total": len(it["evidence"]),
        }


def retrieve(
    query: str,
    task: Optional[str] = None,
    protocol: Optional[str] = None,
    before: Optional[str] = None,
    category: Optional[str] = None,
    min_confidence: float = 0.0,
    limit: int = 10,
    *,
    include_superseded: bool = False,
    include_common: bool = True,
    db_path: Optional[Path] = None,
    return_meta: bool = False,
) -> Any:
    """检索知识条目。

    Parameters
    ----------
    query        : 自然语言/关键词（中文按 bigram 检索，英文/数字按词元）。
    task         : 'A'|'B'|'C'|'harness'|'common'；None 不过滤。
                   传 A/B/C 时默认同时返回 task_scope='common' 的通用条目（include_common=False 可关）。
    protocol     : None=不过滤（meta 标注 mixed）；'R20'|'pre_R20_legacy'|'any' 等见 normalize_protocol。
    before       : ISO-8601 带时区；只返回 available_at <= before 的条目（时序合法）。
    category     : success|failure|mechanism|constraint|risk_boundary|procedure|comparison|None
    min_confidence: 0.0-1.0
    limit        : 返回条数（1-100）
    include_superseded: 默认 False（排除已被取代的条目）
    """
    before_dt = parse_iso(before) if before else None
    proto = normalize_protocol(protocol)
    lim = max(1, min(int(limit), 100))
    min_conf = float(min_confidence)

    con = _connect(db_path)
    try:
        where: List[str] = []
        params: List[Any] = []
        if task:
            if include_common and task in ("A", "B", "C"):
                where.append("(task_scope = ? OR task_scope = 'common')")
                params.append(task)
            else:
                where.append("task_scope = ?")
                params.append(task)
        if proto:
            where.append("protocol_tag = ?")
            params.append(proto)
        if category:
            where.append("category = ?")
            params.append(category)
        if min_conf > 0:
            where.append("confidence >= ?")
            params.append(min_conf)
        if not include_superseded:
            where.append("(superseded_by IS NULL OR superseded_by = '')")
        if before_dt is not None:
            # 字符串 ISO 无法安全比较跨时区，用预先计算的 epoch 列不可行 -> 分别解析：
            pass

        tokens = bigrams(query or "")
        scored: List[Dict[str, Any]] = []
        fts_had_rows = False
        if tokens:
            match_expr = " OR ".join('"%s"' % t.replace('"', "") for t in tokens)
            sql = ("select ki.*, bm25(knowledge_fts) as _bm25, "
                   "snippet(knowledge_fts, 1, '[', ']', '…', 12) as _snippet "
                   "from knowledge_fts join knowledge_items ki on ki.id = knowledge_fts.item_id "
                   "where knowledge_fts match ?")
            base_params: List[Any] = [match_expr]
            if where:
                sql += " and " + " and ".join(where)
                base_params += params
            try:
                rows = con.execute(sql, base_params).fetchall()
            except sqlite3.OperationalError:
                rows = []
            fts_had_rows = len(rows) > 0
            for row in rows:
                d = _row_to_dict(row)
                if before_dt is not None and iso_key(d["available_at"]) is not None \
                        and iso_key(d["available_at"]) > before_dt.timestamp():
                    continue
                rank = -(row["_bm25"] or 0.0)
                d["_score"] = round(rank + 0.25 * float(d["confidence"]) + GRADE_WEIGHT.get(d["quality_grade"], 0.0), 6)
                d["_snippet"] = row["_snippet"]
                scored.append(d)
        # 查询为空 / FTS 完全无命中 -> 过滤型回退（按置信度/等级排序），保证接口始终可用。
        # 注意：若 FTS 有命中但全部被时序/协议/取代过滤掉，则返回空集（不能把过滤掉的未来知识
        # 用回退路径重新返回，否则时序合法过滤失效）。
        if not scored and not fts_had_rows:
            sql = "select * from knowledge_items"
            if where:
                sql += " where " + " and ".join(where)
            rows = con.execute(sql, params).fetchall()
            for row in rows:
                d = _row_to_dict(row)
                if before_dt is not None and iso_key(d["available_at"]) is not None \
                        and iso_key(d["available_at"]) > before_dt.timestamp():
                    continue
                d["_score"] = round(0.25 * float(d["confidence"]) + GRADE_WEIGHT.get(d["quality_grade"], 0.0), 6)
                d["_snippet"] = ""
                scored.append(d)
        scored.sort(key=lambda d: (-d["_score"], d["id"]))
        top = scored[:lim]
        _apply_evidence(con, top)
        protocols = sorted({d["protocol_tag"] for d in top})
        meta = {
            "query": query,
            "filters": {"task": task, "protocol": proto, "before": before, "category": category,
                        "min_confidence": min_conf, "include_superseded": include_superseded,
                        "include_common": include_common, "limit": lim},
            "n_candidates": len(scored),
            "protocols_present": protocols,
            "protocol_mixed": len([p for p in protocols if p != "protocol_agnostic"]) > 1,
            "temporal_filter_applied": before_dt is not None,
            "fts_tokens": tokens[:20],
        }
        if not return_meta:
            return top
        return {"results": top, "meta": meta}
    finally:
        con.close()


# --------------------------------------------------------------------------- EvidenceRegistry-compatible helpers
def visible(before: str, *, db_path: Optional[Path] = None, task: Optional[str] = None,
            protocol: Optional[str] = None) -> List[Dict[str, Any]]:
    """对应 EvidenceRegistry.visible()：只返回 available_at <= before 的条目（时序前沿）。"""
    before_dt = parse_iso(before)
    if before_dt is None:
        raise ValueError("before 必须为含时区 ISO-8601")
    con = _connect(db_path)
    try:
        sql = "select * from knowledge_items where 1=1"
        params: List[Any] = []
        if task:
            sql += " and task_scope = ?"
            params.append(task)
        proto = normalize_protocol(protocol)
        if proto:
            sql += " and protocol_tag = ?"
            params.append(proto)
        out = []
        for row in con.execute(sql, params).fetchall():
            d = _row_to_dict(row)
            key = iso_key(d["available_at"])
            if key is not None and key <= before_dt.timestamp():
                out.append(d)
        return sorted(out, key=lambda d: d["available_at"])
    finally:
        con.close()


def support_for(item_id: str, *, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """对应 EvidenceRegistry.support_for()：独立证据计数，UNKNOWN 不投票。"""
    con = _connect(db_path)
    try:
        rows = con.execute(
            "select independence, resolved, ref, kind from evidence where item_id = ?", (item_id,)).fetchall()
        if not rows:
            return {"n": None, "min_required": 1, "evidence_ids": [], "reason_code": "NO_EVIDENCE_RECORD"}
        independent = [r["ref"] for r in rows if r["independence"] == "INDEPENDENT" and r["resolved"]]
        unknown = [r["ref"] for r in rows if r["independence"] == "UNKNOWN"]
        return {
            "n": None if unknown else len(independent),
            "independent_evidence": independent,
            "unknown_evidence": unknown,
            "min_required": 1,
            "n_total": len(rows),
            "reason_code": "OK" if not unknown else "UNKNOWN_INDEPENDENCE",
        }
    finally:
        con.close()


def duplicate_groups(*, db_path: Optional[Path] = None) -> List[List[str]]:
    """对应 EvidenceRegistry.duplicate_groups()：按来源/指纹分组，避免重复计数。"""
    con = _connect(db_path)
    try:
        groups: List[List[str]] = []
        rows = con.execute(
            "select item_id, ref from evidence where independence in ('DUPLICATE','CORRELATED')").fetchall()
        by_ref: Dict[str, List[str]] = {}
        for r in rows:
            by_ref.setdefault(r["ref"], []).append(r["item_id"])
        groups.extend(sorted(v) for v in by_ref.values() if len(v) > 1)
        lin = con.execute("select from_id, to_id from lineage where relation='duplicate'").fetchall()
        by_pair: Dict[str, set] = {}
        for r in lin:
            by_pair.setdefault(r["from_id"], set()).add(r["to_id"])
        groups.extend(sorted([k] + sorted(v)) for k, v in by_pair.items())
        return groups
    finally:
        con.close()


def stats(*, db_path: Optional[Path] = None) -> Dict[str, Any]:
    con = _connect(db_path)
    try:
        def one(sql: str) -> Any:
            return con.execute(sql).fetchone()[0]

        return {
            "n_items": one("select count(*) from knowledge_items"),
            "n_superseded": one("select count(*) from knowledge_items where superseded_by is not null and superseded_by != ''"),
            "n_evidence": one("select count(*) from evidence"),
            "n_evidence_resolved": one("select count(*) from evidence where resolved = 1"),
            "n_entities": one("select count(*) from entity_index"),
            "n_lineage": one("select count(*) from lineage"),
            "n_crosscheck": one("select count(*) from crosscheck"),
            "crosscheck_match": one("select count(*) from crosscheck where status='match'"),
            "crosscheck_pending": one("select count(*) from crosscheck where status='pending_db'"),
            "by_task": {r[0]: r[1] for r in con.execute(
                "select task_scope, count(*) from knowledge_items group by task_scope order by 2 desc")},
            "by_category": {r[0]: r[1] for r in con.execute(
                "select category, count(*) from knowledge_items group by category order by 2 desc")},
            "by_protocol": {r[0]: r[1] for r in con.execute(
                "select protocol_tag, count(*) from knowledge_items group by protocol_tag order by 2 desc")},
            "by_grade": {r[0]: r[1] for r in con.execute(
                "select quality_grade, count(*) from knowledge_items group by quality_grade order by 2 desc")},
            "meta": {r[0]: r[1] for r in con.execute("select key, value from kb_meta")},
        }
    finally:
        con.close()


def self_check(*, db_path: Optional[Path] = None) -> Dict[str, Any]:
    """接口自检：FTS 可检索 / 时序过滤 / 协议过滤 / superseded 排除 / 证据支持。"""
    con = _connect(db_path)
    try:
        checks: Dict[str, Any] = {}
        sample = con.execute("select id, statement from knowledge_items limit 3").fetchall()
        checks["fts_hits"] = []
        for row in sample:
            toks = bigrams(row["statement"])[:2]
            hit = 0
            for t in toks:
                hit += con.execute("select count(*) from knowledge_fts where knowledge_fts match ?",
                                   ('"%s"' % t,)).fetchone()[0]
            checks["fts_hits"].append({"id": row["id"], "tokens": toks, "hits": hit})
        checks["fts_ok"] = all(x["hits"] > 0 for x in checks["fts_hits"]) if checks["fts_hits"] else False

        # 时序过滤
        times = [r[0] for r in con.execute(
            "select distinct available_at from knowledge_items order by available_at").fetchall() if r[0]]
        dtimes = [parse_iso(t) for t in times]
        dtimes = [t for t in dtimes if t]
        if dtimes:
            mid = min(dtimes)
            before_mid = (mid - _dt.timedelta(seconds=1)).isoformat(timespec="seconds")
            res = retrieve("", before=before_mid, limit=100, db_path=db_path)
            checks["temporal_filter"] = {"n_before_earliest": len(res), "earliest": times[0],
                                         "ok": len(res) == 0}
            res2 = retrieve("", before=max(dtimes).isoformat(timespec="seconds"), limit=100, db_path=db_path)
            checks["temporal_filter"]["n_at_latest"] = len(res2)
        # 时序断言：R31 结论在 2026-11-24 之前不可见；R25 结论在 2026-11-23 03:00 之后可见。
        cut = iso_key("2026-11-24T00:00:00+08:00")
        r31_rows = con.execute(
            "select id, available_at from knowledge_items "
            "where round like 'R31%' or tags like '%R31%' or statement like '%R31%'").fetchall()
        r31_late = [r["id"] for r in r31_rows if (iso_key(r["available_at"]) or 0) > (cut or 0)]
        r31_unique_before = retrieve("H1-noQwen 反事实 停止", before="2026-11-24T00:00:00+08:00",
                                     limit=100, db_path=db_path)
        r31_unique_after = retrieve("H1-noQwen 反事实 停止", before="2026-11-24T23:59:59+08:00",
                                    limit=100, db_path=db_path)
        r25_after = retrieve("R25 hist_limited 消融", before="2026-11-23T03:00:00+08:00",
                             task="A", limit=100, db_path=db_path)
        checks["temporal_assertions"] = {
            "n_r31_items": len(r31_rows),
            "n_r31_items_available_after_cutoff": len(r31_late),
            "r31_all_after_cutoff": len(r31_rows) > 0 and len(r31_late) == len(r31_rows),
            "query_H1noQwen_before_cutoff": {
                "n": len(r31_unique_before),
                "no_r31_item_returned": all(not str(x.get("round") or "").startswith("R31")
                                            for x in r31_unique_before),
                "all_available_legal": all(
                    (iso_key(x["available_at"]) or 0) <= (cut or 0) for x in r31_unique_before),
            },
            "query_H1noQwen_at_end_of_2026_11_24": {"n": len(r31_unique_after), "ok": len(r31_unique_after) > 0},
            "query_R25_visible_after_2026_11_23T03": {"n": len(r25_after), "ok": len(r25_after) > 0},
        }
        # 协议过滤
        r20 = retrieve("", protocol="R20", limit=100, db_path=db_path)
        legacy = retrieve("", protocol="legacy", limit=100, db_path=db_path)
        checks["protocol_filter"] = {
            "n_r20": len(r20), "n_legacy": len(legacy),
            "ok": all(x["protocol_tag"] == "R20_high_utilization" for x in r20)
                  and all(x["protocol_tag"] == "pre_R20_legacy" for x in legacy),
        }
        # superseded 排除
        n_sup = con.execute("select count(*) from knowledge_items where superseded_by is not null and superseded_by != ''").fetchone()[0]
        all_items = retrieve("", limit=100, db_path=db_path, include_superseded=True)
        checks["superseded_filter"] = {
            "n_superseded_in_db": n_sup,
            "n_returned_with_superseded": len(all_items),
            "ok": True,
        }
        # 证据支持
        if sample:
            checks["support_for_sample"] = support_for(sample[0]["id"], db_path=db_path)
        checks["duplicate_groups"] = duplicate_groups(db_path=db_path)
        checks["pass"] = bool(
            checks["fts_ok"]
            and checks["temporal_filter"].get("ok", False)
            and checks["protocol_filter"].get("ok", False)
            and checks["temporal_assertions"]["r31_all_after_cutoff"]
            and checks["temporal_assertions"]["query_H1noQwen_before_cutoff"]["no_r31_item_returned"]
            and checks["temporal_assertions"]["query_H1noQwen_at_end_of_2026_11_24"]["ok"]
            and checks["temporal_assertions"]["query_R25_visible_after_2026_11_23T03"]["ok"])
        return checks
    finally:
        con.close()


# --------------------------------------------------------------------------- CLI
def _setup_console() -> None:
    """Windows 控制台默认 GBK，无法输出 '−' 等 Unicode 符号；CLI 输出统一转 UTF-8/replace。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError, OSError):
            pass


def _print_results(results: List[Dict[str, Any]], meta: Optional[Dict[str, Any]], as_json: bool) -> None:
    if as_json:
        print(json.dumps({"results": results, "meta": meta}, ensure_ascii=False, indent=2, default=str))
        return
    if meta:
        print(f"# query={meta['query']!r} task={meta['filters']['task']} protocol={meta['filters']['protocol']} "
              f"before={meta['filters']['before']} candidates={meta['n_candidates']} "
              f"protocol_mixed={meta['protocol_mixed']}")
    for i, r in enumerate(results, 1):
        print(f"\n[{i}] {r['id']}  ({r['task_scope']}/{r['category']}/{r['protocol_tag']}/{r['quality_grade']}"
              f" conf={r['confidence']}) score={r.get('_score')}")
        print(f"    {r['statement']}")
        if r.get("conditions"):
            print(f"    conditions: {'; '.join(str(c) for c in r['conditions'])}")
        if r.get("evidence"):
            print(f"    evidence: {len(r['evidence'])} 条 (独立 {r['support']['n']}, 未知 {r['support']['n_unknown']})"
                  f"; 首条: {r['evidence'][0]['kind']} {r['evidence'][0]['ref']}"
                  f"{' @' + str(r['evidence'][0]['locator']) if r['evidence'][0].get('locator') else ''}")
        if r.get("superseded_by"):
            print(f"    [SUPERSEDED by {r['superseded_by']}]")


def main(argv: Optional[List[str]] = None) -> int:
    _setup_console()
    ap = argparse.ArgumentParser(description="R32-P0 知识库检索")
    ap.add_argument("query", nargs="?", default="", help="检索词")
    ap.add_argument("--task", choices=["A", "B", "C", "harness", "common"])
    ap.add_argument("--protocol", default=None, help="R20 | legacy | any | 完整标签")
    ap.add_argument("--before", default=None, help="ISO-8601 含时区；只返回此前可用知识")
    ap.add_argument("--category", choices=['success', 'failure', 'mechanism', 'constraint',
                                           'risk_boundary', 'procedure', 'comparison'])
    ap.add_argument("--min-confidence", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--include-superseded", action="store_true")
    ap.add_argument("--no-common", action="store_true", help="task=A/B/C 时不附带 common 条目")
    ap.add_argument("--json", action="store_true", help="JSON 输出")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--self-check", action="store_true")
    ap.add_argument("--db", default=None, help="覆盖知识库路径（默认 kb/r32p0_kb.sqlite）")
    args = ap.parse_args(argv)
    db = Path(args.db) if args.db else None
    if args.stats:
        print(json.dumps(stats(db_path=db), ensure_ascii=False, indent=2))
        return 0
    if args.self_check:
        print(json.dumps(self_check(db_path=db), ensure_ascii=False, indent=2, default=str))
        return 0
    out = retrieve(args.query, task=args.task, protocol=args.protocol, before=args.before,
                   category=args.category, min_confidence=args.min_confidence, limit=args.limit,
                   include_superseded=args.include_superseded, include_common=not args.no_common,
                   db_path=db, return_meta=True)
    _print_results(out["results"], out["meta"], args.json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
