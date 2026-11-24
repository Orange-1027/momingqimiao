"""R32-P0 知识库构建器：seeds JSONL -> kb/r32p0_kb.sqlite (FTS5) + summary.json。

输入:
  kb/seeds/*.jsonl            —— knowledge_seed（agent-kb 人工提炼，见 schema/records.md #10 扩展）
  kb/entities.json            —— 实体词条目录（模型架构/特征/方法/协议/指标）
  kb/crosscheck_claims.json   —— 关键数字交叉验证声明（stage B 对统一实验库执行 SQL）
  r32-p0/data/r32p0_experiments.sqlite（可选，存在则解析 experiment_uid/qwen_call 证据）

输出:
  kb/r32p0_kb.sqlite          —— knowledge_items / evidence / entity_index / lineage / crosscheck / FTS5
  kb/summary.json             —— 计数、分布、证据覆盖率、自检结果

设计约定（复用仓库既有能力，不另起一套）:
  * 证据链接的"可见性/独立性/去重"语义对齐
    src/zhixun_engine/adapters/llm/research_evidence.py 的 EvidenceRegistry:
      visible()        -> available_at <= before 的时序前沿过滤（retrieve.visible 实现）
      support_for()    -> 独立证据计数，UNKNOWN 不默认投票（evidence.independence + support_for）
      duplicate_groups()-> DUPLICATE/CORRELATED 来源分组（retrieve.duplicate_groups 实现）
  * 记录标准化沿用 src/zhixun_engine/adapters/experiment/export_offline.py 的
    "源文件 -> 记录 -> 指标扁平化" 思路：每条证据记录保留 kind/ref/locator/sha256/derivation。

用法:
  python kb/build_kb.py                 # 全量重建（幂等 upsert）
  python kb/build_kb.py --check         # 只做校验与自检，不写库
  python kb/build_kb.py --quiet
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

KB_DIR = Path(__file__).resolve().parent
R32 = KB_DIR.parent
WORKSPACE = R32.parent
MAIN_ENGINE = Path(r"D:\zhixun-engine")
COMP_DIR = Path(r"D:\Users\1713810750\北京市\u201c人工智能+\u201d创新赛")
DATA_DB = R32 / "data" / "r32p0_experiments.sqlite"
KB_DB = KB_DIR / "r32p0_kb.sqlite"
SEED_DIR = KB_DIR / "seeds"
SUMMARY_PATH = KB_DIR / "summary.json"

# 复用 r32-p0/scripts/common.py（路径、稳健 IO、散列、时间）；不可用时降级为本地实现。
sys.path.insert(0, str(R32 / "scripts"))
try:  # pragma: no cover - 环境相关
    import common as _common  # type: ignore

    def now_iso() -> str:
        return _common.now_iso()

    def sha256_file(p) -> Optional[str]:
        return _common.sha256_file(p)

    def iter_jsonl(p) -> Iterable[dict]:
        return _common.iter_jsonl(p)

    COMMON_OK = True
except Exception:  # pragma: no cover
    COMMON_OK = False

    def now_iso() -> str:
        return _dt.datetime.now(_dt.timezone.utc).astimezone().isoformat(timespec="seconds")

    def sha256_file(p) -> Optional[str]:
        import hashlib

        h = hashlib.sha256()
        try:
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        except OSError:
            return None
        return h.hexdigest()

    def iter_jsonl(p) -> Iterable[dict]:
        try:
            with open(p, "r", encoding="utf-8", errors="replace") as fh:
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

CATEGORIES = {"success", "failure", "mechanism", "constraint", "risk_boundary", "procedure", "comparison"}
TASKS = {"A", "B", "C", "harness", "common"}
PROTOCOLS = {"R20_high_utilization", "pre_R20_legacy", "protocol_agnostic"}
GRADES = {"Q0", "Q1", "Q2", "Q3"}

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+\-/%>=]*")


# --------------------------------------------------------------------------- text
def bigrams(text: str) -> List[str]:
    """CJK 二元分词 + 拉丁词元：FTS5 unicode61 对连续 CJK 串只切一个 token，
    因此在索引和查询两侧都展开为 bigram，保证中文子串可检索。"""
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
    return out


def search_text_for(item: Dict[str, Any]) -> str:
    parts: List[str] = [
        str(item.get("statement") or ""),
        " ".join(item.get("tags") or []),
        " ".join(str(x) for x in (item.get("conditions") or [])),
        " ".join(item.get("entities") or []),
        str(item.get("round") or ""),
    ]
    return " ".join(bigrams(" ".join(parts)))


def _iter_jsonl_robust(path) -> Iterable[dict]:
    """UTF-8 / UTF-8-BOM 兼容的 JSONL 读取（seed 文件可能被编辑器写成带 BOM）。"""
    try:
        with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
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


# --------------------------------------------------------------------------- validation
def _parse_iso(value: str) -> Optional[_dt.datetime]:
    if not value or not isinstance(value, str):
        return None
    s = value.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = _dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return None
    return dt


def validate_item(item: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    iid = item.get("id")
    if not isinstance(iid, str) or not re.match(r"^kb-[A-Za-z0-9]+-[0-9]{3}$", iid or ""):
        errs.append("id 必须形如 kb-A-001 / kb-H-001 / kb-R-001")
    if item.get("category") not in CATEGORIES:
        errs.append(f"category 非法: {item.get('category')!r}")
    if item.get("task_scope") not in TASKS:
        errs.append(f"task_scope 非法: {item.get('task_scope')!r}")
    stmt = item.get("statement")
    if not isinstance(stmt, str) or len(stmt.strip()) < 8:
        errs.append("statement 缺失或过短")
    if not isinstance(item.get("conditions"), list):
        errs.append("conditions 必须为 list")
    refs = item.get("evidence_refs")
    if not isinstance(refs, list) or not refs:
        errs.append("evidence_refs 至少 1 项")
    else:
        for r in refs:
            if not isinstance(r, dict) or not r.get("ref") or not r.get("kind"):
                errs.append(f"evidence_ref 需含 kind/ref: {r!r}")
                break
    if item.get("protocol_tag") not in PROTOCOLS:
        errs.append(f"protocol_tag 非法: {item.get('protocol_tag')!r}")
    av = _parse_iso(item.get("available_at") or "")
    if av is None:
        errs.append("available_at 必须为含时区 ISO-8601")
    vf = item.get("valid_from")
    if vf is not None and _parse_iso(vf) is None:
        errs.append("valid_from 非法 ISO-8601")
    conf = item.get("confidence")
    if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        errs.append("confidence 必须 0.0-1.0")
    if item.get("quality_grade") not in GRADES:
        errs.append(f"quality_grade 非法: {item.get('quality_grade')!r}")
    if not isinstance(item.get("tags"), list):
        errs.append("tags 必须为 list")
    sup = item.get("superseded_by")
    if sup is not None and not isinstance(sup, str):
        errs.append("superseded_by 必须为 str 或 null")
    return errs


# --------------------------------------------------------------------------- evidence resolution
def _exists_path(ref: str) -> Tuple[bool, Optional[str]]:
    p = Path(ref.replace("/", os.sep))
    if p.exists():
        return True, str(p)
    # 相对路径：先按主工程，再按工作区解析
    for base in (MAIN_ENGINE, WORKSPACE, COMP_DIR):
        cand = base / ref.replace("\\", "/")
        if cand.exists():
            return True, str(cand)
    return False, None


def _iso_from_ts(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts).astimezone().isoformat(timespec="seconds")


def _path_available_at(path: Path) -> Optional[str]:
    """证据可用时间的代理：文件取 mtime；运行目录取关键结果文件（completed/summary/acceptance/
    round-summary/chain-summary/*.jsonl）的最大 mtime（=该次运行产物写完的时间）。"""
    try:
        if path.is_file():
            return _iso_from_ts(path.stat().st_mtime)
        key_names = ("completed.json", "summary.json", "acceptance.json", "chain-summary.json",
                     "result.json", "rounds.jsonl", "events.jsonl", "aggregate-audit.json")
        best: Optional[float] = None
        n = 0
        for q in path.rglob("*"):
            if not q.is_file():
                continue
            n += 1
            if n > 400:
                break
            try:
                ts = q.stat().st_mtime
            except OSError:
                continue
            if best is None or ts > best:
                best = ts
        if best is not None:
            return _iso_from_ts(best)
    except OSError:
        return None
    return None


def resolve_evidence(ref: Dict[str, Any], db_paths: Dict[str, Optional[sqlite3.Connection]]) -> Dict[str, Any]:
    kind = str(ref.get("kind") or "")
    target = str(ref.get("ref") or "")
    out = dict(ref)
    out["resolved"] = 0
    out["resolution"] = "external"
    out["sha256"] = ref.get("sha256")
    out["mtime"] = None
    if kind in ("doc", "report", "run_dir", "run_file", "artifact", "dataset"):
        ok, abs_path = _exists_path(target)
        out["resolution"] = "found" if ok else "missing"
        out["resolved"] = 1 if ok else 0
        if ok:
            p = Path(abs_path)
            out["mtime"] = _path_available_at(p)
            if not out.get("sha256"):
                try:
                    if p.is_file() and p.stat().st_size <= 8 * 1024 * 1024:
                        out["sha256"] = sha256_file(p)
                except OSError:
                    pass
    elif kind in ("experiment_uid", "qwen_call", "step_uid", "candidate_uid"):
        con = db_paths.get("experiments")
        if con is None:
            out["resolution"] = "pending_db"
        else:
            table, col = {
                "experiment_uid": ("experiments", "experiment_uid"),
                "qwen_call": ("qwen_calls", "call_uid"),
                "step_uid": ("steps", "step_uid"),
                "candidate_uid": ("candidates", "candidate_uid"),
            }[kind]
            try:
                hit = con.execute(f"select 1 from {table} where {col}=? limit 1", (target,)).fetchone()
                out["resolution"] = "found" if hit else "missing"
                out["resolved"] = 1 if hit else 0
            except sqlite3.Error:
                out["resolution"] = "pending_db"
    elif kind == "swanlab_run":
        out["resolution"] = "external"
        out["resolved"] = 1 if re.match(r"^[a-z0-9]{6,12}$", target) or target.startswith("http") else 0
    elif kind in ("url", "sql"):
        out["resolution"] = "external"
        out["resolved"] = 1
    else:
        ok, abs_path = _exists_path(target)
        out["resolution"] = "found" if ok else "missing"
        out["resolved"] = 1 if ok else 0
        if ok:
            out["mtime"] = _path_available_at(Path(abs_path))
    return out


def open_optional_dbs() -> Dict[str, Optional[sqlite3.Connection]]:
    conns: Dict[str, Optional[sqlite3.Connection]] = {"experiments": None}
    if DATA_DB.exists():
        try:
            conns["experiments"] = sqlite3.connect(f"file:{DATA_DB}?mode=ro", uri=True)
        except sqlite3.Error:
            conns["experiments"] = None
    return conns


# --------------------------------------------------------------------------- entity catalog
def load_entities() -> List[Dict[str, Any]]:
    path = KB_DIR / "entities.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    items = data.get("entities") if isinstance(data, dict) else data
    return items if isinstance(items, list) else []


def build_entity_index(items: List[Dict[str, Any]], entities: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for ent in entities:
        name = str(ent.get("name") or "").strip()
        if not name:
            continue
        aliases = [str(a) for a in (ent.get("aliases") or [])]
        needles = [name.lower()] + [a.lower() for a in aliases]
        hits: List[str] = []
        for item in items:
            haystack = " ".join([
                str(item.get("statement") or ""),
                " ".join(item.get("tags") or []),
                " ".join(item.get("entities") or []),
                " ".join([str(c) for c in (item.get("conditions") or [])]),
            ]).lower()
            if any(n and n in haystack for n in needles):
                hits.append(item["id"])
        rows.append({
            "entity_id": ent.get("id") or f"ent:{name}",
            "entity_type": ent.get("type") or "method",
            "name": name,
            "aliases": aliases,
            "description": ent.get("description") or "",
            "item_ids": hits,
            "n_items": len(hits),
        })
    return rows


# --------------------------------------------------------------------------- crosscheck
def _table_columns(con: sqlite3.Connection, table: str) -> List[str]:
    try:
        return [r[1] for r in con.execute(f"pragma table_info({table})").fetchall()]
    except sqlite3.Error:
        return []


def run_crosschecks(db_paths: Dict[str, Optional[sqlite3.Connection]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    path = KB_DIR / "crosscheck_claims.json"
    rows: List[Dict[str, Any]] = []
    stats = {"total": 0, "match": 0, "mismatch": 0, "pending_db": 0, "error": 0, "db_present": False}
    if not path.exists():
        return rows, stats
    try:
        claims = json.loads(path.read_text(encoding="utf-8")).get("claims", [])
    except (OSError, json.JSONDecodeError):
        return rows, stats
    con = db_paths.get("experiments")
    stats["db_present"] = con is not None
    stats["total"] = len(claims)
    stats["failures"] = []
    for idx, c in enumerate(claims):
        cid = c.get("id") or f"crosscheck-{idx:03d}"
        status, observed, note = "pending_db", None, "统一实验库尚未生成"
        if con is not None:
            sql = c.get("sql") or ""
            try:
                cur = con.execute(sql)
                val = cur.fetchone()
                observed = list(val) if val is not None else None
                expect = c.get("expect")
                ok = _crosscheck_match(observed, expect, c.get("compare", "eq"))
                status = "match" if ok else "mismatch"
                note = c.get("note") or ""
            except sqlite3.Error as exc:
                status, note = "error", f"SQL 失败: {exc}"
                observed = None
        stats[status] = stats.get(status, 0) + 1
        if status in ("mismatch", "error"):
            stats["failures"].append({"id": cid, "status": status,
                                      "expect": c.get("expect"), "observed": observed})
        rows.append({
            "id": cid,
            "item_ids": json.dumps(c.get("item_ids") or [], ensure_ascii=False),
            "claim": c.get("claim") or "",
            "expected": json.dumps(c.get("expect"), ensure_ascii=False),
            "observed": json.dumps(observed, ensure_ascii=False),
            "source_sql": c.get("sql") or "",
            "source_db": str(DATA_DB),
            "status": status,
            "checked_at": now_iso(),
            "note": note,
        })
    return rows, stats


def _crosscheck_match(observed: Optional[List[Any]], expect: Any, mode: str) -> bool:
    """比对交叉验证结果。数值用容差，字符串/布尔/计数用 eq；
    ge/le/gt/lt/truthy 用于“口径存在性/规模”类断言（不会被重建成精确数）。"""
    if observed is None:
        return False
    raw = observed[0]
    if mode in ("ge", "le", "gt", "lt"):
        try:
            a, b = float(raw), float(expect)
        except (TypeError, ValueError):
            return False
        return {"ge": a >= b, "le": a <= b, "gt": a > b, "lt": a < b}[mode]
    if mode == "truthy":
        return bool(raw) == bool(expect)
    try:
        obs = float(raw)
        exp = float(expect)
    except (TypeError, ValueError):
        return str(raw) == str(expect)
    if mode == "abs_le":
        return abs(obs - exp) <= 1e-9
    if mode == "approx":
        return abs(obs - exp) <= max(1e-6, abs(exp) * 1e-3)
    return abs(obs - exp) <= 1e-9


def db_facts(db_paths: Dict[str, Optional[sqlite3.Connection]]) -> Dict[str, Any]:
    """统一实验库的事实计数（写进 summary，作为知识库交叉验证的上下文）。"""
    con = db_paths.get("experiments")
    if con is None:
        return {"present": False}
    out: Dict[str, Any] = {"present": True, "path": str(DATA_DB), "size_bytes": DATA_DB.stat().st_size}
    for table in ("experiments", "candidates", "steps", "qwen_calls", "eval_items", "report_assets",
                  "dataset_assets", "swanlab_runs", "raw_records", "sources"):
        try:
            out[f"n_{table}"] = con.execute(f"select count(*) from {table}").fetchone()[0]
        except sqlite3.Error:
            out[f"n_{table}"] = None
    for col, label in (("protocol", "by_protocol"), ("experiment_kind", "by_experiment_kind")):
        try:
            rows = con.execute(f"select {col}, count(*) from experiments group by {col} order by 2 desc").fetchall()
            out[label] = {str(k): v for k, v in rows}
        except sqlite3.Error:
            out[label] = {}
    try:
        out["meta"] = {r[0]: r[1] for r in con.execute("select key, value from meta").fetchall()}
    except sqlite3.Error:
        out["meta"] = {}
    return out


# --------------------------------------------------------------------------- build
def load_seeds() -> Tuple[List[Dict[str, Any]], List[str]]:
    items: List[Dict[str, Any]] = []
    problems: List[str] = []
    if not SEED_DIR.exists():
        return items, [f"seed 目录不存在: {SEED_DIR}"]
    for path in sorted(SEED_DIR.glob("*.jsonl")):
        n = 0
        for row in _iter_jsonl_robust(path):
            row["_seed_file"] = path.name
            items.append(row)
            n += 1
        if n == 0:
            problems.append(f"{path.name}: 0 条")
    seen: Dict[str, int] = {}
    for item in items:
        iid = item.get("id")
        if iid in seen:
            problems.append(f"重复 id: {iid} ({item.get('_seed_file')})")
        seen[iid] = seen.get(iid, 0) + 1
        for err in validate_item(item):
            problems.append(f"{item.get('_seed_file')}::{iid}: {err}")
    return items, problems


def statement_fingerprint(stmt: str) -> str:
    return re.sub(r"[^0-9a-zA-Z\u4e00-\u9fff]+", "", (stmt or "").lower())


def build(quiet: bool = False, check_only: bool = False) -> Dict[str, Any]:
    items, problems = load_seeds()
    if not items:
        raise SystemExit("没有可构建的 seeds")
    db_paths = open_optional_dbs()
    entities = load_entities()

    # ---- evidence resolve + counts
    evidence_rows: List[Dict[str, Any]] = []
    item_rows: List[Dict[str, Any]] = []
    now = now_iso()
    fp_groups: Dict[str, List[str]] = {}
    for item in items:
        resolved_refs = [resolve_evidence(r, db_paths) for r in item.get("evidence_refs") or []]
        item["_resolved_refs"] = resolved_refs
        ev_count = len(resolved_refs)
        indep = [r for r in resolved_refs if str(r.get("independence") or "INDEPENDENT") == "INDEPENDENT"]
        # ---- 时序合法：available_at 以“该知识最晚一份支撑证据的写入时间”为上界（证据 mtime），
        #      无 mtime 证据时退回 seed 声明值。这样 --before 不会返回“证据尚未出现”的条目。
        declared = _canon_iso(item["available_at"])
        ev_times = [(r.get("mtime"), r.get("kind"), r.get("ref")) for r in resolved_refs if r.get("mtime")]
        if ev_times:
            available_at = max(t for t, _, _ in ev_times)
            basis = "evidence_mtime_max"
        else:
            available_at = declared
            basis = "seed_declared"
        evidence_available_at = [{"kind": k, "ref": ref, "mtime": t} for t, k, ref in ev_times]
        item_rows.append({
            "id": item["id"],
            "category": item["category"],
            "task_scope": item["task_scope"],
            "statement": item["statement"],
            "conditions_json": json.dumps(item.get("conditions") or [], ensure_ascii=False),
            "evidence_refs_json": json.dumps(resolved_refs, ensure_ascii=False),
            "counter_evidence_json": json.dumps(item.get("counter_evidence") or [], ensure_ascii=False),
            "protocol_tag": item["protocol_tag"],
            "available_at": available_at,
            "valid_from": available_at,
            "available_at_basis": basis,
            "evidence_available_at_json": json.dumps(evidence_available_at, ensure_ascii=False),
            "declared_available_at": declared,
            "superseded_by": item.get("superseded_by"),
            "confidence": float(item["confidence"]),
            "quality_grade": item["quality_grade"],
            "tags": " ".join(str(t) for t in (item.get("tags") or [])),
            "entities": " ".join(str(e) for e in (item.get("entities") or [])),
            "round": item.get("round"),
            "evidence_count": ev_count,
            "independent_evidence_count": len(indep),
            "supersedes_count": 0,
            "search_text": search_text_for(item),
            "derivation": item.get("derivation") or f"agent-kb:seed:{item.get('_seed_file')}",
            "created_at": item.get("created_at") or now,
            "updated_at": now,
        })
        for i, r in enumerate(resolved_refs):
            evidence_rows.append({
                "evidence_id": f"ev:{item['id']}:{i:02d}",
                "item_id": item["id"],
                "kind": r.get("kind"),
                "ref": r.get("ref"),
                "locator": r.get("locator"),
                "note": r.get("note"),
                "independence": str(r.get("independence") or "INDEPENDENT"),
                "resolved": int(r.get("resolved") or 0),
                "resolution": r.get("resolution"),
                "sha256": r.get("sha256"),
                "verified_at": now,
            })
        fp = statement_fingerprint(item["statement"])
        fp_groups.setdefault(fp, []).append(item["id"])

    # ---- lineage
    lineage_rows: List[Dict[str, Any]] = []
    by_id = {row["id"]: row for row in item_rows}
    for item in items:
        sup = item.get("superseded_by")
        if sup and sup in by_id:
            by_id[sup]["supersedes_count"] += 1
            lineage_rows.append({
                "lineage_id": f"lin:{item['id']}:superseded_by:{sup}",
                "from_id": sup, "to_id": item["id"], "relation": "supersedes",
                "note": "显式 superseded_by", "created_at": now,
            })
        for rel in item.get("relations") or []:
            to_id = rel.get("to")
            if to_id not in by_id:
                problems.append(f"{item['id']}: relations.to 不存在 {to_id!r}")
                continue
            lineage_rows.append({
                "lineage_id": f"lin:{item['id']}:{rel.get('relation')}:{to_id}",
                "from_id": item["id"], "to_id": to_id,
                "relation": str(rel.get("relation") or "refines"),
                "note": rel.get("note") or "", "created_at": now,
            })
    for fp, ids in fp_groups.items():
        if len(ids) > 1:
            for other in ids[1:]:
                lineage_rows.append({
                    "lineage_id": f"lin:{ids[0]}:duplicate:{other}",
                    "from_id": ids[0], "to_id": other, "relation": "duplicate",
                    "note": "statement 归一化后重复（疑似单次实验重复上报）", "created_at": now,
                })

    # ---- entity index
    entity_rows = build_entity_index(items, entities)

    # ---- crosscheck
    crosscheck_rows, crosscheck_stats = run_crosschecks(db_paths)
    db_summary = db_facts(db_paths)

    # 交叉验证通过后，为对应知识条目补一条“统一实验库”证据链接。
    # 独立性标 CORRELATED：同一次实验的报告与库记录不是两份独立证据，不能虚增支持数。
    item_by_id = {r["id"]: r for r in item_rows}
    n_db_evidence = 0
    for row in crosscheck_rows:
        if row["status"] != "match":
            continue
        try:
            linked_ids = json.loads(row["item_ids"] or "[]")
        except json.JSONDecodeError:
            linked_ids = []
        for iid in linked_ids:
            if iid not in item_by_id:
                continue
            evidence_rows.append({
                "evidence_id": f"evx:{iid}:{row['id']}",
                "item_id": iid,
                "kind": "sql",
                "ref": f"r32-p0/data/r32p0_experiments.sqlite#{row['id']}",
                "locator": row["claim"],
                "note": f"统一实验库交叉验证 match；observed={row['observed']}",
                "independence": "CORRELATED",
                "resolved": 1,
                "resolution": "found",
                "sha256": sha256_file(DATA_DB),
                "verified_at": row["checked_at"],
            })
            item_by_id[iid]["evidence_count"] += 1
            n_db_evidence += 1

    for conn in db_paths.values():
        if conn is not None:
            conn.close()

    self_check = _self_check(items, item_rows, evidence_rows, crosscheck_stats, problems)

    summary = {
        "generated_at": now,
        "kb_db": str(KB_DB),
        "data_db": str(DATA_DB),
        "data_db_present": DATA_DB.exists(),
        "common_py_reused": COMMON_OK,
        "seed_files": sorted({i.get("_seed_file") for i in items}),
        "n_items": len(item_rows),
        "by_category": _count(item_rows, "category"),
        "by_task": _count(item_rows, "task_scope"),
        "by_grade": _count(item_rows, "quality_grade"),
        "by_protocol": _count(item_rows, "protocol_tag"),
        "by_confidence_bucket": _conf_buckets(item_rows),
        "availability": {
            "by_basis": _count(item_rows, "available_at_basis"),
            "by_day": dict(sorted(_count(
                [{"d": str(r["available_at"])[:10]} for r in item_rows], "d").items())),
            "min": min((r["available_at"] for r in item_rows), default=None),
            "max": max((r["available_at"] for r in item_rows), default=None),
            "declared_not_used_when_later_than_evidence": sum(
                1 for r in item_rows
                if r["declared_available_at"] and r["available_at"]
                and str(r["declared_available_at"]) > str(r["available_at"])),
        },
        "temporal": _temporal_summary(item_rows, "2026-11-24T00:00:00+08:00"),
        "evidence": {
            "n_links": len(evidence_rows),
            "n_items_with_evidence": sum(1 for r in item_rows if r["evidence_count"] > 0),
            "coverage": round(sum(1 for r in item_rows if r["evidence_count"] > 0) / max(1, len(item_rows)), 4),
            "resolved_links": sum(1 for e in evidence_rows if e["resolved"]),
            "resolution_rate": round(sum(1 for e in evidence_rows if e["resolved"]) / max(1, len(evidence_rows)), 4),
            "by_resolution": _count(evidence_rows, "resolution"),
            "by_kind": _count(evidence_rows, "kind"),
            "pending_db_links": sum(1 for e in evidence_rows if e["resolution"] == "pending_db"),
            "n_db_crosscheck_evidence": n_db_evidence,
        },
        "superseded": {
            "n_superseded": sum(1 for r in item_rows if r["superseded_by"]),
            "supersedes_links": sum(1 for r in item_rows if r["supersedes_count"]),
        },
        "entities": {
            "n_entities": len(entity_rows),
            "by_type": _count(entity_rows, "entity_type"),
            "n_entities_with_items": sum(1 for e in entity_rows if e["n_items"] > 0),
        },
        "lineage": {
            "n_links": len(lineage_rows),
            "by_relation": _count(lineage_rows, "relation"),
        },
        "crosscheck": crosscheck_stats,
        "crosscheck_failures": crosscheck_stats.get("failures", []),
        "db_facts": db_summary,
        "self_check": self_check,
        "problems": problems,
    }

    if check_only:
        return summary

    # ---- write DB
    tmp = KB_DB.with_suffix(".sqlite.tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(str(tmp))
    con.executescript((KB_DIR / "schema.sql").read_text(encoding="utf-8"))
    con.executemany(
        "INSERT OR REPLACE INTO knowledge_items ("
        "id,category,task_scope,statement,conditions_json,evidence_refs_json,counter_evidence_json,"
        "protocol_tag,available_at,valid_from,available_at_basis,evidence_available_at_json,declared_available_at,"
        "superseded_by,confidence,quality_grade,tags,entities,round,"
        "evidence_count,independent_evidence_count,supersedes_count,search_text,derivation,created_at,updated_at)"
        " VALUES (:id,:category,:task_scope,:statement,:conditions_json,:evidence_refs_json,:counter_evidence_json,"
        ":protocol_tag,:available_at,:valid_from,:available_at_basis,:evidence_available_at_json,:declared_available_at,"
        ":superseded_by,:confidence,:quality_grade,:tags,:entities,:round,"
        ":evidence_count,:independent_evidence_count,:supersedes_count,:search_text,:derivation,:created_at,:updated_at)",
        item_rows,
    )
    con.executemany(
        "INSERT OR REPLACE INTO evidence (evidence_id,item_id,kind,ref,locator,note,independence,"
        "resolved,resolution,sha256,verified_at) VALUES (:evidence_id,:item_id,:kind,:ref,:locator,:note,"
        ":independence,:resolved,:resolution,:sha256,:verified_at)",
        evidence_rows,
    )
    con.executemany(
        "INSERT OR REPLACE INTO entity_index (entity_id,entity_type,name,aliases_json,description,"
        "item_ids_json,n_items) VALUES (:entity_id,:entity_type,:name,:aliases_json,:description,:item_ids_json,:n_items)",
        [{
            "entity_id": e["entity_id"], "entity_type": e["entity_type"], "name": e["name"],
            "aliases_json": json.dumps(e["aliases"], ensure_ascii=False),
            "description": e["description"],
            "item_ids_json": json.dumps(e["item_ids"], ensure_ascii=False),
            "n_items": e["n_items"],
        } for e in entity_rows],
    )
    con.executemany(
        "INSERT OR REPLACE INTO lineage (lineage_id,from_id,to_id,relation,note,created_at)"
        " VALUES (:lineage_id,:from_id,:to_id,:relation,:note,:created_at)",
        lineage_rows,
    )
    con.executemany(
        "INSERT OR REPLACE INTO crosscheck (id,item_ids,claim,expected,observed,source_sql,source_db,status,checked_at,note)"
        " VALUES (:id,:item_ids,:claim,:expected,:observed,:source_sql,:source_db,:status,:checked_at,:note)",
        crosscheck_rows,
    )
    con.executemany("INSERT INTO knowledge_fts(item_id,search_text) VALUES (?,?)",
                    [(r["id"], r["search_text"]) for r in item_rows])
    meta = {
        "generated_at": now,
        "n_items": len(item_rows),
        "n_evidence": len(evidence_rows),
        "n_entities": len(entity_rows),
        "n_lineage": len(lineage_rows),
        "data_db": str(DATA_DB),
        "data_db_present": str(DATA_DB.exists()),
        "builder": "agent-kb/build_kb.py:v1",
        "common_py_reused": str(COMMON_OK),
    }
    con.executemany("INSERT OR REPLACE INTO kb_meta(key,value) VALUES (?,?)",
                    [(k, str(v)) for k, v in meta.items()])
    con.commit()
    con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    con.commit()
    con.close()
    # WAL 文件合并后替换正式文件
    if KB_DB.exists():
        KB_DB.unlink()
    shutil.move(str(tmp), str(KB_DB))
    for suffix in ("-wal", "-shm"):
        p = Path(str(KB_DB) + suffix)
        if p.exists():
            p.unlink()

    summary["kb_db_bytes"] = KB_DB.stat().st_size
    summary["kb_sha256"] = sha256_file(KB_DB)
    fts_check = _verify_fts(KB_DB, [r["id"] for r in item_rows])
    summary["self_check"]["fts_probe"] = fts_check
    if not quiet:
        print(json.dumps({k: summary[k] for k in ("n_items", "by_category", "by_task", "evidence",
                                                  "crosscheck", "problems")},
                         ensure_ascii=False, indent=2))
    return summary


def _canon_iso(value: str) -> Optional[str]:
    dt = _parse_iso(value or "")
    if dt is None:
        return value
    return dt.isoformat(timespec="seconds")


def _temporal_summary(item_rows: List[Dict[str, Any]], cutoff: str) -> Dict[str, Any]:
    """时序合法性自检：统计 cutoff 之前/之后可用的条目，以及 R31 结论是否全部晚于 cutoff。"""
    cut = _parse_iso(cutoff)
    cut_ts = cut.timestamp() if cut else None
    before = after = 0
    r31_late = 0
    r31_total = 0
    for r in item_rows:
        ts = _parse_iso(r["available_at"])
        is_r31 = "R31" in " ".join([str(r.get("round") or ""), str(r.get("tags") or ""),
                                    str(r.get("statement") or "")])
        if is_r31:
            r31_total += 1
        if cut_ts is not None and ts is not None:
            if ts.timestamp() <= cut_ts:
                before += 1
            else:
                after += 1
                if is_r31:
                    r31_late += 1
    return {
        "cutoff": cutoff,
        "n_available_before_cutoff": before,
        "n_available_after_cutoff": after,
        "r31_items_total": r31_total,
        "r31_items_after_cutoff": r31_late,
        "r31_all_after_cutoff": r31_total > 0 and r31_late == r31_total,
    }


def _count(rows: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in rows:
        k = str(r.get(key))
        out[k] = out.get(k, 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def _conf_buckets(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    buckets = {"0.0-0.5": 0, "0.5-0.7": 0, "0.7-0.9": 0, "0.9-1.0": 0}
    for r in rows:
        c = float(r["confidence"])
        if c < 0.5:
            buckets["0.0-0.5"] += 1
        elif c < 0.7:
            buckets["0.5-0.7"] += 1
        elif c < 0.9:
            buckets["0.7-0.9"] += 1
        else:
            buckets["0.9-1.0"] += 1
    return buckets


def _self_check(items, item_rows, evidence_rows, crosscheck_stats, problems) -> Dict[str, Any]:
    ids = [r["id"] for r in item_rows]
    checks: Dict[str, Any] = {}
    checks["unique_ids"] = len(ids) == len(set(ids))
    checks["every_item_has_evidence"] = all(r["evidence_count"] > 0 for r in item_rows)
    checks["temporal_fields_complete"] = all(r["available_at"] and r["valid_from"] for r in item_rows)
    checks["protocol_tag_set"] = all(r["protocol_tag"] in PROTOCOLS for r in item_rows)
    checks["grades_valid"] = all(r["quality_grade"] in GRADES for r in item_rows)
    checks["category_valid"] = all(r["category"] in CATEGORIES for r in item_rows)
    checks["task_scope_valid"] = all(r["task_scope"] in TASKS for r in item_rows)
    checks["seed_validation_problems"] = len(problems)
    checks["db_crosscheck"] = {
        "db_present": bool(crosscheck_stats.get("db_present")),
        "total": crosscheck_stats.get("total", 0),
        "match": crosscheck_stats.get("match", 0),
        "mismatch": crosscheck_stats.get("mismatch", 0),
        "pending_db": crosscheck_stats.get("pending_db", 0),
        "error": crosscheck_stats.get("error", 0),
        "n_claims_ok": crosscheck_stats.get("match", 0) >= 10,
    }
    if crosscheck_stats.get("db_present"):
        checks["db_crosscheck_ok"] = (crosscheck_stats.get("mismatch", 0) == 0
                                      and crosscheck_stats.get("error", 0) == 0
                                      and checks["db_crosscheck"]["n_claims_ok"])
    checks["pass"] = all(v is True for k, v in checks.items()
                         if isinstance(v, bool)) and not problems
    checks["duplicate_statements"] = sorted(
        {g for g in _dup_statements(item_rows)}, )
    if not checks["pass"] and crosscheck_stats.get("failures"):
        checks["crosscheck_failures"] = crosscheck_stats["failures"]
    return checks


def _dup_statements(item_rows) -> List[str]:
    groups: Dict[str, List[str]] = {}
    for r in item_rows:
        groups.setdefault(statement_fingerprint(r["statement"]), []).append(r["id"])
    return ["/".join(v) for v in groups.values() if len(v) > 1]


def _verify_fts(db_path: Path, ids: List[str]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"ok": False}
    if not db_path.exists():
        return out
    con = sqlite3.connect(str(db_path))
    try:
        n = con.execute("select count(*) from knowledge_fts").fetchone()[0]
        sample = con.execute("select item_id, search_text from knowledge_fts limit 1").fetchone()
        probes = []
        if sample:
            toks = [t for t in sample[1].split() if len(t) >= 2][:3]
            for tok in toks:
                hit = con.execute("select count(*) from knowledge_fts where knowledge_fts match ?",
                                  ('"%s"' % tok,)).fetchone()[0]
                probes.append({"token": tok, "hits": hit})
        out = {
            "ok": n == len(ids) and all(p["hits"] > 0 for p in probes) if probes else n == len(ids),
            "n_fts_rows": n,
            "n_items": len(ids),
            "probes": probes,
        }
    except sqlite3.Error as exc:
        out = {"ok": False, "error": str(exc)}
    finally:
        con.close()
    return out


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="R32-P0 知识库构建器")
    ap.add_argument("--check", action="store_true", help="只校验并输出 summary 草案，不写库")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--summary-out", default=str(SUMMARY_PATH))
    args = ap.parse_args(argv)
    summary = build(quiet=args.quiet, check_only=args.check)
    if not args.check:
        Path(args.summary_out).write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        if not args.quiet:
            print(f"[build_kb] written {KB_DB} ({summary.get('kb_db_bytes')} bytes), summary -> {args.summary_out}")
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2, default=str))
    return 0 if summary["self_check"].get("pass") else 1


if __name__ == "__main__":
    sys.exit(main())
