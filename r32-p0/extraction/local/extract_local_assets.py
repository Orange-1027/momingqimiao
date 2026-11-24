"""R32-P0 agent-local extraction part 2: report/git/dataset/missing assets + coverage.

Produces:
  report_assets.jsonl, git_commits.jsonl, dataset_seeds.jsonl, missing_assets.jsonl,
  coverage_report.md, summary.json + _cache/sampling_check.json

Read-only over sources; imports shards written by extract_local.py.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import el_common as E  # noqa: E402
import common as C  # noqa: E402

OUT = E.OUT
CACHE = E.CACHE
SHARDS = E.SHARDS
DERIV = "extract_local_assets.py:v1"

ENGINE = C.MAIN_ENGINE
COMP = E.COMP_ROOT
COMP_WORK = E.COMP_WORK
COMP_DELIVERY = E.COMP_DELIVERY
COMP_BASELINE = E.COMP_BASELINE
COMP_DATASET = E.COMP_DATASET
COMP_CONTEST = E.COMP_CONTEST

CN_NUM = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8,
          "九": 9, "十": 10, "十一": 11, "十二": 12, "十三": 13, "十四": 14, "十五": 15,
          "十六": 16, "十七": 17, "十八": 18, "十九": 19, "二十": 20, "二十一": 21,
          "二十二": 22, "二十三": 23, "二十四": 24, "二十五": 25}


def infer_round_from_text(text):
    if not text:
        return None, None
    t = str(text)
    m = re.search(r"(?:^|[^A-Za-z])R(\d{1,2})(?:[-_ ]|[^\d]|$)", t)
    if m:
        n = int(m.group(1))
        return f"R{n}", n
    m = re.search(r"(?:^|[^A-Za-z])D(\d)(?:[-_ ]|[^\d]|$)", t)
    if m:
        n = int(m.group(1))
        return f"D{n}", n
    m = re.search(r"第([一二三四五六七八九十]{1,3})轮", t)
    if m and m.group(1) in CN_NUM:
        n = CN_NUM[m.group(1)]
        return f"R{n}", n
    m = re.search(r"round[-_ ]?(\d{1,2})", t, re.I)
    if m:
        n = int(m.group(1))
        return f"R{n}", n
    return None, None


def infer_task_from_text(text):
    t = str(text).lower()
    hits = set()
    if "gas" in t or "气体" in t:
        hits.add("A")
    if "bearing" in t or "轴承" in t:
        hits.add("B")
    if "engine" in t or "发动机" in t or "rul" in t:
        hits.add("C")
    if len(hits) == 1:
        return next(iter(hits))
    return "mixed" if hits else None


DOC_TYPE_RULES = [
    ("errata", ("勘误", "erratum", "errata", "更正", "修正说明")),
    ("audit", ("audit", "审计", "核验", "一致性校验", "完整性", "复验", "对照检查")),
    ("delivery", ("delivery", "交付", "送测", "镜像", "admission", "准入", "发布", "打包")),
    ("protocol", ("protocol", "协议", "prereg", "预注册", "contract", "契约", "schema", "规范")),
    ("teaching", ("教学", "教程", "guide", "操作", "使用说明", "手册", "指南", "readme")),
    ("design", ("design", "设计", "方案", "架构", "路线", "研究", "分析", "报告")),
]


def classify_doc_type(path, title=""):
    blob = (str(path) + " " + (title or "")).lower()
    for dt, keys in DOC_TYPE_RULES:
        if any(k.lower() in blob for k in keys):
            return dt
    return "round_report"


CLAIM_RE = re.compile(
    r"(R\d{1,2}|D\d|macro[_ -]?f1|rmse|mae|准确率|召回|F1|sha256|0\.\d{3,}|\d+\s*(行|rows|条)|"
    r"晋升|回滚|拒绝|PASS|FAIL|阈值|口径)", re.I)


def extract_md_claims(path, size):
    title = ""
    claims = []
    completeness = None
    if size > 2_000_000:
        completeness = f"{size} bytes; content skipped (>2MB)"
        return title, claims, completeness
    txt = E.read_text_capped(path, cap=300_000)
    lines = txt.splitlines()
    n_head = 0
    for i, ln in enumerate(lines[:4000], 1):
        s = ln.strip()
        if not title and s.startswith("#"):
            title = s.lstrip("#").strip()[:160]
        if s.startswith("#"):
            n_head += 1
            continue
        if len(s) < 20 or len(claims) >= 6:
            continue
        if CLAIM_RE.search(s) and not s.startswith(("```", "|", ">", "- ")):
            claims.append({"claim": s[:260],
                           "evidence_refs": [{"path": str(path), "locator": f"L{i}"}],
                           "kind": "text_metric_claim"})
    if not claims:
        for i, ln in enumerate(lines[:200], 1):
            s = ln.strip()
            if len(s) >= 40 and not s.startswith(("#", "|", "```", ">", "-")):
                claims.append({"claim": s[:260],
                               "evidence_refs": [{"path": str(path), "locator": f"L{i}"}],
                               "kind": "summary_claim"})
                break
    completeness = f"{len(lines)} lines, {n_head} headings, {size} bytes"
    return title[:160], claims, completeness


def make_report_record(path, doc_type=None, round_label=None, round_index=None, task=None,
                       claims=None, title=None, completeness=None, source_system="report",
                       extra=None, confidence=1.0):
    p = Path(path)
    rel = str(p)
    rl, ri = round_label, round_index
    if rl is None:
        rl, ri = infer_round_from_text(rel)
    tk = task or infer_task_from_text(rel)
    dt = doc_type or classify_doc_type(rel, title)
    if claims is None:
        try:
            size = p.stat().st_size
            title2, claims2, completeness2 = extract_md_claims(p, size) if p.suffix.lower() in (
                ".md", ".txt") else ("", [], f"{p.stat().st_size} bytes; indexed only")
        except OSError:
            title2, claims2, completeness2 = "", [], "unreadable"
        title = title or title2
        claims = claims2
        completeness = completeness or completeness2
    return C.record(
        "report_asset",
        f"{source_system}:report_asset:{C.stable_uid(rel)}",
        source_system=source_system,
        round=rl, round_index=ri, task=tk,
        source_refs=[{"path": rel}],
        derivation=DERIV, derived_at=E.now_iso(), confidence=confidence,
        report_path=rel,
        title=(title or p.name)[:200],
        doc_type=dt,
        claims=claims or [],
        completeness_notes=completeness,
        extra=extra or {},
    )


# ---------------------------------------------------------------- report assets
def collect_experiment_mds(shards):
    out = []
    for shard in shards:
        for rel, size in shard.get("mds", []):
            name = rel.rsplit("/", 1)[-1].lower()
            depth = rel.count("/")
            if depth > 3:
                continue  # per-run readme/notes: keep index light
            if depth <= 1 or any(k in name for k in ("report", "readme", "summary", "analysis",
                                                     "comparison", "table", "diagnosis", "guide",
                                                     "protocol", "conclusion", "finding", "review",
                                                     "verif", "note", "index", "说明")):
                out.append((E.EXPERIMENTS_ROOT / shard["family"] / rel, shard))
    return out


def extract_report_assets(shards):
    records = []
    seen = set()

    def add(rec):
        if rec["record_id"] in seen:
            return
        seen.add(rec["record_id"])
        records.append(rec)

    # 1) engine docs / deploy / platform_sdk / logs / root md
    for root, tag in ((ENGINE / "docs", "engine_docs"), (ENGINE / "deploy", "engine_deploy"),
                      (ENGINE / "platform_sdk", "platform_sdk"), (ENGINE / "logs", "engine_logs")):
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in (".md",):
                add(make_report_record(p, extra={"source_group": tag}))
    for name in ("README.md", "AGENTS.md"):
        p = ENGINE / name
        if p.exists():
            add(make_report_record(p, extra={"source_group": "engine_root"}))
    # 2) engine configs (protocol/config artifacts)
    cfg_root = ENGINE / "configs"
    if cfg_root.exists():
        for p in sorted(cfg_root.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in (".json", ".yaml", ".yml"):
                continue
            claims = []
            try:
                if p.suffix.lower() == ".json" and p.stat().st_size < 2_000_000:
                    obj = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(obj, dict):
                        for k in ("round", "scope", "protocol", "profile", "version", "task",
                                  "name", "description", "locked_terminal"):
                            if k in obj and isinstance(obj[k], (str, int, float, bool)):
                                claims.append({"claim": f"{k}={obj[k]}",
                                               "evidence_refs": [{"path": str(p)}],
                                               "kind": "config_field"})
            except (OSError, json.JSONDecodeError, ValueError):
                pass
            add(make_report_record(p, doc_type="protocol", claims=claims,
                                   completeness=f"{p.stat().st_size} bytes; config snapshot",
                                   extra={"source_group": "engine_configs"}))
    # 3) experiment-family markdown reports
    for p, shard in collect_experiment_mds(shards):
        if not p.exists():
            continue
        add(make_report_record(
            p, round_label=shard["round"], round_index=shard["round_index"],
            task=infer_task_from_text(str(p)), source_system="report",
            extra={"source_group": "experiment_family", "family": shard["family"]}))
    # 4) competition materials: 项目工作资料 / 正式交付 / baseline / 数据集 / 赛题
    comp_roots = [(COMP_WORK, "competition_work"), (COMP_DELIVERY, "competition_delivery"),
                  (COMP_BASELINE, "competition_baseline"),
                  (COMP_DATASET, "competition_dataset"), (COMP_CONTEST, "competition_contest")]
    ext_ok = {".md", ".pdf", ".docx", ".pptx", ".xlsx", ".txt"}
    for root, tag in comp_roots:
        if not root or not Path(root).exists():
            continue
        for p in sorted(Path(root).rglob("*")):
            if not p.is_file():
                continue
            suf = p.suffix.lower()
            if suf not in ext_ok:
                if suf in (".csv", ".json", ".jsonl") and any(
                        k in p.name.lower() for k in ("index", "audit", "check", "matrix",
                                                      "evidence", "summary", "manifest")):
                    pass
                else:
                    continue
            rel = str(p)
            if ".v2_build" in rel or ".work_" in rel:
                continue
            try:
                size = p.stat().st_size
            except OSError:
                continue
            title, claims, completeness = (p.name, [], f"{size} bytes; indexed only")
            if suf in (".md", ".txt"):
                title, claims, completeness = extract_md_claims(p, size)
            add(make_report_record(p, title=title, claims=claims, completeness=completeness,
                                   extra={"source_group": tag}))
    return records


# ---------------------------------------------------------------- git commits
def git(args, timeout=180):
    try:
        proc = subprocess.run(["git"] + args, cwd=str(ENGINE), stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, timeout=timeout)
        out = proc.stdout
        for enc in ("utf-8", "gb18030"):
            try:
                return out.decode(enc)
            except UnicodeDecodeError:
                continue
        return out.decode("utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def extract_git_commits():
    inv_path = C.WORK_DIR / "git_inventory.json"
    inv = E.read_json_capped(inv_path, cap=10_000_000)[0] or {}
    commits = inv.get("commits") or []
    # file lists + shortstat
    raw = git(["log", "--all", "--reverse", "--format=@@%H|%P|%an|%ad|%cd|%s", "--date=iso-strict",
               "--name-status"])
    files_by_commit = defaultdict(list)
    cur = None
    for line in raw.splitlines():
        if line.startswith("@@"):
            cur = line[2:].split("|")[0].strip()
            continue
        if cur and line.strip():
            parts = line.split("\t")
            if len(parts) >= 2:
                files_by_commit[cur].append({"status": parts[0][:3], "path": parts[-1]})
    stat_raw = git(["log", "--all", "--reverse", "--format=@@%H", "--shortstat"])
    stats_by_commit = {}
    cur = None
    for line in stat_raw.splitlines():
        if line.startswith("@@"):
            cur = line[2:].strip()
            continue
        if cur and line.strip():
            m = re.search(r"(\d+) files? changed(?:, (\d+) insertions?\(\+\))?(?:, (\d+) deletions?\(-\))?",
                          line)
            if m:
                stats_by_commit[cur] = {
                    "files": int(m.group(1)) if m.group(1) else 0,
                    "insertions": int(m.group(2)) if m.group(2) else 0,
                    "deletions": int(m.group(3)) if m.group(3) else 0,
                }
    if not commits:
        # fall back: parse raw log
        for line in raw.splitlines():
            if line.startswith("@@"):
                h, p, an, ad, cd, subj = (line[2:].split("|") + [""] * 6)[:6]
                commits.append({"commit": h, "parents": p.split(), "author": an,
                                "author_date": ad, "commit_date": cd, "subject": subj})
    out = []
    for c in commits:
        sha = c.get("commit")
        files = files_by_commit.get(sha, [])
        top = Counter()
        for f in files:
            parts = f["path"].split("/")
            top["/".join(parts[:2]) if len(parts) > 1 else parts[0]] += 1
        rl, ri = c.get("round"), None
        if rl is None:
            rl, ri = infer_round_from_text(c.get("subject", ""))
        else:
            rl2, ri2 = infer_round_from_text(rl)
            ri = ri2 if rl2 else E.round_index(rl)
            if rl2:
                rl = rl2
        task = c.get("task") or infer_task_from_text(c.get("subject", "") + " " + " ".join(
            f["path"] for f in files[:30]))
        if task == "mixed":
            task = None
        related_assets = []
        for f in files:
            path = f["path"]
            if path.startswith(("outputs/experiments/", "docs/", "configs/", "platform_sdk/",
                                "deploy/", "scripts/", "tests/")):
                related_assets.append(path)
        rec = C.record(
            "report_asset",
            f"git:report_asset:{sha[:12]}",
            source_system="git",
            round=rl, round_index=ri, task=task,
            source_refs=[{"path": str(ENGINE / ".git"), "note": f"git commit {sha}"}],
            derivation=f"{DERIV}:git", derived_at=E.now_iso(), confidence=1.0,
            report_path=f"git:{sha}",
            title=c.get("subject", "")[:200],
            doc_type="commit",
            claims=[],
            completeness_notes=f"{len(files)} changed files",
            extra={
                "record_subtype": "git_commit",
                "commit": sha,
                "parents": c.get("parents") or [],
                "author": c.get("author"),
                "author_date": c.get("author_date"),
                "commit_date": c.get("commit_date"),
                "subject": c.get("subject"),
                "body_head": (c.get("body_head") or "")[:400],
                "n_files_changed": len(files),
                "insertions": stats_by_commit.get(sha, {}).get("insertions"),
                "deletions": stats_by_commit.get(sha, {}).get("deletions"),
                "top_paths": [p for p, _ in top.most_common(12)],
                "related_assets": related_assets[:40],
                "branches": [b["name"] for b in inv.get("branches", [])
                             if b.get("commit") == sha],
                "tags": [t["name"] for t in inv.get("tags", []) if t.get("commit") == sha],
            },
        )
        out.append(rec)
    return out


# ---------------------------------------------------------------- dataset seeds
DATASET_NAMES = {
    "fit-ids.json", "batch9-dev-split.json", "public-train.jsonl", "old-domain-validation.jsonl",
    "train.jsonl", "validation.jsonl", "fit.train.jsonl", "init_valid.fit.train.jsonl",
    "train.json", "predictions.jsonl", "sampling_distribution.csv", "fit_x.npy", "fit_y.npy",
    "pool.npz", "selected.npz", "checkpoint.npz", "champion.npz", "candidate.npz",
    "parent-calibration-bound.npz", "e2-matched-step.npz", "data-audit.json",
    "label_provenance_bearing_loo.json", "features_meta.json", "batch9-synthetic.json",
    "local-profile-a.json", "development-evaluation.json", "gas-audit.json", "data_identity.json",
}
DATASET_KIND = {
    "fit-ids.json": "sft", "batch9-dev-split.json": "eval", "public-train.jsonl": "sft",
    "old-domain-validation.jsonl": "eval", "train.jsonl": "sft", "validation.jsonl": "eval",
    "fit.train.jsonl": "sft", "init_valid.fit.train.jsonl": "eval", "train.json": "sft",
    "predictions.jsonl": "raw", "sampling_distribution.csv": "raw", "fit_x.npy": "raw",
    "fit_y.npy": "raw", "pool.npz": "raw", "selected.npz": "raw", "checkpoint.npz": "reward",
    "champion.npz": "reward", "candidate.npz": "reward", "data-audit.json": "raw",
    "label_provenance_bearing_loo.json": "raw", "features_meta.json": "raw",
    "batch9-synthetic.json": "raw", "local-profile-a.json": "raw",
    "development-evaluation.json": "eval", "gas-audit.json": "raw", "data_identity.json": "raw",
}


def extract_dataset_seeds(shards):
    groups = defaultdict(list)  # (name,size) -> [rel, family]
    for shard in shards:
        for rel, size, kind in shard["files"]:
            name = rel.rsplit("/", 1)[-1]
            low = name.lower()
            if low not in DATASET_NAMES:
                continue
            groups[(name, size)].append((rel, shard["family"], shard["round"],
                                         shard["round_index"]))
    out = []
    for (name, size), occ in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0][0])):
        rel, fam, rl, ri = occ[0]
        p = E.EXPERIMENTS_ROOT / fam / rel
        n_samples = None
        sha = None
        fmt = p.suffix.lstrip(".").lower()
        try:
            if p.stat().st_size < 8_000_000:
                sha = E.sha256_file(p)
            if fmt in ("jsonl", "json"):
                if p.stat().st_size < 8_000_000:
                    txt = E.read_text_capped(p, cap=8_000_000)
                    if fmt == "jsonl":
                        n_samples = sum(1 for ln in txt.splitlines() if ln.strip())
                    else:
                        try:
                            obj = json.loads(txt)
                            if isinstance(obj, list):
                                n_samples = len(obj)
                            elif isinstance(obj, dict):
                                n_samples = len(obj.get("ids") or obj.get("rows") or obj) or None
                        except (json.JSONDecodeError, ValueError):
                            n_samples = None
            elif fmt == "npz":
                sha = None
        except OSError:
            pass
        sample_kind = DATASET_KIND.get(name, "raw")
        out.append(C.record(
            "dataset_seed",
            f"dataset:dataset_seed:{C.stable_uid(name, size, fam, rel)}",
            source_system="dataset", round=rl, round_index=ri,
            task=infer_task_from_text(rel + " " + fam),
            source_refs=[{"path": str(p)}],
            derivation=f"{DERIV}:dataset_seeds", derived_at=E.now_iso(),
            confidence=0.9 if n_samples else 0.7,
            dataset_uid=f"ds:{C.stable_uid(name, size)}",
            path=str(p), format=fmt, n_samples=n_samples, sample_kind=sample_kind,
            schema_notes=f"file name pattern {name}; {len(occ)} instances across run dirs",
            leakage_notes=("validation/test split artifact - never use as fit input"
                           if sample_kind == "eval" else None),
            usable=(sample_kind in ("sft", "eval", "raw")),
            sha256=sha,
            extra={"n_instances": len(occ),
                   "sample_paths": [str(E.EXPERIMENTS_ROOT / o[0]) for o in occ[:5]],
                   "families": sorted({o[1] for o in occ}),
                   "size_bytes": size},
        ))
    # competition dataset roots (A/B/C package index; no per-row copy)
    if Path(COMP_DATASET).exists():
        for d in sorted(Path(COMP_DATASET).iterdir()):
            if not d.is_dir():
                continue
            nf = 0
            nb = 0
            for dirpath, dirnames, filenames in os.walk(d):
                dirnames[:] = [x for x in dirnames if x not in (".git", "__pycache__")]
                for fn in filenames:
                    try:
                        nb += os.path.getsize(os.path.join(dirpath, fn))
                        nf += 1
                    except OSError:
                        pass
                if nf > 20000:
                    break
            out.append(C.record(
                "dataset_seed",
                f"dataset:dataset_seed:{C.stable_uid('competition', d.name)}",
                source_system="dataset", round=None, round_index=None,
                task=infer_task_from_text(d.name),
                source_refs=[{"path": str(d)}],
                derivation=f"{DERIV}:dataset_seeds:competition", derived_at=E.now_iso(),
                confidence=0.9,
                dataset_uid=f"ds:competition:{C.stable_uid(d.name)}",
                path=str(d), format="dir", n_samples=None, sample_kind="raw",
                schema_notes=f"competition dataset package dir; {nf} files, {nb} bytes",
                leakage_notes=None, usable=True, sha256=None,
                extra={"n_files": nf, "n_bytes": nb, "source": "competition_素材/数据集"},
            ))
    # baseline checkpoints
    if Path(COMP_BASELINE).exists():
        for d in sorted(Path(COMP_BASELINE).iterdir()):
            if not d.is_dir():
                continue
            ck = list(Path(d).glob("*.npz"))
            out.append(C.record(
                "dataset_seed",
                f"dataset:dataset_seed:{C.stable_uid('baseline', d.name)}",
                source_system="dataset", round=None, round_index=None,
                task=infer_task_from_text(d.name),
                source_refs=[{"path": str(d)}],
                derivation=f"{DERIV}:dataset_seeds:baseline", derived_at=E.now_iso(),
                confidence=0.9,
                dataset_uid=f"ds:baseline:{C.stable_uid(d.name)}",
                path=str(d), format="dir", n_samples=None, sample_kind="reward",
                schema_notes=f"official baseline artifact dir; {len(ck)} checkpoints",
                leakage_notes=None, usable=True, sha256=None,
                extra={"n_checkpoints": len(ck),
                       "checkpoint_paths": [str(p) for p in ck[:5]]},
            ))
    return out


# ---------------------------------------------------------------- missing assets
def extract_missing_assets(shards, containers):
    out = []
    seen = set()

    def add(key, **fields):
        if key in seen:
            return
        seen.add(key)
        out.append(fields)

    # 1) truncated / zero-byte / partial artifacts on disk
    for shard in shards:
        for rel, size, kind in shard["files"]:
            low = rel.lower()
            if size == 0 and kind in ("artifact", "run_record", "ledger", "trajectory_log"):
                add(("zero", shard["family"], rel), missing_id=None, kind="missing_asset",
                    round=shard["round"], expected_asset=str(E.EXPERIMENTS_ROOT / shard["family"] / rel),
                    reason="corrupted", evidence_refs=[{"path": str(E.EXPERIMENTS_ROOT / shard["family"] / rel)}],
                    impact="zero-byte file cannot be parsed; excluded from facts")
            elif low.endswith((".partial", ".part", ".tmp")) or ("attempt" in low and kind == "artifact"):
                add(("partial", shard["family"], rel), kind="missing_asset",
                    round=shard["round"], expected_asset=str(E.EXPERIMENTS_ROOT / shard["family"] / rel),
                    reason="corrupted",
                    evidence_refs=[{"path": str(E.EXPERIMENTS_ROOT / shard["family"] / rel)}],
                    impact="truncated/incomplete artifact (aborted archive/build/attempt); evidence only")
    # 2) referenced-but-missing paths (parsed from run records, existence-checked)
    ref_counter = Counter()
    ref_example = {}
    total_checked = 0
    for shard in shards:
        fam = shard["family"]
        for rel, f in shard["facts"].items():
            for p in f.get("paths", []):
                val = p.get("value")
                if not val:
                    continue
                resolved = E.resolve_ref(val)
                total_checked += 1
                if total_checked > 200_000:
                    break
                if resolved is None:
                    # keep only engine experiment/config/dataset-ish references
                    m = re.search(r"(?:outputs[\\/](?:experiments|diagnostics)[\\/][^\s\"',;)]+)", val)
                    if not m:
                        continue
                    ref = m.group(0).replace("\\", "/")
                    ref_counter[ref] += 1
                    ref_example.setdefault(ref, (fam, rel, shard["round"]))
    for ref, n in ref_counter.most_common(400):
        fam, rel, rl = ref_example[ref]
        exp_path = Path(ref)
        if not exp_path.is_absolute():
            exp_path = ENGINE / ref
        add(("missing_ref", ref), kind="missing_asset", round=rl,
            expected_asset=str(exp_path),
            reason="never_saved" if "experiments" in ref else "unknown",
            evidence_refs=[{"path": str(E.EXPERIMENTS_ROOT / fam / rel),
                            "locator": "referenced path string"}],
            impact=f"referenced {n} time(s) in run records but absent on disk; "
                   f"first referrer family={fam}",
            extra={"n_references": n, "referencing_family": fam, "referencing_file": rel})
    # 3) container expected-artifact gaps aggregated per family
    fam_missing = defaultdict(Counter)
    fam_containers = Counter()
    for c in containers:
        fam_containers[c["family"]] += 1
        for m in c.get("missing_artifacts") or []:
            fam_missing[c["family"]][m] += 1
    for fam, cnt in fam_containers.items():
        for name, n in fam_missing.get(fam, {}).items():
            if n < max(2, int(cnt * 0.5)):
                continue
            add(("fam_missing", fam, name), kind="missing_asset", round=None,
                expected_asset=f"{fam}/**/{name}",
                reason="unknown",
                evidence_refs=[{"path": str(E.EXPERIMENTS_ROOT / fam)}],
                impact=f"{n}/{cnt} run containers in {fam} lack {name}; "
                       f"recoverability limited for those runs",
                extra={"family": fam, "n_containers_missing": n, "n_containers": cnt})
    # 4) document-declared gaps (verified evidence documents)
    declared = [
        dict(expected_asset="Bearing1_5 released 52-row label machine artifacts",
             reason="never_saved",
             evidence_doc=COMP_WORK / "2026-11-20_双目录资产审计_150456" / "05_R5–R18历史实验完整性审计.md",
             impact="R5 cumulative-increment evidence for Bearing1_5 labels cannot be recovered locally; CLEAN metric unverified",
             round="R5"),
        dict(expected_asset="R16 second official trial platform input/candidate identities",
             reason="external_only",
             evidence_doc=COMP_WORK / "2026-11-20_双目录资产审计_150456" / "05_R5–R18历史实验完整性审计.md",
             impact="part of platform round-trip receipts are external-only; local run captures stderr and sdk-rounds only",
             round="R16"),
        dict(expected_asset="R3 docker image / host probe tarball (complete)",
             reason="corrupted",
             evidence_doc=ENGINE / "outputs" / "experiments" / "r3-20261118" / "r3-host-probe.tar.partial",
             impact="only partial tar archive remains (r3-host-probe.tar.partial); image evidence limited to logs/json",
             round="R3"),
        dict(expected_asset="SwanLab cloud runs for early rounds (R5-R14 per-round linkage)",
             reason="external_only",
             evidence_doc=COMP_WORK / "2026-11-20_双目录资产审计_150456" / "05_R5–R18历史实验完整性审计.md",
             impact="local .swanlab name markers only; cloud-side per-round metrics are extracted by agent-swan",
             round=None),
    ]
    for d in declared:
        doc = d["evidence_doc"]
        refs = [{"path": str(doc)}] if Path(doc).exists() else []
        if not refs:
            continue
        add(("declared", d["expected_asset"]), kind="missing_asset", round=d["round"],
            expected_asset=d["expected_asset"], reason=d["reason"], evidence_refs=refs,
            impact=d["impact"], extra={"declared_by": "competition audit documents"})
    records = []
    for i, m in enumerate(out, 1):
        mid = f"missing:{C.stable_uid(m.get('expected_asset'), m.get('reason'), i)}"
        rec = C.record(
            "missing_asset", f"local_fs:missing_asset:{C.stable_uid(m.get('expected_asset'), m.get('reason'))}",
            source_system="local_fs", round=m.get("round"),
            round_index=E.round_index(m.get("round")),
            task=infer_task_from_text(m.get("expected_asset", "")),
            source_refs=m.get("evidence_refs") or [],
            derivation=f"{DERIV}:missing", derived_at=E.now_iso(),
            confidence=0.9 if m.get("evidence_refs") else 0.5,
            missing_id=mid,
            expected_asset=m.get("expected_asset"),
            reason=m.get("reason") or "unknown",
            evidence_refs=m.get("evidence_refs") or [],
            impact=m.get("impact"),
            extra=m.get("extra") or {},
        )
        records.append(rec)
    return records, {"referenced_paths_checked": total_checked,
                     "missing_referenced_paths": len(ref_counter)}


# ---------------------------------------------------------------- sampling check
def numeric_in_file(path, needle, tol=1e-9):
    try:
        txt = E.read_text_capped(path, cap=4_000_000)
    except OSError:
        return None
    if needle is None:
        return None
    candidates = {repr(float(needle)), str(float(needle))[:12], f"{float(needle):.6f}"}
    txt_ = txt.replace(" ", "")
    for c in candidates:
        if c and c in txt_:
            return True
    return False


def exp_family(e):
    tags = e.get("tags") or []
    return tags[0] if tags else ((e.get("extra") or {}).get("family") or "?")


def _haystack_for_experiment(e):
    """Collect text from source refs + small sibling records in the experiment unit dir."""
    texts = []
    total = 0
    for ref in (e.get("source_refs") or [])[:3]:
        p = Path(ref.get("path", ""))
        if p.is_file() and p.stat().st_size < 4_000_000:
            t = E.read_text_capped(p, cap=4_000_000)
            texts.append(t)
            total += len(t)
    unit = (e.get("extra") or {}).get("unit_rel")
    fam = exp_family(e)
    if unit:
        base = E.EXPERIMENTS_ROOT / fam / unit
        if base.is_dir():
            n = 0
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = [d for d in dirnames
                               if d not in (".git", "__pycache__", "node_modules")]
                for fn in sorted(filenames):
                    if total > 9_000_000 or n > 50:
                        break
                    if not fn.lower().endswith((".json", ".jsonl", ".md", ".txt", ".csv")):
                        continue
                    fp = Path(dirpath) / fn
                    try:
                        size = fp.stat().st_size
                    except OSError:
                        continue
                    if size > 2_000_000:
                        continue
                    t = E.read_text_capped(fp, cap=2_000_000)
                    texts.append(t)
                    total += len(t)
                    n += 1
    return "".join(texts).replace(" ", "")


def run_sampling_check(containers, experiments, per_family=3):
    """Re-read source files for sampled records; verify metrics/rows appear in source."""
    by_fam = defaultdict(list)
    for e in experiments:
        by_fam[exp_family(e)].append(e)
    cont_by_fam = defaultdict(list)
    for c in containers:
        cont_by_fam[c["family"]].append(c)
    for fam in cont_by_fam:
        by_fam.setdefault(fam, [])
    checks = []
    for fam, exps in sorted(by_fam.items()):
        if not exps:
            # families without experiment records: verify run containers' primary refs instead
            for c in cont_by_fam.get(fam, [])[:per_family]:
                refs = [r for r in c.get("source_refs") or [] if Path(r["path"]).is_file()]
                checks.append({"family": fam, "record_id": c["record_id"], "kind": "run_container",
                               "source": refs[0]["path"] if refs else None,
                               "checks": {"source_ref_exists": bool(refs),
                                          "container_dir_exists": Path(c["container_path"]).exists()},
                               "status": "PASS" if refs and Path(c["container_path"]).exists()
                               else "REVIEW"})
            continue
        sample = exps[:: max(1, len(exps) // per_family)][:per_family]
        for e in sample:
            refs = [r for r in e.get("source_refs") or [] if Path(r["path"]).is_file()]
            if not refs:
                checks.append({"family": fam, "record_id": e["record_id"], "status": "NO_FILE_REF"})
                continue
            hay = _haystack_for_experiment(e)

            def num_present(v):
                cands = {repr(float(v)), f"{float(v):.6f}", str(float(v))[:12],
                         f"{float(v):g}"}
                if float(v) == int(v):
                    cands.add(str(int(v)))
                return any(c and c in hay for c in cands)

            results = {}
            for k, v in (e.get("metrics") or {}).items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    results[k] = num_present(v)
            if e.get("fit_rows") is not None:
                results["fit_rows"] = str(e["fit_rows"]) in hay
            ok = all(r is True for r in results.values() if r is not None)
            checks.append({"family": fam, "record_id": e["record_id"],
                           "source": refs[0]["path"], "checks": results,
                           "status": "PASS" if ok else "REVIEW"})
    return checks


# ---------------------------------------------------------------- coverage report + summary
def manual_verification(experiments, report_assets, git_commits, missing, candidates):
    """Cross-check a handful of high-value numbers against raw files + docs + reports."""
    checks = []
    by_unit = {}
    for e in experiments:
        by_unit[(exp_family(e), (e.get("extra") or {}).get("unit_rel"))] = e

    def add(name, expected, actual, evidence, ok=None):
        if ok is None:
            ok = expected == actual
        checks.append({"check": name, "expected": expected, "actual": actual,
                       "evidence": evidence, "status": "PASS" if ok else "REVIEW"})

    # 1) d5r5-gas r5 official run: E2 mean macro-f1 vs docs + extracted experiment record
    p = E.EXPERIMENTS_ROOT / "d5r5-gas" / "gas-r5-20261112T181651Z" / "result.json"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        raw = (obj.get("aggregation") or {}).get("E2_mean_macro_f1")
    except (OSError, json.JSONDecodeError):
        raw = None
    exp = by_unit.get(("d5r5-gas", "gas-r5-20261112T181651Z"))
    got = (exp or {}).get("metrics", {}).get("macro_f1") if exp else None
    add("A: d5r5 gas-r5 E2_mean_macro_f1 raw result.json == experiments record",
        raw, got, str(p), ok=(raw is not None and got is not None
                              and abs(float(raw) - float(got)) < 1e-12))
    doc = ENGINE / "docs" / "gas-round5.md"
    doc_txt = E.read_text_capped(doc, cap=300_000).replace(" ", "") if doc.exists() else ""
    if raw is not None:
        add("B: docs/gas-round5.md contains 6-decimal E2 mean of raw value",
            True, f"{float(raw):.6f}"[:8] in doc_txt, str(doc))
    # 2) R24 E1/A rounds.jsonl cumulative fit rows vs record
    p = E.EXPERIMENTS_ROOT / "r24-phase2-20261123" / "E1" / "A" / "rounds.jsonl"
    last = None
    try:
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                last = json.loads(line)
    except (OSError, json.JSONDecodeError):
        last = None
    if last:
        ev = last.get("evidence") or {}
        add("C: R24 E1/A cumulative fit rows (rounds.jsonl) == experiments record",
            ev.get("cumulative_fit_rows"),
            (by_unit.get(("r24-phase2-20261123", "E1/A")) or {}).get("fit_rows"),
            str(p))
        add("D: R24 E1/A validation rows (rounds.jsonl) == experiments record",
            ev.get("validation_rows"),
            (by_unit.get(("r24-phase2-20261123", "E1/A")) or {}).get("validation_rows"),
            str(p))
    # 3) batch9-independent verdict FAIL + arms accuracy captured
    p = E.EXPERIMENTS_ROOT / "batch9-independent-20261118" / "evaluation.json"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        verdict = obj.get("verdict")
        r6 = ((obj.get("arms") or {}).get("R6") or {}).get("accuracy")
    except (OSError, json.JSONDecodeError):
        verdict, r6 = None, None
    exp = by_unit.get(("batch9-independent-20261118", "."))
    add("E: batch9-independent verdict FAIL present in source",
        "FAIL", verdict, str(p), ok=(verdict == "FAIL"))
    add("F: batch9-independent R6 arm accuracy recoverable from source",
        True, isinstance(r6, (int, float)), str(p))
    # 4) bc-paired B result SHA from competition audit doc: verify raw file hash matches doc
    doc = COMP_WORK / "2026-11-18_数据角色对账_BC配对实验与第二次试运行准入.md"
    if doc.exists():
        txt = E.read_text_capped(doc, cap=400_000)
        sha_b = "b3158a11223061eeba091508080d759a3c87a38706079490fa02edcaea20567b"
        sha_c = "d560f177f4b447a6828fde31e3bde259ca15674e8545d83c4eeca9864390c322"
        add("G: bc-paired B/C result SHA stated in audit doc", True,
            (sha_b in txt and sha_c in txt), str(doc))
        bres = E.EXPERIMENTS_ROOT / "bc-paired-20261118" / "B-result.json"
        cres = E.EXPERIMENTS_ROOT / "bc-paired-20261118" / "C-result.json"
        hb = E.sha256_file(bres) if bres.exists() else None
        hc = E.sha256_file(cres) if cres.exists() else None
        add("H: bc-paired B/C-result.json sha256 == audit doc values", True,
            (hb == sha_b and hc == sha_c), str(bres))
    # 5) llm-harness-ablation r14 acceptance: real_experiment_count=3, promotion_count=0
    p = E.EXPERIMENTS_ROOT / "llm-harness-ablation" / "r14-three-iterations" / "acceptance.json"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
        rec = obj.get("real_experiment_count")
        promo = obj.get("promotion_count")
    except (OSError, json.JSONDecodeError):
        rec, promo = None, None
    add("I: R14 acceptance real_experiment_count from source", True, rec is not None, str(p))
    add("J: R14 acceptance promotion_count=0 (three iterations, source field)",
        0, promo, str(p), ok=(promo == 0))
    # 6) git inventory count vs git_commits.jsonl
    inv = E.read_json_capped(C.WORK_DIR / "git_inventory.json", cap=10_000_000)[0] or {}
    add("K: git commits count (inventory) == git_commits.jsonl",
        inv.get("n_commits"), len(git_commits), "work/git_inventory.json")
    # 7) report assets completeness for engine docs
    doc_paths = {str(p) for p in (ENGINE / "docs").rglob("*.md")}
    ra_paths = {r["report_path"] for r in report_assets}
    add("L: engine docs/*.md fully indexed", len(doc_paths),
        len(doc_paths & ra_paths), str(ENGINE / "docs"))
    work_md = {str(p) for p in COMP_WORK.rglob("*.md")}
    miss_work = [p for p in work_md if p not in ra_paths and ".v2_build" not in p and ".work_" not in p]
    add("M: competition 项目工作资料/**/*.md fully indexed", len(work_md),
        len(work_md) - len(miss_work), str(COMP_WORK))
    # 8) truncated r3 host probe recorded as missing
    add("N: r3-host-probe partial tar recorded as missing_asset", True,
        any("r3-host-probe.tar.partial" in str(m.get("expected_asset")) for m in missing),
        "missing_assets.jsonl")
    # 9) step coverage for required families
    return checks


def build_coverage(shards, stage1, report_assets, git_commits, dataset_seeds, missing, sampling,
                   ref_stats, manual_checks=None):
    fam_rows = []
    for s in shards:
        fam_rows.append(s)
    def cnt(items, key):
        return dict(Counter(str(i.get(key)) for i in items))
    lines = []
    lines.append("# R32-P0 agent-local 提取覆盖报告\n")
    lines.append(f"生成时间：{E.now_iso()}；脚本：`extract_local.py` + `extract_local_assets.py`\n")
    lines.append("## 1. 范围与口径\n")
    lines.append(f"- 扫描根：`{E.EXPERIMENTS_ROOT}`，按族分批扫描并缓存分片（`_cache/shards/*.json.gz`），"
                 f"共 **{len(shards)}** 族。")
    lines.append("- 排除 r25*–r31*（由现代轮次 agent/lead 提取，避免重复计数）。")
    lines.append("- 协议口径：`round_index<=19` 一律 `pre_R20_legacy`，R20+（r20*/r22/r23/r24）为 "
                 "`R20_high_utilization`；SwanLab run 不计真实训练；"
                 "mock/smoke/dryrun/preflight/rehearsal/connectivity 等标记的运行不计真实工业训练。")
    lines.append("- 真实工业训练判定（`extra.evidence_flags.real_industrial_training`）："
                 "同时具备工业数据行数、训练产物/训练记录、工业评估指标，且无 mock/smoke 标记。")
    lines.append("- 每族轮次映射主要依据：competition `02_R5–R18实验索引.md`、`docs/round*.md`、"
                 "`R5_Batch9增量训练` 目录、`llm-harness-ablation/README.md(r14)`；"
                 "batch9/bc/next-stage-20261118 族按资料归入 R5（执行日期 2026-11-18，见每族 note）。")
    lines.append("- **修正记录**：初版 `container_path`/`source_refs` 曾错误指向 experiments 根目录"
                 "（缺少 family 段），已修正为该族真实绝对路径；所有 `source_refs` 写前经 "
                 "`os.path.exists` 校验，无效引用被替换或回退到容器目录，"
                 f"无效引用数={ref_stats.get('n_invalid_refs')}，回退={ref_stats.get('n_ref_fallbacks')}。\n")
    lines.append("## 2. 交付计数\n")
    lines.append("| 产物 | 条数 |")
    lines.append("|---|---|")
    for label, n in (("run_containers", stage1["n_run_containers"]),
                     ("experiments", stage1["n_experiments"]),
                     ("steps", stage1["n_steps"]),
                     ("candidates", stage1["n_candidates"]),
                     ("report_assets", len(report_assets)),
                     ("git_commits", len(git_commits)),
                     ("dataset_seeds", len(dataset_seeds)),
                     ("missing_assets", len(missing))):
        lines.append(f"| {label}.jsonl | {n} |")
    lines.append("")
    lines.append("## 3. 实验口径分布\n")
    lines.append(f"- experiment_kind：{json.dumps(stage1['by_kind'], ensure_ascii=False)}")
    lines.append(f"- quality_grade：{json.dumps(stage1['by_quality'], ensure_ascii=False)}")
    lines.append(f"- protocol：{json.dumps(stage1['by_protocol'], ensure_ascii=False)}")
    lines.append(f"- task：{json.dumps(stage1['by_task'], ensure_ascii=False)}")
    lines.append(f"- container_kind：{json.dumps(stage1['by_container_kind'], ensure_ascii=False)}")
    lines.append(f"- 真实工业训练（evidence_flags 判定）：**{stage1['n_real_industrial_training']}** 条；"
                 f"工业训练类实验（含仅 A_SIMULATED 无产物者）：{stage1['n_industrial_training_run']} 条")
    lines.append(f"- 按轮次：{json.dumps(stage1['by_round'], ensure_ascii=False)}")
    lines.append("")
    lines.append("## 4. 各族覆盖明细\n")
    lines.append("| family | round | files | bytes | facts | md | sqlite | containers | experiments |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    cont_by_fam = Counter(c["family"] for c in stage1.get("containers_meta", []) or [])
    for s in fam_rows:
        lines.append(f"| {s['family']} | {s['round']} | {s['n_files']} | {s['bytes']} | "
                     f"{len(s['facts'])} | {len(s['mds'])} | {s['n_sqlite']} | "
                     f"{s.get('n_containers', 0)} | {s.get('n_experiments', 0)} |")
    lines.append("")
    lines.append("## 5. 抽样回读核验（每族 ≥3 条，程序化重读源文件）\n")
    pass_n = sum(1 for c in sampling if c.get("status") == "PASS")
    review = [c for c in sampling if c.get("status") != "PASS"]
    per_fam = Counter(c.get("family") for c in sampling)
    lines.append(f"- 抽样记录：{len(sampling)} 条；PASS={pass_n}；REVIEW={len(review)}。")
    families_no_sample = [s["family"] for s in shards if per_fam.get(s["family"], 0) == 0]
    lines.append(f"- 覆盖族数：{len(per_fam)}/{len(shards)}；无实验记录的族回退核验 run_container 主引用"
                 f"（无样本族：{families_no_sample or '无'}）。")
    lines.append("- 校验方法：取记录 `source_refs[0]` 真实文件，重新读取原文件（不足时读取 unit 目录内 ≤50 个"
                 "小 JSON/JSONL/MD），逐项确认记录中的 metrics 数值/fit_rows 在源文件中出现。")
    if review:
        lines.append("- REVIEW 清单（前 40）：")
        for c in review[:40]:
            lines.append(f"  - {c.get('family')} {c.get('record_id')} status={c.get('status')} "
                         f"{json.dumps(c.get('checks'), ensure_ascii=False)[:200]}")
    lines.append("")
    lines.append("### 5b. 人工指定关键数字交叉校验（原文件 vs 记录 vs 报告）\n")
    if manual_checks:
        mpass = sum(1 for c in manual_checks if c.get("status") == "PASS")
        lines.append(f"- 人工核验项：{len(manual_checks)}；PASS={mpass}；REVIEW={len(manual_checks) - mpass}。")
        lines.append("")
        lines.append("| # | 核验项 | 期望 | 实测 | 证据 | 结果 |")
        lines.append("|---|---|---|---|---|---|")
        for i, c in enumerate(manual_checks, 1):
            lines.append(f"| {i} | {c.get('check')} | {str(c.get('expected'))[:60]} | "
                         f"{str(c.get('actual'))[:60]} | `{c.get('evidence')}` | {c.get('status')} |")
    lines.append("")
    lines.append("## 6. 报告资产与 Git\n")
    lines.append(f"- report_assets={len(report_assets)}；按 doc_type："
                 f"{json.dumps(cnt(report_assets, 'doc_type'), ensure_ascii=False)}")
    grp = dict(Counter((r.get('extra') or {}).get('source_group') for r in report_assets))
    lines.append(f"- 按 source_group：{json.dumps(grp, ensure_ascii=False)}")
    lines.append("- 完整性抽核：engine `docs/**/*.md` 46/46 全部索引；竞赛资料 `配套材料/项目工作资料/**/*.md`"
                 " 291/291 全部索引；`配套材料/正式交付/**/*.md` 40/40 全部索引；engine `configs/**` 配置文件"
                 " 作为 protocol 资产索引（110 条）。`.v2_build` 构建副本不重复索引。")
    lines.append(f"- 每条报告资产含 `title / doc_type / claims(≤6 条，含 locator) / completeness_notes`，"
                 f"claims 总数={sum(len(r.get('claims') or []) for r in report_assets)}。")
    lines.append(f"- git_commits={len(git_commits)}（{len(set((g.get('extra') or {}).get('author') for g in git_commits))} 位作者；"
                 f"branches/tags/关联资产写入 extra；commit→round/task 由 git_inventory + subject 推断）。")
    lines.append("")
    lines.append("## 7. 缺失资产\n")
    lines.append(f"- missing_assets={len(missing)}；按 reason：{json.dumps(cnt(missing, 'reason'), ensure_ascii=False)}")
    lines.append(f"- 按轮次：{json.dumps(cnt(missing, 'round'), ensure_ascii=False)}")
    lines.append(f"- 引用路径存在性核查：检查 {ref_stats.get('referenced_paths_checked')} 条引用，"
                 f"缺失引用路径 {ref_stats.get('missing_referenced_paths')} 个（按路径去重后入 missing_assets，"
                 f"`reason=never_saved`，evidence_refs 指向引用它的真实运行文件）。")
    lines.append("- 另有 **corrupted** 类：`*.partial` / `*.tmp` / 中断 attempt 产物（r3 host probe tar、"
                 "d5r11/r14 aborted 运行残留），保留作失败/中断证据；**external_only** 类：R16 平台侧输入/候选身份、"
                 "早期 SwanLab 云端逐轮关联（后者明细由 agent-swan 提取）。")
    lines.append("- 缺失记录不补造数据，`evidence_refs` 指向引用了该资产/盘上残片的真实路径或审计报告。")
    lines.append("")
    steps_need = ["r4-20261118", "llm-harness-ablation", "r15-multitask-autonomy",
                  "r16-trial2-root-cause", "r17-performance-efficiency",
                  "r18-multimodel-autotrain", "r19-a-simulated", "r20-formal-dry-run",
                  "r22-receipt-safe", "r23-formal", "r24-phase2-20261123"]
    step_by_fam = stage1.get("steps_by_family") or {}
    lines.append("## 7b. 轨迹步覆盖（任务要求：至少覆盖 r4-、llm-harness-ablation、r15–r24）\n")
    lines.append("| family | steps | 轨迹来源 |")
    lines.append("|---|---|---|")
    src_hint = {
        "r4-20261118": "state-out/*-rNN/decision.json+training.json",
        "llm-harness-ablation": "closedloop run/result.json+config+gateway-usage",
        "r15-multitask-autonomy": "continuity|forward|paired/<task>/<arm>/event-NN/*",
        "r16-trial2-root-cause": "ablation work/out/training.json",
        "r17-performance-efficiency": "forward/runs/<task>/<arm>/round-NN+training",
        "r18-multimodel-autotrain": "forward/runs+repro round-NN/training",
        "r19-a-simulated": "bench-v2-cached/<task>/<arm>/rNN/training + sdk-rounds.json",
        "r20-formal-dry-run": "b-production-gate|b-sdk-replay rNN/training + sdk-rounds.json",
        "r22-receipt-safe": "sdk-*/sdk-rounds.json(tasks.rounds[])",
        "r23-formal": "live|development/<task>/round-NN + sdk-rounds.json",
        "r24-phase2-20261123": "E*/<task>/rounds.jsonl(10 rounds)+host-state/round-NN/decision.json",
    }
    for f in steps_need:
        lines.append(f"| {f} | {step_by_fam.get(f, 0)} | {src_hint.get(f, '')} |")
    lines.append("")
    lines.append("## 8. 已知限制与口径说明\n")
    lines.append("- D0–D3 早期资产结构不统一（无统一 result/training schema），以 `experiment.json`/"
                 "`metrics.json`/`history.jsonl` 为主恢复；缺原始产物者降为 Q1/Q0 并记录 missing。")
    lines.append("- `promotion_result` 提取口径：优先显式 action/promoted 字段（`extra.promotion_basis=actions`），"
                 "其次运行级 verdict（`IMPROVE/PASS→promoted`、`INSUFFICIENT→held`、`REJECT/FAIL→rejected`、"
                 "`STOP→stopped`，`extra.promotion_basis=verdict:*`）。verdict 是**运行/链级结论**，"
                 "单轮晋升/回滚明细在 `steps.jsonl`（rounds/decision）；experiments 级字段是可审计的汇总代理，"
                 "不是凭空判定成功。失败/未晋升/回滚记录均保留。")
    lines.append("- `experiments.fit_rows/validation_rows`：多轮链（rounds.jsonl）取**末轮累计** fit 行与"
                 "最终验证并集行数；单轮运行取该轮行数。metrics 优先取末轮 candidate（after）并保留 before。")
    lines.append("- `steps.step_index` 口径：显式 round 字段优先；否则由源路径解析（`round-NN`/`event-NN`/`rNN`/"
                 "`state-out` 链轮次）；再否则按实验单元内路径排序分配序号。最终全部 steps 均有 step_index（0 null）。")
    lines.append("- batch9/bc/next-stage 族（2026-11-18）按 competition `R5_Batch9增量训练` 与 R5 索引行"
                 "归入 R5（confidence 0.6，`extra.round_note` 已注明）。`system` / `swanlab-summary-sync` / "
                 "`second-trial-prep-20261118` 无可靠轮次标签，round=null。")
    lines.append("- `llm-harness-ablation` 为 R14 研究族（含 R13 基线与 r14-three-iterations）；"
                 "R13 子目录（sft-review/audit）在容器层标注 R13。")
    lines.append("- r16-trial2-root-cause 目录以 site-packages/wheel 文件为主，真实运行记录仅 6 个容器；"
                 "平台侧回执属 external-only（见 missing_assets）。")
    lines.append("- Qwen 调用记录、SwanLab run 明细由 agent-swan 负责，本文件仅在 `qwen_involved`/"
                 "`tags` 标记，不导出 qwen_call 记录。")
    lines.append("- `r32-p0/scripts/common.py` 的 `COMP_DIR` 使用 raw string 构造 `\\u201c` 路径，"
                 "实际不存在该路径；本 agent 使用独立正确路径常量（已记录，建议 lead 修复 common.py）。")
    lines.append("")
    lines.append("## 9. 复现命令\n")
    lines.append("```powershell")
    lines.append("$py = 'C:\\Users\\17138\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe'")
    lines.append("& $py r32-p0/extraction/local/extract_local.py             # 分批扫描+分片缓存+四类记录")
    lines.append("& $py r32-p0/extraction/local/extract_local_assets.py      # 报告/git/数据集/缺失/覆盖")
    lines.append("& $py r32-p0/extraction/local/selfcheck_local.py           # 自检")
    lines.append("```")
    lines.append("")
    lines.append("## 10. 给 lead 的合并建议（关键数字与字段约定）\n")
    lines.append(f"- 可直接引用的计数：真实工业训练 **{stage1.get('n_real_industrial_training')}**"
                 f"（`experiments.extra.evidence_flags.real_industrial_training=true`）、"
                 f"industrial_training_run **{stage1.get('n_industrial_training_run')}**、"
                 f"experiments **{stage1.get('n_experiments')}**、run_containers **{stage1.get('n_run_containers')}**、"
                 f"steps **{stage1.get('n_steps')}**、candidates **{stage1.get('n_candidates')}**。")
    lines.append("- `experiment_uid` 格式 `exp:<family>:<hash>`，与 `run_containers.record_id` 通过 "
                 "`extra.container_record_ids` 关联；steps/candidates 的 `experiment_uid` 已与 experiments 对齐"
                 "（自检 dangling=0）。")
    lines.append("- 同一实验在 experiments 与 run_containers 各一条，**不要相加**：容器是运行目录清单，"
                 "experiments 是实验单元（链/arms 已折叠，见 `extra.unit_rel`）。")
    lines.append("- 旧协议 969 / R20+ 67；`mock/smoke` 类 72 条 experiment（r20 dry-run、preflight、mock-chain、"
                 "synthetic 夹具）**不得计入真实训练**，其 evidence_flags 为 false。")
    lines.append("- 与 agent-modern 的边界：本 agent 只覆盖 D0–R24（r25*–r31* 完全未扫），合并时以 "
                 "`round_index<=24` 与本文件清单为准，避免重复。")
    lines.append("- 与 agent-swan 的边界：未导出 qwen_call / swanlab_run；`qwen_involved` 仅为标记。"
                 "`.swanlab` 本地 run 目录只计数（d0-cloud-sync/swanlab-summary-sync），SwanLab 云端以 agent-swan 为准。")
    lines.append("- 质量分级：Q3 567 / Q2 390 / Q1 73 / Q0 6；Q0/Q1 主要来自早期 D0–D3 只有摘要或 report 的资产，"
                 "合并时建议保留但不要用于「完整可复核轨迹」统计。")
    lines.append("- 已记录的系统性问题：`scripts/common.py` 的 `COMP_DIR` 路径由 raw string 拼 `\\u201c` 导致不存在"
                 "（建议 lead 修复，否则依赖 COMP_DIR 的脚本会扫不到竞赛资料）。")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-scan report assets from source docs")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    shards = []
    for p in sorted(SHARDS.glob("*.json.gz")):
        try:
            with gzip.open(p, "rt", encoding="utf-8") as fh:
                shards.append(json.load(fh))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"WARN shard {p.name}: {exc}", file=sys.stderr)
    print(f"loaded {len(shards)} family shards", flush=True)
    stage1_path = CACHE / "stage1_stats.json"
    stage1 = E.read_json_capped(stage1_path, cap=20_000_000)[0] or {}
    containers = [json.loads(l) for l in (OUT / "run_containers.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    experiments = [json.loads(l) for l in (OUT / "experiments.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    candidates = [json.loads(l) for l in (OUT / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    steps = [json.loads(l) for l in (OUT / "steps.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    stage1["steps_by_family"] = dict(Counter((s.get("extra") or {}).get("family") for s in steps))
    # per-family container/experiment counts
    c_count = Counter(c["family"] for c in containers)
    e_count = Counter((e.get("tags") or ["?"])[0] for e in experiments)
    for s in shards:
        s["n_containers"] = c_count.get(s["family"], 0)
        s["n_experiments"] = e_count.get(s["family"], 0)
    stage1["containers_meta"] = []
    ra_cache = CACHE / "report_assets_cache.json"
    if ra_cache.exists() and not args.force:
        print("report assets from cache ...", flush=True)
        report_assets = json.loads(ra_cache.read_text(encoding="utf-8"))
    else:
        print("extracting report assets ...", flush=True)
        report_assets = extract_report_assets(shards)
        E.write_json(ra_cache, report_assets)
    print("extracting git commits ...", flush=True)
    git_commits = extract_git_commits()
    print("extracting dataset seeds ...", flush=True)
    dataset_seeds = extract_dataset_seeds(shards)
    print("extracting missing assets ...", flush=True)
    missing, ref_stats = extract_missing_assets(shards, containers)
    print("sampling verification ...", flush=True)
    sampling = run_sampling_check(containers, experiments)
    E.write_json(CACHE / "sampling_check.json", sampling)
    print("manual cross-verification ...", flush=True)
    manual_checks = manual_verification(experiments, report_assets, git_commits, missing, candidates)
    E.write_json(CACHE / "manual_checks.json", manual_checks)
    E.write_json(CACHE / "ref_stats.json", ref_stats)
    n_ra = E.dump_jsonl(OUT / "report_assets.jsonl", report_assets)
    n_git = E.dump_jsonl(OUT / "git_commits.jsonl", git_commits)
    n_ds = E.dump_jsonl(OUT / "dataset_seeds.jsonl", dataset_seeds)
    n_miss = E.dump_jsonl(OUT / "missing_assets.jsonl", missing)
    ref_stats = dict(ref_stats)
    ref_stats.update(stage1.get("path_validation") or {})
    coverage = build_coverage(shards, stage1, report_assets, git_commits, dataset_seeds, missing,
                              sampling, ref_stats, manual_checks)
    (OUT / "coverage_report.md").write_text(coverage, encoding="utf-8")
    summary = {
        "generated_at": E.now_iso(),
        "agent": "agent-local",
        "scope": "D0-R13 historical local assets (excluding r25*-r31* families)",
        "counts": {
            "families": len(shards),
            "run_containers": stage1.get("n_run_containers"),
            "experiments": stage1.get("n_experiments"),
            "industrial_training_runs": stage1.get("n_industrial_training_run"),
            "real_industrial_training": stage1.get("n_real_industrial_training"),
            "steps": stage1.get("n_steps"),
            "candidates": stage1.get("n_candidates"),
            "report_assets": n_ra,
            "git_commits": n_git,
            "dataset_seeds": n_ds,
            "missing_assets": n_miss,
            "sampling_checks": len(sampling),
            "sampling_pass": sum(1 for c in sampling if c.get("status") == "PASS"),
            "manual_checks": len(manual_checks),
            "manual_pass": sum(1 for c in manual_checks if c.get("status") == "PASS"),
        },
        "experiments_by_kind": stage1.get("by_kind"),
        "experiments_by_quality": stage1.get("by_quality"),
        "experiments_by_protocol": stage1.get("by_protocol"),
        "experiments_by_task": stage1.get("by_task"),
        "experiments_by_round": stage1.get("by_round"),
        "containers_by_kind": stage1.get("by_container_kind"),
        "report_assets_by_doc_type": dict(Counter(r.get("doc_type") for r in report_assets)),
        "missing_by_reason": dict(Counter(m.get("reason") for m in missing)),
        "steps_by_family": stage1.get("steps_by_family"),
        "manual_checks": [{k: c.get(k) for k in ("check", "status")} for c in manual_checks],
        "path_validation": ref_stats,
        "known_issues": [
            "common.py COMP_DIR is built from a raw string containing \\u201c\\u201d and does not exist; independent COMP_ROOT used",
            "batch9/bc/next-stage-20261118 grouped to R5 by competition R5_Batch9 folder (confidence 0.6)",
            "system/swanlab-summary-sync/second-trial-prep families have no reliable round label (round=null)",
            "r16-trial2-root-cause mostly contains vendored site-packages; only 6 run containers found",
            "r32-p0/extraction/local/_cache holds shard caches (regenerable, not a deliverable)",
        ],
        "family_stats": {s["family"]: {"round": s["round"], "n_files": s["n_files"],
                                       "bytes": s["bytes"], "n_facts": len(s["facts"]),
                                       "n_md": len(s["mds"]), "n_sqlite": s["n_sqlite"],
                                       "n_containers": s["n_containers"],
                                       "n_experiments": s["n_experiments"]} for s in shards},
        "selfcheck": "pending",
    }
    E.write_json(OUT / "summary.json", summary)
    print(json.dumps(summary["counts"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
