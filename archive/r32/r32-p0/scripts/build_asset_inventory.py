"""Aggregate the file/git/swanlab/extraction inventories into an asset inventory + coverage report.

Inputs (all optional, whichever exists):
  work/file_inventory.jsonl.gz          file-level index (inventory_files.py)
  work/git_inventory.json               git history (inventory_git.py)
  extraction/**/*.jsonl                 extraction records
  data/r32p0_experiments.sqlite         unified DB (if built)
  extraction/swanlab_qwen/swanlab_runs.jsonl

Outputs:
  data/asset_inventory.json
  report/asset_coverage.md
"""
from __future__ import annotations

import gzip
import json
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def load_file_inventory() -> dict:
    path = C.WORK_DIR / "file_inventory.jsonl.gz"
    agg = {
        "total_files": 0, "total_bytes": 0, "n_sha256": 0,
        "by_root": defaultdict(lambda: {"files": 0, "bytes": 0}),
        "by_family": defaultdict(lambda: {"files": 0, "bytes": 0, "kinds": Counter()}),
        "by_kind": Counter(), "by_round": Counter(), "by_task": Counter(),
    }
    if not path.exists():
        return load_structure_probe_fallback()
    try:
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                agg["total_files"] += 1
                agg["total_bytes"] += r.get("size") or 0
                if r.get("sha256"):
                    agg["n_sha256"] += 1
                root = r.get("root") or "other"
                agg["by_root"][root]["files"] += 1
                agg["by_root"][root]["bytes"] += r.get("size") or 0
                p = r.get("path") or ""
                fam = p.split("experiments\\")[-1].split("\\")[0] if "experiments\\" in p else root
                agg["by_family"][fam]["files"] += 1
                agg["by_family"][fam]["bytes"] += r.get("size") or 0
                agg["by_family"][fam]["kinds"][r.get("file_kind") or "other"] += 1
                agg["by_kind"][r.get("file_kind") or "other"] += 1
                agg["by_round"][str(r.get("round"))] += 1
                agg["by_task"][str(r.get("task"))] += 1
    except (EOFError, OSError) as e:
        print(f"file inventory unreadable ({e}); falling back to structure probe")
        return load_structure_probe_fallback()
    if not agg["total_files"]:
        return load_structure_probe_fallback()
    out = {
        "available": True,
        "source": "file_inventory.jsonl.gz",
        "total_files": agg["total_files"], "total_bytes": agg["total_bytes"],
        "n_sha256": agg["n_sha256"],
        "by_root": dict(agg["by_root"]),
        "by_kind": dict(agg["by_kind"]),
        "by_round": dict(agg["by_round"]),
        "by_task": dict(agg["by_task"]),
        "by_family": {k: {"files": v["files"], "bytes": v["bytes"], "kinds": dict(v["kinds"])}
                      for k, v in sorted(agg["by_family"].items(), key=lambda kv: -kv[1]["files"])},
    }
    return out


def load_structure_probe_fallback() -> dict:
    probe = C.read_json(C.WORK_DIR / "structure_probe.json", {}) or {}
    fams = probe.get("families") or {}
    if not fams:
        return {"available": False}
    by_family = {}
    total_files = total_bytes = n_dirs = 0
    for fam, info in fams.items():
        by_family[fam] = {"files": info.get("n_files", 0), "bytes": info.get("bytes", 0),
                          "kinds": {k: v for k, v in (info.get("top_file_names") or [])[:10]},
                          "n_dirs": info.get("n_dirs"), "n_container_dirs": info.get("n_container_dirs"),
                          "n_sqlite": info.get("n_sqlite")}
        total_files += info.get("n_files", 0)
        total_bytes += info.get("bytes", 0)
        n_dirs += info.get("n_dirs", 0)
    return {
        "available": True,
        "source": "structure_probe.json (family-level fallback; no per-file sha256)",
        "total_files": total_files, "total_bytes": total_bytes, "n_sha256": 0,
        "n_dirs": n_dirs,
        "by_root": {"engine_outputs": {"files": total_files, "bytes": total_bytes}},
        "by_kind": {}, "by_round": {}, "by_task": {},
        "by_family": dict(sorted(by_family.items(), key=lambda kv: -kv[1]["files"])),
    }



def load_extraction() -> dict:
    by_kind = Counter()
    by_origin = Counter()
    files = []
    for d in (C.RAW_DIR / "local", C.RAW_DIR / "swanlab_qwen", C.RAW_DIR / "modern"):
        if not d.exists():
            continue
        for p in sorted(d.rglob("*.jsonl")):
            n = 0
            kinds = Counter()
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    n += 1
                    kinds[r.get("kind") or "unknown"] += 1
            by_kind.update(kinds)
            by_origin[str(p.relative_to(C.WORKTREE))] = n
            files.append({"path": str(p.relative_to(C.WORKTREE)), "records": n, "kinds": dict(kinds)})
    return {"available": bool(files), "by_kind": dict(by_kind), "files": files,
            "total_records": sum(by_origin.values())}


def load_git() -> dict:
    inv = C.read_json(C.WORK_DIR / "git_inventory.json", {}) or {}
    if not inv:
        return {"available": False}
    by_round = Counter(c.get("round") or "unlabelled" for c in inv.get("commits", []))
    return {
        "available": True,
        "n_commits": inv.get("n_commits"), "n_branches": inv.get("n_branches"),
        "n_tags": inv.get("n_tags"),
        "first_commit": (inv.get("first_commit") or {}).get("commit_date"),
        "last_commit": (inv.get("last_commit") or {}).get("commit_date"),
        "by_round": dict(by_round),
        "branches": [b.get("name") for b in inv.get("branches", [])],
        "tags": [t.get("name") for t in inv.get("tags", [])],
    }


def load_swanlab() -> dict:
    p = C.RAW_DIR / "swanlab_qwen" / "swanlab_runs.jsonl"
    if not p.exists():
        return {"available": False}
    runs = []
    for r in C.iter_jsonl(p):
        runs.append(r)
    by_project = Counter(r.get("project") for r in runs)
    by_state = Counter(r.get("state") for r in runs)
    by_kind = Counter(r.get("run_kind") for r in runs)
    return {"available": True, "n_runs": len(runs), "by_project": dict(by_project),
            "by_state": dict(by_state), "by_kind": dict(by_kind)}


def load_db() -> dict:
    db = C.DATA_DIR / "r32p0_experiments.sqlite"
    if not db.exists():
        return {"available": False}
    con = sqlite3.connect(db)
    cur = con.cursor()
    out = {}
    try:
        for name, q in {
            "experiments": "SELECT COUNT(*) FROM experiments",
            "real_training": "SELECT COUNT(*) FROM experiments WHERE is_real_industrial_training=1",
            "steps": "SELECT COUNT(*) FROM steps",
            "candidates": "SELECT COUNT(*) FROM candidates",
            "qwen_calls": "SELECT COUNT(*) FROM qwen_calls",
            "swanlab_runs": "SELECT COUNT(*) FROM swanlab_runs",
            "report_assets": "SELECT COUNT(*) FROM report_assets",
            "sources": "SELECT COUNT(*) FROM sources",
            "missing_assets": "SELECT COUNT(*) FROM missing_assets",
            "eval_items": "SELECT COUNT(*) FROM eval_items",
        }.items():
            out[name] = cur.execute(q).fetchone()[0]
        out["by_round"] = [
            {"round": r[0], "n": r[1], "real": r[2]}
            for r in cur.execute("""SELECT round, COUNT(*), SUM(is_real_industrial_training)
                                    FROM experiments GROUP BY round ORDER BY MIN(round_index)""").fetchall()]
        out["by_kind"] = [
            {"kind": r[0], "n": r[1], "real": r[2]}
            for r in cur.execute("""SELECT experiment_kind, COUNT(*), SUM(is_real_industrial_training)
                                    FROM experiments GROUP BY experiment_kind ORDER BY 2 DESC""").fetchall()]
    except sqlite3.Error as e:
        out["error"] = str(e)
    finally:
        con.close()
    out["available"] = True
    return out


def md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(out)


def main() -> int:
    C.ensure_dirs()
    fi = load_file_inventory()
    ex = load_extraction()
    git = load_git()
    sw = load_swanlab()
    db = load_db()
    inv = {"generated_at": C.now_iso(), "files": fi, "extraction": ex, "git": git,
           "swanlab": sw, "db": db}
    C.write_json(C.DATA_DIR / "asset_inventory.json", inv)

    lines = ["# R32-P0 全项目历史实验资产清单与覆盖统计", "",
             f"生成时间：{inv['generated_at']}　生成脚本：`scripts/build_asset_inventory.py`", ""]
    if fi.get("available"):
        lines += ["## 1. 本地文件资产", "",
                  f"- 文件总数：**{fi['total_files']:,}**，总字节：**{fi['total_bytes']/1e9:.2f} GB**，已计算 sha256：{fi['n_sha256']:,}",
                  "", "### 1.1 按资产根", ""]
        lines.append(md_table(["root", "files", "bytes(MB)"],
                              [[k, f"{v['files']:,}", f"{v['bytes']/1e6:,.1f}"] for k, v in sorted(fi["by_root"].items(), key=lambda kv: -kv[1]["files"])]))
        lines += ["", "### 1.2 按文件类型", ""]
        lines.append(md_table(["file_kind", "files"], [[k, f"{v:,}"] for k, v in sorted(fi["by_kind"].items(), key=lambda kv: -kv[1])]))
        lines += ["", "### 1.3 实验族 Top 40（文件数）", ""]
        fam_rows = [[k, f"{v['files']:,}", f"{v['bytes']/1e6:,.1f}"] for k, v in fi["by_family"].items()][:40]
        lines.append(md_table(["family", "files", "bytes(MB)"], fam_rows))
    lines += ["", "## 2. 提取记录资产", ""]
    if ex.get("available"):
        lines.append(md_table(["record kind", "records"], [[k, f"{v:,}"] for k, v in sorted(ex["by_kind"].items(), key=lambda kv: -kv[1])]))
        lines += ["", "### 2.1 提取输出文件", ""]
        lines.append(md_table(["file", "records", "kinds"],
                              [[f["path"], f["records"], ", ".join(f"{k}:{v}" for k, v in sorted(f["kinds"].items()))]
                               for f in ex["files"]]))
    lines += ["", "## 3. Git 历史", ""]
    if git.get("available"):
        lines += [f"- commits：{git['n_commits']}；branches：{git['n_branches']}；tags：{git['n_tags']}",
                  f"- 最早 commit：{git['first_commit']}；最新 commit：{git['last_commit']}",
                  f"- branches：{', '.join(str(b) for b in git['branches'])}",
                  f"- tags：{', '.join(str(t) for t in git['tags'])}", ""]
        lines.append(md_table(["round", "commits"], [[k, v] for k, v in sorted(git["by_round"].items())]))
    else:
        lines.append("- 未找到 git_inventory.json")
    lines += ["", "## 4. SwanLab 云端资产", ""]
    if sw.get("available"):
        lines += [f"- run 总数：**{sw['n_runs']}**", "",
                  "| project | runs |", "| --- | --- |"]
        lines += [f"| {k} | {v} |" for k, v in sw["by_project"].items()]
        lines += ["", "| state | runs |", "| --- | --- |"]
        lines += [f"| {k} | {v} |" for k, v in sw["by_state"].items()]
        lines += ["", "| run_kind | runs |", "| --- | --- |"]
        lines += [f"| {k} | {v} |" for k, v in sw["by_kind"].items()]
    else:
        lines.append("- 未找到 swanlab_runs.jsonl")
    lines += ["", "## 5. 统一实验库", ""]
    if db.get("available"):
        lines += ["| table | rows |", "| --- | --- |"]
        for k in ("experiments", "real_training", "steps", "candidates", "qwen_calls",
                  "swanlab_runs", "report_assets", "sources", "missing_assets", "eval_items"):
            lines.append(f"| {k} | {db.get(k)} |")
        lines += ["", "### 5.1 按轮次", "", md_table(
            ["round", "experiments", "real_training"],
            [[r["round"], r["n"], r["real"]] for r in db.get("by_round", [])])]
        lines += ["", "### 5.2 按实验类型", "", md_table(
            ["experiment_kind", "n", "real_training"],
            [[r["kind"], r["n"], r["real"]] for r in db.get("by_kind", [])])]
    else:
        lines.append("- 统一库尚未构建（运行 `scripts/build_db.py`）")
    lines += ["", "## 6. 覆盖范围说明", "",
              "- 资产根：`D:\\zhixun-engine`（Git、docs、configs、outputs/experiments、scripts、platform_sdk、deploy、tests）与竞赛资料目录（配套材料/项目工作资料、正式交付、平台运行测试结果、baseline、数据集、赛题）。",
              "- Git 历史为 2026-11-20 重建基线（42 commits），R20 之前的轮次调用链不在 Git 提交历史中，只能从运行产物与报告恢复；已在 `missing_assets` 记录该结构性缺口。",
              "- SwanLab 两个项目共 2 个（pre / 正式）；云端 run 只作为日志与证据来源，不直接等同于工业训练。",
              "- 本清单为程序化统计结果；实验级统计（真实训练数、完整轨迹数）以统一实验库与审计报告为准。", ""]
    (C.REPORT_DIR / "asset_coverage.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"files": {k: fi.get(k) for k in ("total_files", "total_bytes", "n_sha256")},
                      "extraction_records": ex.get("total_records"),
                      "git_commits": git.get("n_commits"),
                      "swanlab_runs": sw.get("n_runs"),
                      "db": {k: db.get(k) for k in ("experiments", "real_training", "steps")} if db.get("available") else None},
                     ensure_ascii=False, indent=2))
    print(f"wrote {C.DATA_DIR / 'asset_inventory.json'} and {C.REPORT_DIR / 'asset_coverage.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
