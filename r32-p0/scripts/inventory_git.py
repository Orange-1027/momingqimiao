"""Git history inventory for the zhixun-engine repository (all refs).

Outputs work/git_inventory.json with commits, branches, tags, worktrees and per-commit
file-change stats. Read-only.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

SEP = "\x1f"
REC = "\x1e"


def parse_commits(raw: str) -> list[dict]:
    out = []
    for chunk in raw.split(REC):
        chunk = chunk.strip("\n")
        if not chunk:
            continue
        parts = chunk.split(SEP)
        if len(parts) < 6:
            continue
        h, parents, author, adate, cdate, subject = parts[0], parts[1], parts[2], parts[3], parts[4], parts[5]
        body = parts[6] if len(parts) > 6 else ""
        out.append({
            "commit": h,
            "parents": [p for p in parents.split() if p],
            "author": author,
            "author_date": adate,
            "commit_date": cdate,
            "subject": subject,
            "body_head": body[:800],
        })
    return out


def classify_round(subject: str) -> tuple[str | None, str | None]:
    s = subject or ""
    m = re.search(r"\bR(\d{1,2})(?:[- ]P(\d+))?", s, re.I)
    rnd = None
    if m:
        rnd = f"R{int(m.group(1))}"
        if m.group(2):
            rnd = f"{rnd}-P{m.group(2)}"
    elif re.search(r"\bD(\d)", s):
        rnd = "D" + re.search(r"\bD(\d)", s).group(1)
    task = None
    if re.search(r"\b(B)\b|bearing", s, re.I):
        task = "B"
    if re.search(r"\b(C)\b|engine|rul|fd00", s, re.I):
        task = "C"
    if re.search(r"\bgas\b|气体", s, re.I):
        task = "A"
    return rnd, task


def main() -> int:
    C.ensure_dirs()
    repo = C.MAIN_ENGINE
    fmt = f"%H{SEP}%P{SEP}%an{SEP}%aI{SEP}%cI{SEP}%s{SEP}%b{SEP}{REC}"
    raw = C.run_git(["log", "--all", f"--pretty=format:{fmt}", "--date=iso-strict"], cwd=repo, timeout=600)
    commits = parse_commits(raw)
    branches_raw = C.run_git(["branch", "-a", "-v", "--no-abbrev"], cwd=repo)
    tags_raw = C.run_git(["tag", "--list", "--format=%(refname:short)|%(objectname)|%(creatordate:iso-strict)"], cwd=repo)
    worktrees_raw = C.run_git(["worktree", "list", "--porcelain"], cwd=repo)
    branches = []
    for line in branches_raw.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^[\*\+\s]*(\S+)\s+([0-9a-f]{40})\s*(.*)$", line)
        if m:
            branches.append({"name": m.group(1), "commit": m.group(2), "subject": m.group(3)})
    tags = []
    for line in tags_raw.splitlines():
        parts = line.split("|")
        if len(parts) >= 2:
            tags.append({"name": parts[0], "commit": parts[1], "date": parts[2] if len(parts) > 2 else None})
    # name-rev to map each commit to refs
    name_rev = C.run_git(["name-rev", "--name-only", "--all"], cwd=repo, timeout=300)
    first_parent = {}
    for i, line in enumerate(name_rev.splitlines()):
        parts = line.split()
        if len(parts) >= 2:
            first_parent[parts[0]] = parts[1]
    # per-commit stats (files changed) - batch with --numstat
    stat_raw = C.run_git(["log", "--all", "--numstat", "--pretty=format:\x1e%H"], cwd=repo, timeout=900)
    stats: dict[str, dict] = {}
    cur = None
    for line in stat_raw.splitlines():
        if line.startswith("\x1e"):
            cur = line[1:].strip()
            stats[cur] = {"files": 0, "insertions": 0, "deletions": 0, "top_paths": []}
        elif cur and line.strip():
            parts = line.split("\t")
            if len(parts) == 3:
                st = stats[cur]
                st["files"] += 1
                try:
                    st["insertions"] += int(parts[0]) if parts[0] != "-" else 0
                    st["deletions"] += int(parts[1]) if parts[1] != "-" else 0
                except ValueError:
                    pass
                if len(st["top_paths"]) < 6:
                    st["top_paths"].append(parts[2])
    for c in commits:
        c["refs"] = first_parent.get(c["commit"], "")
        st = stats.get(c["commit"], {})
        c.update({k: st.get(k) for k in ("files", "insertions", "deletions", "top_paths")})
        c["round"], c["task"] = classify_round(c["subject"])
    commits_sorted = sorted(commits, key=lambda c: c.get("commit_date") or "")
    out = {
        "generated_at": C.now_iso(),
        "repo": str(repo),
        "n_commits": len(commits_sorted),
        "n_branches": len(branches),
        "n_tags": len(tags),
        "first_commit": commits_sorted[0] if commits_sorted else None,
        "last_commit": commits_sorted[-1] if commits_sorted else None,
        "branches": branches,
        "tags": tags,
        "worktrees": [ln for ln in worktrees_raw.splitlines() if ln.strip()],
        "commits": commits_sorted,
    }
    C.write_json(C.WORK_DIR / "git_inventory.json", out)
    print(json.dumps({"n_commits": out["n_commits"], "n_branches": out["n_branches"],
                      "n_tags": out["n_tags"], "first": out["first_commit"]["commit_date"],
                      "last": out["last_commit"]["commit_date"]}, ensure_ascii=False, indent=2))
    print("branches:", [b["name"] for b in branches])
    print("tags:", [t["name"] for t in tags])
    return 0


if __name__ == "__main__":
    sys.exit(main())
