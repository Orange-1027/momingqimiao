"""Package R32-P0 deliverables into the competition materials folder (human review copy).

Copies (not moves) final artifacts to:
  D:\\Users\\1713810750\\北京市“人工智能+”创新赛\\配套材料\\项目工作资料\\2026-11-24_R32-P0\\

Structure:
  R32-P0-report.md
  HANDOFF_TO_SOL.md
  canonical_counts.md / canonical_counts.json
  asset_coverage.md
  audit/ (audit_report.md, findings.jsonl, selfcheck.txt)
  data/ (r32p0_experiments.sqlite, build_report.json, asset_inventory.json, source_index.json)
  kb/ (r32p0_kb.sqlite, retrieve.py, README.md, model_roadmap.md, summary.json, schema.sql)
  datasets/ (sft/, preference/, reward/, eval/, DATA_CARD.md, manifest.json, summary.json)
  extraction_summaries/ (local/swanlab_qwen/modern summary+coverage+selfcheck)
  scripts/ (pipeline scripts + extraction scripts)

Read-only on sources; safe to re-run (overwrites the package copies only).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TARGET = C.COMP_DIR / "配套材料" / "项目工作资料" / "2026-11-24_R32-P0"


def copy_file(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def copy_tree(src: Path, dst: Path, patterns: tuple[str, ...]) -> int:
    n = 0
    if not src.exists():
        return 0
    for p in src.rglob("*"):
        if not p.is_file():
            continue
        if patterns and not any(p.match(pat) for pat in patterns):
            continue
        rel = p.relative_to(src)
        if copy_file(p, dst / rel):
            n += 1
    return n


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    copied = {}

    def c(src: Path, dst_rel: str) -> None:
        copied[dst_rel] = copy_file(src, TARGET / dst_rel)

    c(C.REPORT_DIR / "R32-P0-report.md", "R32-P0-report.md")
    c(C.REPORT_DIR / "HANDOFF_TO_SOL.md", "HANDOFF_TO_SOL.md")
    c(C.REPORT_DIR / "canonical_counts.md", "canonical_counts.md")
    c(C.REPORT_DIR / "asset_coverage.md", "asset_coverage.md")
    c(C.DATA_DIR / "canonical_counts.json", "data/canonical_counts.json")
    c(C.DATA_DIR / "build_report.json", "data/build_report.json")
    c(C.DATA_DIR / "asset_inventory.json", "data/asset_inventory.json")
    c(C.DATA_DIR / "source_index.json", "data/source_index.json")
    c(C.DATA_DIR / "r32p0_experiments.sqlite", "data/r32p0_experiments.sqlite")
    c(C.DATA_DIR / "canonical_counts.sql", "data/canonical_counts.sql")

    # KB
    for name in ("r32p0_kb.sqlite", "retrieve.py", "README.md", "model_roadmap.md",
                 "summary.json", "schema.sql", "crosscheck_claims.json"):
        c(C.KB_DIR / name, f"kb/{name}")

    # datasets (all jsonl/json/md, skip caches/pycache)
    n_ds = 0
    if C.DS_DIR.exists():
        for p in C.DS_DIR.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".jsonl", ".json", ".md", ".py", ".csv"):
                rel = p.relative_to(C.DS_DIR)
                if copy_file(p, TARGET / "datasets" / rel):
                    n_ds += 1
    copied["datasets_files"] = n_ds

    # audit
    n_audit = 0
    if C.AUDIT_DIR.exists():
        for p in C.AUDIT_DIR.rglob("*"):
            if p.is_file() and p.suffix.lower() in (".md", ".jsonl", ".json", ".txt", ".sql", ".py"):
                if copy_file(p, TARGET / "audit" / p.relative_to(C.AUDIT_DIR)):
                    n_audit += 1
    copied["audit_files"] = n_audit

    # extraction summaries
    for sub in ("local", "swanlab_qwen", "modern"):
        for name in ("summary.json", "coverage_report.md", "selfcheck.json"):
            c(C.RAW_DIR / sub / name, f"extraction_summaries/{sub}/{name}")

    # scripts (pipeline scripts + extraction/kb/dataset generators, no caches)
    n_scripts = copy_tree(Path(__file__).resolve().parent, TARGET / "scripts", ("*.py", "*.sql"))
    copied["scripts"] = n_scripts
    for sub in ("local", "swanlab_qwen"):
        n_scripts += copy_tree(C.RAW_DIR / sub, TARGET / "extraction_scripts" / sub, ("extract_*.py", "*.py", "*.md"))
    n_scripts += copy_tree(C.RAW_DIR / "modern", TARGET / "extraction_scripts" / "modern", ("extract_modern.py", "*.py", "*.md"))
    copied["scripts_extraction"] = n_scripts

    # manifest of package
    files = []
    total = 0
    for p in sorted(TARGET.rglob("*")):
        if p.is_file() and p.name != "package_manifest.json":
            st = p.stat()
            total += st.st_size
            files.append({"path": str(p.relative_to(TARGET)), "bytes": st.st_size,
                          "sha256": C.sha256_file(p)})
    C.write_json(TARGET / "package_manifest.json", {
        "generated_at": C.now_iso(),
        "target": str(TARGET),
        "n_files": len(files),
        "total_bytes": total,
        "files": files,
    })
    missing = [k for k, v in copied.items() if v is False]
    print(f"packaged {len(files)} files, {total/1e6:.1f} MB -> {TARGET}")
    if missing:
        print("missing optional items:", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
