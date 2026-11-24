"""Build swanlab_runs.jsonl from the read-only API export (raw/swanlab_raw_*.json).

Classification: training / summary / system / qwen / archive / connectivity-only.
linked_experiment_uid is best-effort matched against local run directories / archived copies /
backfill receipts; method and match status are recorded in extra.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
from pathlib import Path

MAIN = Path(r"D:\zhixun-engine")
R32 = MAIN / "outputs" / "r32-p0-worktree" / "r32-p0"
OUT = R32 / "extraction" / "swanlab_qwen"
RAW = OUT / "raw"
COMP = Path("D:\\Users\\1713810750\\北京市\u201c人工智能+\u201d创新赛")
HIST_ROOT = COMP / "配套材料" / "项目工作资料" / "历史实验归档"
SWAN_MAT = COMP / "配套材料" / "项目工作资料" / "SwanLab"
PROJECTS = [
    ("zhixun-momingqimiao-2026/zhixun-engine-pre", "swanlab_raw_zhixun-engine-pre.json"),
    ("zhixun-momingqimiao-2026/zhixun-engine", "swanlab_raw_zhixun-engine.json"),
]
DERIVATION = "build_swanlab_runs.py:v1"
NOW = dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds")


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", ".", s).strip(".")


def sha_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_json(p: Path, default=None):
    try:
        return json.loads(p.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return default


def parse_iso(s) -> dt.datetime | None:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def url_slug(url) -> str | None:
    m = re.search(r"/runs/([A-Za-z0-9_-]+)", str(url or ""))
    return m.group(1) if m else None


# ---------------------------------------------------------------- local index
def build_local_index() -> dict:
    """name -> local path, for experiment dirs/files that could correspond to a cloud run."""
    idx: dict[str, list[str]] = {}

    def add(name: str, path: Path) -> None:
        if not name:
            return
        idx.setdefault(name, []).append(str(path))

    exp_root = MAIN / "outputs" / "experiments"
    if exp_root.exists():
        stack = [(exp_root, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > 4:
                continue
            try:
                entries = list(cur.iterdir())
            except OSError:
                continue
            for e in entries:
                try:
                    if e.is_dir():
                        add(e.name, e)
                        stack.append((e, depth + 1))
                    elif e.suffix in (".json", ".jsonl", ".md", ".txt") and e.is_file():
                        add(e.stem, e)
                except OSError:
                    continue
    if HIST_ROOT.exists():
        stack = [(HIST_ROOT, 0)]
        while stack:
            cur, depth = stack.pop()
            if depth > 7:
                continue
            try:
                entries = list(cur.iterdir())
            except OSError:
                continue
            for e in entries:
                try:
                    if e.is_dir():
                        add(e.name, e)
                        stack.append((e, depth + 1))
                    elif e.is_file():
                        add(e.stem, e)
                except OSError:
                    continue
    return idx


def build_cloud_map() -> dict:
    """cloud run slug / url / name -> receipt record."""
    cmap: dict[str, dict] = {}
    for f in sorted(SWAN_MAT.glob("*.json")):
        o = read_json(f, {})
        if not isinstance(o, dict) or not isinstance(o.get("runs"), dict):
            continue
        for name, v in o["runs"].items():
            if not isinstance(v, dict):
                continue
            rec = {
                "receipt_file": str(f),
                "experiment_id": name,
                "source_file": v.get("source_file"),
                "cloud_run_slug": v.get("cloud_run_slug") or v.get("planned_slug")
                or v.get("expected_slug") or url_slug(v.get("url")),
                "url": v.get("url"),
                "status": v.get("status"),
                "configuration": v.get("configuration"),
                "evidence_class": (v.get("configuration") or {}).get("evidence_class")
                if isinstance(v.get("configuration"), dict) else v.get("evidence_class"),
            }
            for key in (rec["cloud_run_slug"], url_slug(rec["url"])):
                if key:
                    cmap.setdefault(key, rec)
    for f in HIST_ROOT.rglob("swanlab_mapping.json"):
        o = read_json(f, {})
        if not isinstance(o, dict):
            continue
        s = url_slug(o.get("url"))
        rec = {"receipt_file": str(f), "experiment_id": o.get("experiment_id"),
               "cloud_run_slug": o.get("swanlab_run_id") or s, "url": o.get("url"),
               "status": o.get("sync_status"), "source_file": None,
               "archive_run_dir": str(f.parent.parent)}
        for key in (rec["cloud_run_slug"], s):
            if key:
                cmap.setdefault(key, rec)
    return cmap


# ---------------------------------------------------------------- classification
def classify(project: str, name: str, labels: list[str], config: dict) -> tuple[str, str]:
    lab = {str(x).lower() for x in labels}
    low = name.lower()
    c = {k.lower(): v for k, v in config.items()}
    if "connectivity-only" in lab or low.startswith("smoke"):
        return "connectivity-only", "smoke/connectivity-check label"
    if low.startswith("system-system-") or "system" in lab:
        return "system", "system summary/log run (R31 system-* logging harness)"
    if "retrospective-summary" in lab or low.startswith("evidence-") or c.get("retrospective_summary"):
        return "summary", "retrospective/aggregated summary run"
    if "backfill-summary" in lab or c.get("backfill_kind"):
        return "archive", "backfilled historical experiment summary (archive)"
    if "qwen" in lab or "qwen" in low or "qwen" in str(c.get("job_type") or "").lower():
        return "qwen", "qwen label/name"
    return "training", "experiment/training-style run"


def main() -> None:
    local_idx = build_local_index()
    cloud_map = build_cloud_map()
    print(f"local index names: {len(local_idx)}; cloud receipt keys: {len(cloud_map)}")
    rows = []
    for project, fn in PROJECTS:
        data = read_json(RAW / fn, {})
        for r in data.get("runs") or []:
            j = r.get("json") or {}
            prof = j.get("profile") or {}
            meta = prof.get("metadata") or {}
            run_dir = ((meta.get("swanlab") or {}) or {}).get("run_dir")
            raw_cfg = prof.get("config") or {}
            config = {}
            for k, v in raw_cfg.items():
                config[k] = v.get("value") if isinstance(v, dict) and "value" in v else v
            labels = [x.get("name") if isinstance(x, dict) else str(x) for x in (r.get("labels") or [])]
            summary_raw = r.get("summary") or {}
            summary = {}
            for k, v in summary_raw.items():
                summary[k] = v.get("value") if isinstance(v, dict) and "value" in v else v
            created = r.get("created_at")
            finished = r.get("finished_at")
            c_dt, f_dt = parse_iso(created), parse_iso(finished)
            duration = round((f_dt - c_dt).total_seconds(), 3) if c_dt and f_dt else None
            run_id = r.get("run_id") or j.get("run_id") or url_slug(r.get("url"))
            name = r.get("name") or j.get("name")
            run_kind, kind_basis = classify(project, name, labels, config)
            qwen_involved = ("qwen" in name.lower() or "qwen" in {str(x).lower() for x in labels}
                             or "qwen" in json.dumps(config, ensure_ascii=False).lower())
            run_kind_secondary = "qwen" if qwen_involved and run_kind != "qwen" else None
            project_slug = project.split("/")[-1]

            # ---- link to local experiment (priority: existing local path > reported path)
            linked_uid = None
            link_method = None
            link_path = None
            link_status = "unmatched"
            candidates = []
            exp_id = config.get("experiment_id")
            run_dir_missing = False
            if run_dir:
                p = Path(str(run_dir))
                if p.exists():
                    link_path = str(p)
                    link_status = "run_dir_exists"
                    link_method = "metadata.swanlab.run_dir"
                else:
                    run_dir_missing = True
            if link_path is None and exp_id:
                cand = local_idx.get(str(exp_id))
                if cand:
                    link_path = cand[0]
                    link_status = "local_name_match"
                    link_method = "config.experiment_id->local index"
            if link_path is None:
                cand = local_idx.get(name) or local_idx.get(re.sub(r"-[0-9a-f]{8}$", "", name))
                if cand:
                    link_path = cand[0]
                    link_status = "local_name_match"
                    link_method = "run name->local index"
            if link_path is None:
                # retrospective summary runs: link the source report named in config
                for sr in (config.get("source_reports") or []):
                    rname = sr.get("report_name") if isinstance(sr, dict) else str(sr)
                    if not rname or Path(str(rname)).name.lower() in ("readme.md", "readme.txt"):
                        continue
                    for root, maxd in ((COMP / "配套材料" / "项目工作资料", 5), (COMP / "配套材料", 5)):
                        if not root.exists():
                            continue
                        for f in root.rglob(Path(str(rname)).name):
                            if f.exists():
                                link_path = str(f)
                                link_status = "source_report"
                                link_method = "config.source_reports->report file"
                                break
                        if link_path:
                            break
                    if link_path:
                        break
            if link_path is None:
                cm = cloud_map.get(url_slug(r.get("url"))) or cloud_map.get(str(run_id))
                if cm:
                    candidates.append(cm)
                    if cm.get("source_file"):
                        p = MAIN / "outputs" / "experiments" / str(cm["source_file"])
                        if p.exists():
                            link_path = str(p)
                            link_status = "receipt_source_file"
                            link_method = f"receipt {Path(cm['receipt_file']).name}"
                    if link_path is None and cm.get("archive_run_dir"):
                        if Path(cm["archive_run_dir"]).exists():
                            link_path = cm["archive_run_dir"]
                            link_status = "receipt_archive_run_dir"
                            link_method = f"historical mapping {Path(cm['receipt_file']).name}"
                    if link_path is None:
                        link_status = "receipt_only_no_local_path"
                        link_method = f"receipt {Path(cm['receipt_file']).name}"
            if link_path is None and exp_id:
                cand = local_idx.get(str(exp_id))
                if cand:
                    link_path = cand[0]
                    link_status = "archived_name_match"
                    link_method = "config.experiment_id->archive index"
            if link_path is None and run_dir_missing:
                link_status = "run_dir_recorded_missing"
                link_path = str(Path(str(run_dir)))
                link_method = "metadata.swanlab.run_dir (recorded, currently missing)"
            if link_path:
                try:
                    rel = str(Path(link_path).resolve().relative_to(MAIN.resolve()))
                    linked_uid = "exp:main:" + slug(rel)
                except (ValueError, OSError):
                    try:
                        rel = str(Path(link_path).resolve().relative_to(COMP.resolve()))
                        linked_uid = "exp:comp:" + slug(rel)
                    except (ValueError, OSError):
                        linked_uid = "exp:path:" + slug(link_path)
            elif exp_id:
                linked_uid = "exp:declared:" + slug(str(exp_id))
                link_status = link_status if link_status != "unmatched" else "declared_id_only"
                link_method = link_method or "config.experiment_id (no local path)"
            tags = sorted({f"label:{x}" for x in labels} | {f"kind:{run_kind}"})
            rows.append({
                "record_id": f"swanlab:swanlab_run:{project_slug}_{run_id}",
                "kind": "swanlab_run",
                "source_system": "swanlab",
                "round": None,
                "round_index": None,
                "task": (config.get("task") if isinstance(config.get("task"), str) else None),
                "source_refs": [{"url": r.get("url") or j.get("url"),
                                 "note": f"swanlab run {project}/{name}"}],
                "derivation": DERIVATION,
                "derived_at": NOW,
                "confidence": 0.9,
                "run_id": run_id,
                "project": project,
                "name": name,
                "state": r.get("state"),
                "created_at": created,
                "finished_at": finished,
                "duration_seconds": duration,
                "group": config.get("group") or r.get("group") or "",
                "job_type": config.get("job_type") or r.get("job_type") or "",
                "labels": labels,
                "config": config,
                "summary": summary,
                "url": r.get("url") or j.get("url"),
                "description": r.get("description") or j.get("description"),
                "linked_experiment_uid": linked_uid,
                "run_kind": run_kind,
                "run_kind_secondary": run_kind_secondary,
                "log_metrics_available": bool(summary) or bool(r.get("series_metric_keys")),
                "tags": tags,
                "extra": {
                    "kind_basis": kind_basis,
                    "project_run_index": r.get("index"),
                    "created_at_ts": j.get("created_at_ts"),
                    "summary_metric_count": len(summary),
                    "series_metric_keys": r.get("series_metric_keys") or [],
                    "metadata_git": meta.get("git"),
                    "runtime_command": ((meta.get("runtime") or {}) or {}).get("command"),
                    "runtime_cwd": ((meta.get("runtime") or {}) or {}).get("cwd"),
                    "swanlab_version": ((meta.get("swanlab") or {}) or {}).get("version"),
                    "run_dir": run_dir,
                    "link_method": link_method,
                    "link_status": link_status,
                    "linked_local_path": link_path,
                    "receipt_match": candidates[0] if candidates else None,
                    "config_experiment_id": exp_id,
                    "terminal_data": config.get("terminal_data"),
                    "evidence_class": config.get("evidence_class") or config.get("source_kind"),
                    "backfill_kind": config.get("backfill_kind"),
                    "retrospective_summary": config.get("retrospective_summary"),
                    "platform_contacted": config.get("platform_contacted"),
                    "real_model_calls": config.get("real_model_calls"),
                    "qwen_involved": qwen_involved,
                },
            })
    # write
    with open(OUT / "swanlab_runs.jsonl", "w", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    kinds: dict[str, int] = {}
    for row in rows:
        kinds[row["run_kind"]] = kinds.get(row["run_kind"], 0) + 1
    links: dict[str, int] = {}
    for row in rows:
        links[row["extra"]["link_status"]] = links.get(row["extra"]["link_status"], 0) + 1
    projects: dict[str, int] = {}
    for row in rows:
        projects[row["project"]] = projects.get(row["project"], 0) + 1
    stats = {
        "generated_at": NOW,
        "n_runs": len(rows),
        "runs_by_project": projects,
        "runs_by_kind": kinds,
        "link_status": links,
        "api_counts": {p: (read_json(RAW / fn, {}).get("run_count")) for p, fn in PROJECTS},
    }
    (RAW / "swanlab_run_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
