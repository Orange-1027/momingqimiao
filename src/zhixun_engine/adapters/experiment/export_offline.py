"""Offline record export: reference the verified cloud batch and stage new runs.

This module never writes to SwanLab or any other network target. It performs two
independent jobs:

1. ``synced_reference`` -- read the accepted D0 cloud backfill evidence
   (``outputs/experiments/d0-cloud-sync/``) and expose the 17 records that were
   already uploaded and verified through the SwanLab API. Those records are
   referenced, never re-uploaded or re-created.
2. ``pending_sync`` -- scan the local experiment tree for runs that are not part
   of the 17-record batch, build a *stable* mapping (experiment id -> export
   fingerprint), sanitize every record (no local absolute paths, URLs or
   credentials), and keep the run -> experiment -> evidence chain with file
   hashes. These records stay local until an authorized sync round.

The generated artifacts are plain JSON/Markdown under the chosen output
directory; the default target is ``outputs/experiments/d2-evidence/export``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from zhixun_engine.adapters.experiment.swanlab import RECORD_FIELDS

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT_DIR = REPO_ROOT / "outputs/experiments/d2-evidence/export"
SYNC_MAPPING = REPO_ROOT / "outputs/experiments/d0-cloud-sync/mapping.json"
SYNC_EXPORTS = REPO_ROOT / "outputs/experiments/d0-cloud-sync/allowlisted-exports.json"
SYNC_READBACK = REPO_ROOT / "outputs/experiments/d0-cloud-sync/cloud-readback.json"
SYNC_SDK_DIR = REPO_ROOT / "outputs/experiments/d0-cloud-sync/sdk"
MANIFEST = REPO_ROOT / "configs/m0/manifest.v1.json"
EXPERIMENTS_ROOT = REPO_ROOT / "outputs/experiments"

STAGE_TASKS = {
    "d0-1", "d0-2", "d0-3", "d0-4", "d1-dn", "system",
}
TASK_SLUGS = {"gas", "bearing", "engine", "system"}
# Stage names that are produced by this evidence tool itself or are plain
# artifact bundles, never experiment runs to export.
NON_RUN_STAGES = {"d2-evidence", "d0-4"}
RUN_MARKERS = ("experiment.json", "swanlab_mapping.json", "result.json",
               "checks.json", "failure.json", "per_batch.json", "comparison.json",
               "plan.json", "pre_registration.json", "evidence_package.json",
               "file_access_audit.json")
RUN_ID_RE = re.compile(
    r"^(d0-1|d0-2|d0-3|d0-4|d1-dn|system)-(gas|bearing|engine|system)"
    r"-\d{8}T\d{6}Z-[0-9a-f]{8}$"
)
CLOUD_URL_RE = re.compile(r"https?://[^\s\"']+")
WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'|)<>]*")
SECRET_RE = re.compile(
    r"(?i)(authorization\s*[:=]|api[_-]?key\s*[:=]|secret\s*[:=]|password\s*[:=]|bearer\s+[A-Za-z0-9._-]+)"
)
SAFE_PREFIXES = (
    "outputs/", "configs/", "docs/", "src/", "tests/", "scripts/", "logs/",
    "requirements.lock.txt", "README.md", "AGENTS.md",
)

# Runs/files expected from the parallel tasks of the 2026-11-12 round. They are
# registered as dependencies so the export is honest about incomplete evidence.
ROUND2_DEPENDENCIES = (
    {
        "task_id": "task-1", "owner": "gas-harness",
        "item": "气体 MLP E0/E2 batch3-8 A_SIMULATED 对照",
        "expected_path": "outputs/experiments/d1-mlp-e0e2/",
        "required_for": "赛题规则 PDF 第3-4页：漂移监测-诊断-实验-评估-回滚闭环的真实批次证据",
    },
    {
        "task_id": "task-2", "owner": "unified-harness",
        "item": "统一 Harness A/B/C 切换、恢复、10 轮合成状态机",
        "expected_path": "outputs/experiments/d2-unified/",
        "required_for": "赛题规则 PDF 第3页：无人干预自主运行；交接书 §三.1/§三.2",
    },
    {
        "task_id": "task-3", "owner": "task-training",
        "item": "轴承 B-RUL 与发动机 C-RUL 官方 checkpoint 接续对照",
        "expected_path": "outputs/experiments/d2-training/",
        "required_for": "平台截图三任务起点；交接书 §三.3",
    },
    {
        "task_id": "task-4", "owner": "llm-platform",
        "item": "PyTRiO 适配、有限决策菜单、模拟 Provider 与平台契约",
        "expected_path": "outputs/experiments/d2-llm/",
        "required_for": "赛题规则 PDF 第3-4页：PyTRiO 模型驱动；至少3条读历史-做实验-依据结果决策链路",
    },
    {
        "task_id": "task-6", "owner": "gas-harness",
        "item": "气体配对策略对照 DEV_CONTROL（head-only vs 全层续训）",
        "expected_path": "outputs/experiments/d2-gas-strategy/",
        "required_for": "交接书 §三.3：分开衡量样本覆盖收益与更新策略收益",
    },
)


# --------------------------------------------------------------------------- #
# small deterministic helpers
# --------------------------------------------------------------------------- #
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(path.suffix + ".tmp")
    staged.write_text(
        json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    staged.replace(path)


def repo_relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return "<outside-repo>/" + path.name


# --------------------------------------------------------------------------- #
# sanitization
# --------------------------------------------------------------------------- #
def _sanitize_string(value: str, report: dict) -> str:
    if WINDOWS_PATH_RE.search(value) or CLOUD_URL_RE.search(value) or SECRET_RE.search(value):
        report["redacted_values"] += 1
        kinds = []
        if WINDOWS_PATH_RE.search(value):
            kinds.append("absolute_path")
        if CLOUD_URL_RE.search(value):
            kinds.append("url")
        if SECRET_RE.search(value):
            kinds.append("credential")
        report["redacted_kinds"].update(kinds)
        # Never keep the original text (it is the sensitive value): bind a
        # truncated SHA-256 so the redaction stays auditable without leaking.
        report["redacted_samples"].append({
            "kinds": sorted(set(kinds)),
            "value_sha256_12": sha256_bytes(value.encode("utf-8", "replace"))[:12],
        })
        return "<redacted:" + "+".join(sorted(set(kinds))) + ">"
    return value


def sanitize(value, report: dict):
    """Recursively redact paths/URLs/credentials; never touch relative repo paths."""

    if isinstance(value, dict):
        cleaned = {}
        for key, item in value.items():
            clean_key = _sanitize_string(key, report) if isinstance(key, str) else key
            if clean_key in cleaned:  # keep the structure deterministic after redaction
                clean_key = f"{clean_key}#{len(cleaned)}"
            cleaned[clean_key] = sanitize(item, report)
        return cleaned
    if isinstance(value, list):
        return [sanitize(item, report) for item in value]
    if isinstance(value, str):
        return _sanitize_string(value, report)
    return value


def assert_clean(payload) -> None:
    serialized = canonical(payload)
    if WINDOWS_PATH_RE.search(serialized):
        raise RuntimeError("absolute Windows path leaked into export")
    if CLOUD_URL_RE.search(serialized):
        raise RuntimeError("URL leaked into offline export")
    if SECRET_RE.search(serialized):
        raise RuntimeError("credential-like field leaked into export")


# --------------------------------------------------------------------------- #
# synced reference: the 17 already-verified records
# --------------------------------------------------------------------------- #
def load_synced_reference() -> dict:
    if not SYNC_MAPPING.is_file():
        raise RuntimeError(f"missing accepted cloud mapping: {SYNC_MAPPING}")
    mapping = read_json(SYNC_MAPPING)
    exports = read_json(SYNC_EXPORTS)
    readback = read_json(SYNC_READBACK) if SYNC_READBACK.is_file() else {}
    runs = mapping.get("runs") or {}
    if len(runs) != 17:
        raise RuntimeError(f"expected 17 verified D0 records, found {len(runs)}")
    exports_by_id = {}
    for item in exports:
        experiment_id = item["config"]["experiment_id"]
        if experiment_id in exports_by_id:
            raise RuntimeError(f"duplicate allowlisted export: {experiment_id}")
        exports_by_id[experiment_id] = item

    records = []
    sdk_logs = []
    for experiment_id in sorted(runs):
        entry = runs[experiment_id]
        if entry.get("status") != "VERIFIED_VIA_API":
            raise RuntimeError(f"record not verified through API: {experiment_id}")
        if entry.get("cloud_state") != "FINISHED":
            raise RuntimeError(f"cloud run not FINISHED: {experiment_id}")
        if experiment_id not in exports_by_id:
            raise RuntimeError(f"missing allowlisted export for {experiment_id}")
        local_run_id = entry["local_sdk_run_id"]
        exports_by_id[experiment_id]["config"]["original_sdk_run_id"] = local_run_id
        parts = experiment_id.split("-")
        if experiment_id.startswith("system-"):
            stage, task = "system", parts[1]
        else:
            stage, task = "-".join(parts[:2]), parts[2]
        # The mapping records the digest of the ORIGINAL native SDK log that was
        # written when the run executed (inside the run directory), not the log
        # re-created by the backfill under d0-cloud-sync/sdk/.
        original_matches = sorted(
            (EXPERIMENTS_ROOT / stage / task / experiment_id).glob(
                f"swanlab/run-*/run-{local_run_id}.swanlab"
            )
        )
        if len(original_matches) != 1:
            raise RuntimeError(f"expected exactly one original SDK log for {local_run_id}")
        original_log = original_matches[0]
        if sha256_file(original_log) != entry.get("original_sdk_log_sha256"):
            raise RuntimeError(f"original SDK log digest mismatch: {local_run_id}")
        backfill_matches = sorted(SYNC_SDK_DIR.glob(f"run-*-{local_run_id}/run-{local_run_id}.swanlab"))
        if len(backfill_matches) != 1:
            raise RuntimeError(f"expected exactly one backfill SDK log for {local_run_id}")
        backfill_log = backfill_matches[0]
        sdk_rel = repo_relative(original_log)
        backfill_rel = repo_relative(backfill_log)
        record = {
            "experiment_id": experiment_id,
            "stage": stage,
            "task": task,
            "local_sdk_run_id": local_run_id,
            "cloud_run_id": entry.get("cloud_run_id"),
            "cloud_run_slug": entry.get("cloud_run_slug"),
            "url": entry.get("url"),
            "cloud_state": entry.get("cloud_state"),
            "verified_at": entry.get("verified_at"),
            "metrics_verified": entry.get("metrics_verified"),
            "evidence_summary_verified": entry.get("evidence_summary_verified"),
            "record_sha256": entry.get("original_sdk_log_sha256"),
            "export_fingerprint": sha256_bytes(
                canonical(exports_by_id[experiment_id]["config"]).encode("utf-8")
            ),
            "export_record": exports_by_id[experiment_id],
            "chain": {
                "local_run": repo_relative(EXPERIMENTS_ROOT / stage / task / experiment_id),
                "original_native_sdk_log": {"path": sdk_rel,
                                            "sha256": sha256_file(original_log)},
                "backfill_sdk_log": {"path": backfill_rel,
                                     "sha256": sha256_file(backfill_log)},
                "cloud_mapping": {
                    "path": repo_relative(SYNC_MAPPING),
                    "sha256": sha256_file(SYNC_MAPPING),
                },
                "allowlisted_exports": {
                    "path": repo_relative(SYNC_EXPORTS),
                    "sha256": sha256_file(SYNC_EXPORTS),
                },
            },
            "evidence_class": "PLATFORM",
            "metrics_scope": "A_SIMULATED",
            "sync_status": "ALREADY_SUBMITTED_AND_VERIFIED",
            "action": "reference_only_do_not_resubmit",
        }
        assert_clean(record["export_record"]["config"])
        records.append(record)
        sdk_logs.append({
            "run_id": local_run_id,
            "original_log": {"path": sdk_rel, "sha256": sha256_file(original_log),
                             "bytes": original_log.stat().st_size},
            "backfill_log": {"path": backfill_rel, "sha256": sha256_file(backfill_log),
                             "bytes": backfill_log.stat().st_size},
        })

    return {
        "schema": "zxe-offline-export/synced-reference-1.0",
        "generated_at": utc_now(),
        "source": {
            "mapping": {"path": repo_relative(SYNC_MAPPING), "sha256": sha256_file(SYNC_MAPPING)},
            "exports": {"path": repo_relative(SYNC_EXPORTS), "sha256": sha256_file(SYNC_EXPORTS)},
            "readback": (
                {"path": repo_relative(SYNC_READBACK), "sha256": sha256_file(SYNC_READBACK)}
                if SYNC_READBACK.is_file() else None
            ),
        },
        "workspace": mapping.get("workspace"),
        "project": mapping.get("project"),
        "project_url": mapping.get("project_url"),
        "cloud_record_count": len(records),
        "initial_cloud_count": mapping.get("initial_cloud_count"),
        "sdk_version": mapping.get("sdk_version"),
        "rule": "17 verified records are referenced as-is; no new cloud run is created "
                "and no record is re-submitted in this round.",
        "records": records,
        "native_sdk_logs": sdk_logs,
        "readback_present": bool(readback),
    }


# --------------------------------------------------------------------------- #
# local run discovery and pending-sync manifest
# --------------------------------------------------------------------------- #
def _looks_like_run(path: Path) -> bool:
    return path.is_dir() and any((path / marker).is_file() for marker in RUN_MARKERS)


def _infer_task(run_name: str, candidates: list[str]) -> str:
    for candidate in candidates:
        if candidate in TASK_SLUGS:
            return candidate
    lowered = run_name.lower()
    for task in ("gas", "bearing", "engine"):
        if task in lowered:
            return task
    return "unknown"


def _stage_has_aggregate(stage_dir: Path) -> bool:
    return (
        (stage_dir / "summary.json").is_file()
        or (stage_dir / "adapter-verification.json").is_file()
    )


def discover_runs() -> list[Path]:
    """Find run directories in the supported layouts.

    * ``<stage>/<task>/<run>`` (registered experiments, e.g. d0-1/gas/<id>)
    * ``<stage>/<run>`` (task-specific stages, e.g. d1-mlp-e0e2/<id>)
    * ``<stage>`` itself when the stage root holds a family aggregate
      (e.g. ``d2-unified/summary.json``); it is exported as one family record.
    """

    if not EXPERIMENTS_ROOT.is_dir():
        return []
    runs = []
    for stage_dir in sorted(EXPERIMENTS_ROOT.iterdir()):
        if not stage_dir.is_dir() or stage_dir.name in NON_RUN_STAGES:
            continue
        if _stage_has_aggregate(stage_dir):
            runs.append(stage_dir)
        for first in sorted(stage_dir.iterdir()):
            if not first.is_dir():
                continue
            if _looks_like_run(first):
                runs.append(first)
                continue
            for second in sorted(first.iterdir()):
                if _looks_like_run(second) or RUN_ID_RE.fullmatch(second.name):
                    runs.append(second)
    return runs


def run_relative_parts(run_dir: Path) -> tuple[str, str]:
    """Return ``(stage, task)`` for all supported layouts."""

    parts = run_dir.relative_to(EXPERIMENTS_ROOT).parts
    stage = parts[0]
    if len(parts) == 1:  # stage root aggregate
        return stage, _infer_task(run_dir.name, [])
    if len(parts) == 2:  # stage/run
        return stage, _infer_task(run_dir.name, [])
    return stage, _infer_task(run_dir.name, [parts[1]])


def _evidence_files(run_dir: Path, limit: int = 200) -> list[dict]:
    candidates: list[Path] = []
    for name in (
        "experiment.json", "swanlab_mapping.json", "result.json", "checks.json",
        "failure.json", "predict_report.json", "code_identity.json",
        "environment.json", "ledgers/events.jsonl", "ledgers/ledger.sqlite",
        "freeze-manifest.json", "summary.json", "comparison.json",
        "adapter-verification.json",
    ):
        path = run_dir / name
        if path.is_file():
            candidates.append(path)
    for pattern in ("seals/**/*.json", "candidates/**/*.json", "recovery/**/*.json",
                    "evidence/*.json", "ledgers/export/*.json"):
        candidates.extend(sorted(run_dir.glob(pattern)))
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        seen.add(path)
        unique.append(path)
    truncated = len(unique) > limit
    files = []
    for path in unique[:limit]:
        entry = {"path": repo_relative(path), "bytes": path.stat().st_size}
        if path.stat().st_size <= 8 * 1024 * 1024:
            entry["sha256"] = sha256_file(path)
        else:
            entry["sha256"] = None
            entry["hash_note"] = "skipped: file larger than 8 MiB"
        files.append(entry)
    return files


def build_record(run_dir: Path, report: dict) -> dict:
    experiment_json = run_dir / "experiment.json"
    mapping_json = run_dir / "swanlab_mapping.json"
    mapping = read_json(mapping_json) if mapping_json.is_file() else {}
    if experiment_json.is_file():
        experiment = read_json(experiment_json)
    else:
        experiment = {}
    local_record = {}
    missing = []
    for field in RECORD_FIELDS:
        if field in experiment and experiment[field] is not None:
            local_record[field] = experiment[field]
        else:
            missing.append(field)
    layout_stage, layout_task = run_relative_parts(run_dir)
    tags = list(mapping.get("tags") or experiment.get("tags") or [])
    run = {
        "experiment_id": experiment.get("experiment_id") or run_dir.name,
        "stage": experiment.get("stage") or layout_stage,
        "task": experiment.get("task") or layout_task,
        "dir": repo_relative(run_dir),
        "layout": "stage/task/run" if len(
            run_dir.relative_to(EXPERIMENTS_ROOT).parts) == 3 else "stage/run",
        "tags": tags,
        "local_sdk_run_id": experiment.get("swanlab_run_id") or mapping.get("swanlab_run_id"),
        "requested_mode": mapping.get("requested_mode"),
        "run_status": mapping.get("run_status"),
        "sync_status": mapping.get("sync_status"),
    }
    sanitized = sanitize(local_record, report)
    return {
        "run": run,
        "experiment": {
            "record_fields": sanitized,
            "missing_fields": missing,
            "record_sha256": (
                sha256_bytes(experiment_json.read_bytes()) if experiment_json.is_file() else None
            ),
            "record_source": "experiment.json" if experiment_json.is_file() else "evidence_only",
        },
        "evidence": _evidence_files(run_dir),
        "has_experiment_json": experiment_json.is_file(),
        "has_swanlab_mapping": mapping_json.is_file(),
    }


SYNTHETIC_TAGS = {"synthetic", "synthetic_only", "connectivity-only", "connectivity_only"}


def classify(record: dict) -> str:
    run = record["run"]
    lowered_tags = {str(tag).lower() for tag in run.get("tags") or []}
    if run["experiment_id"].startswith("system-") or lowered_tags & SYNTHETIC_TAGS:
        return "NOT_FOR_SYNC_BY_REQUEST"
    if not record["evidence"]:
        return "SKIP_NO_EVIDENCE"
    if record["has_experiment_json"] and not record["experiment"]["missing_fields"]:
        return "PENDING_OFFLINE_SYNC"
    return "PENDING_OFFLINE_SYNC_INCOMPLETE_RECORD"


def fingerprint(record: dict) -> str:
    derived = record.get("derived_record") or {}
    payload = {
        "run": record["run"],
        "record_fields": record["experiment"]["record_fields"],
        "missing_fields": record["experiment"]["missing_fields"],
        "evidence": [(item["path"], item["sha256"]) for item in record["evidence"]],
        "derived_sha256": derived.get("derived_sha256"),
        "derivation_kind": derived.get("derivation_kind"),
    }
    return sha256_bytes(canonical(payload).encode("utf-8"))


def build_pending(synced_ids: set[str]) -> dict:
    manifest = read_json(MANIFEST)
    swanlab = manifest["swanlab"]
    report = {"redacted_values": 0, "redacted_kinds": set(), "redacted_samples": []}
    records, mapping, skipped = [], {}, []
    for run_dir in discover_runs():
        if run_dir.name in synced_ids:
            continue
        record = build_record(run_dir, report)
        state = classify(record)
        if state == "PENDING_OFFLINE_SYNC_INCOMPLETE_RECORD":
            derived = derive_standard_record(run_dir, report)
            if derived is not None:
                record["derived_record"] = derived
                state = DERIVED_STATUS
        record["sync_status"] = state
        record["sync_target"] = {
            "workspace": swanlab["workspace"],
            "project": swanlab["new_project"],
            "mode_required": "online",
            "authorization": "not_granted_this_round: local_only",
        }
        if state == "NOT_FOR_SYNC_BY_REQUEST":
            skipped.append({
                "experiment_id": run_dir.name,
                "reason": "system/synthetic/connectivity-only evidence is not a cloud "
                          "experiment record (mode=none by request)",
            })
            continue
        if state == "SKIP_NO_EVIDENCE":
            skipped.append({"experiment_id": run_dir.name, "reason": "no exportable evidence files"})
            continue
        experiment_id = record["run"]["experiment_id"]
        if experiment_id in mapping:
            # Replay arm names are reused across stages. Keep the first ID
            # stable and disambiguate subsequent records by their full run path.
            experiment_id = run_dir.relative_to(EXPERIMENTS_ROOT).as_posix()
            record["run"]["experiment_id"] = experiment_id
        digest = fingerprint(record)
        record["fingerprint"] = digest
        record["record_sha256"] = sha256_bytes(canonical(record["experiment"]["record_fields"])
                                               .encode("utf-8"))
        records.append(record)
        mapping[experiment_id] = {
            "status": state,
            "stage": record["run"]["stage"],
            "task": record["run"]["task"],
            "layout": record["run"]["layout"],
            "record_source": (
                "derived_standard_record" if state == DERIVED_STATUS
                else record["experiment"]["record_source"]
            ),
            "derivation_kind": (
                record["derived_record"]["derivation_kind"]
                if state == DERIVED_STATUS else None
            ),
            "fingerprint": digest,
            "local_sdk_run_id": record["run"]["local_sdk_run_id"],
            "record_sha256": record["record_sha256"],
            "evidence_files": len(record["evidence"]),
        }

    dependencies = []
    for item in ROUND2_DEPENDENCIES:
        path = REPO_ROOT / item["expected_path"]
        dependencies.append({
            **item,
            "present_now": path.exists(),
            "status": "已整合" if path.exists() else "待整合",
        })

    sanitization = {
        "redacted_values": report["redacted_values"],
        "redacted_kinds": sorted(report["redacted_kinds"]),
        "redacted_samples": report["redacted_samples"][:10],
        "rule": "absolute Windows paths, URLs and credential-like strings are replaced with "
                "<redacted:...>; relative repo paths are kept; assert_clean re-checks the result",
    }
    derived_records = [record for record in records if record.get("derived_record")]
    coverage: dict[str, int] = {}
    for record in derived_records:
        stage = record["run"]["stage"]
        coverage[stage] = coverage.get(stage, 0) + 1
    expected_families = ("d1-mlp-e0e2", "d2-training", "d2-llm",
                         "d2-unified", "d2-gas-strategy") + ROUND2_STAGES
    families_missing = [family for family in expected_families if family not in coverage]
    summary = {
        "pending_total": len(records),
        "pending_complete_records": sum(1 for r in records
                                        if r["sync_status"] == "PENDING_OFFLINE_SYNC"),
        "pending_derived_records": len(derived_records),
        "pending_incomplete_records": sum(
            1 for r in records if r["sync_status"] == "PENDING_OFFLINE_SYNC_INCOMPLETE_RECORD"
        ),
        "not_for_sync": len(skipped),
        "derived_coverage": dict(sorted(coverage.items())),
        "families_missing": families_missing,
        "dependencies_pending": sum(1 for d in dependencies if d["status"] == "待整合"),
        "dependencies_present": sum(1 for d in dependencies if d["status"] == "已整合"),
    }
    return {
        "schema": "zxe-offline-export/pending-sync-1.0",
        "generated_at": utc_now(),
        "round": "2026-11-12 T5 delivery evidence round 2 (derived records)",
        "source_mapping": {
            "path": repo_relative(SYNC_MAPPING), "sha256": sha256_file(SYNC_MAPPING),
        },
        "target": {
            "workspace": swanlab["workspace"],
            "project": swanlab["new_project"],
            "current_round_authorization": "local_only_no_cloud_write",
        },
        "cloud_write_performed": False,
        "derivation": {
            "schema": DERIVED_SCHEMA,
            "note": DERIVATION_NOTE,
            "derivation_kinds": sorted({record["derived_record"]["derivation_kind"]
                                        for record in derived_records}),
            "source_files_hashed": True,
        },
        "summary": summary,
        "runs": mapping,
        "records": records,
        "skipped": skipped,
        "dependencies": dependencies,
        "sanitization": sanitization,
    }


# --------------------------------------------------------------------------- #
# read-only standard-record derivation for new run families
# --------------------------------------------------------------------------- #
DERIVED_STATUS = "PENDING_OFFLINE_SYNC_DERIVED_RECORD"
DERIVED_SCHEMA = "zxe-offline-export/derived-record-1.0"
DERIVATION_NOTE = (
    "派生记录只读自源运行证据生成（每个源文件已绑定 SHA-256），不改变工程原件；"
    "原运行目录未被写入或修改。派生记录仅用于离线待同步清单与人工复核，"
    "不能替代源运行证据，也不是云端实验记录。"
)
STANDARD_FIELDS = (
    "experiment_id", "run_id", "task", "stage", "evidence_class", "source_kind",
    "config_summary", "key_metrics", "threshold_records", "timestamps",
    "evidence_paths", "conclusion",
)
SOURCE_FILE_NAMES = (
    "result.json", "checks.json", "per_batch.json", "per_batch_table.md",
    "experiment.json", "swanlab_mapping.json", "environment.json",
    "code_identity.json", "preregistration.json", "pre_registration.json",
    "training.json", "history.jsonl", "failure.json", "diagnostics/summary.json",
    "config/snapshot.json", "config_snapshot.json", "config/plan_snapshot.json",
    "run_manifest.json", "ledgers/events.jsonl", "README.md", "index.json",
    "summary.json", "comparison.json", "adapter-verification.json",
    "file_access_audit.json", "evidence_registry.json", "resources.json",
    "costs.json", "plan.json", "evidence_package.json", "prereg_freeze.json",
)
SOURCE_FILE_GLOBS = ("evidence/*.json", "diagnostics/*.json", "protocol-*.json",
                     "decisions/*.json", "evaluation/*.json", "recovery/*.json",
                     "tables/*.json", "diagnosis/*/*.json")
MAX_SOURCE_FILES = 24
MAX_SOURCE_HASH_BYTES = 8 * 1024 * 1024
METRIC_KEY_RE = re.compile(
    r"(macro_f1|accuracy|balanced|rmse|mae|overestimate|underestimate|recall|"
    r"precision|support|retention|delta|loss|learning_rate|steps|epochs|"
    r"n_samples|n_rows|rows|wall_seconds|cpu_seconds|peak_memory|minutes|cycles)",
    re.I,
)
EVIDENCE_CLASSES = ("A_SIMULATED", "SYNTHETIC_ONLY", "MOCK_PLATFORM", "PLATFORM")


def _safe_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _source_entry(path: Path) -> dict:
    path = Path(path)
    entry = {"path": repo_relative(path), "bytes": path.stat().st_size}
    if entry["bytes"] <= MAX_SOURCE_HASH_BYTES:
        entry["sha256"] = sha256_file(path)
    else:
        entry["sha256"] = None
        entry["hash_note"] = "skipped: file larger than 8 MiB"
    return entry


def collect_source_files(run_dir: Path) -> list[Path]:
    files: list[Path] = []
    for name in SOURCE_FILE_NAMES:
        path = run_dir / name
        if path.is_file():
            files.append(path)
    for pattern in SOURCE_FILE_GLOBS:
        files.extend(sorted(run_dir.glob(pattern)))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in files:
        if path.is_file() and path not in seen:
            seen.add(path)
            unique.append(path)
    return unique[:MAX_SOURCE_FILES]


def _collect_metrics(value, prefix: str, out: dict, *, depth: int = 0,
                     limit: int = 70) -> None:
    if len(out) >= limit or depth > 7:
        return
    if isinstance(value, dict):
        for key in list(value)[:80]:
            child = value[key]
            path = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(child, (dict, list)):
                _collect_metrics(child, path, out, depth=depth + 1, limit=limit)
            elif isinstance(child, bool):
                if re.search(r"(pass|ok|verified|equal|unchanged|used|promoted|triggered)$",
                             str(key), re.I):
                    out[path] = child
            elif isinstance(child, (int, float)) and not isinstance(child, bool):
                if METRIC_KEY_RE.search(str(key)):
                    out[path] = child
    elif isinstance(value, list):
        for index, child in enumerate(value[:8]):
            _collect_metrics(child, f"{prefix}[{index}]", out, depth=depth + 1, limit=limit)


def _event_timings(run_dir: Path) -> dict:
    events = run_dir / "ledgers/events.jsonl"
    result = {"event_wall_seconds": {}, "run_span_seconds": None,
              "event_count": 0, "kinds": {}}
    if not events.is_file():
        return result
    from datetime import datetime

    arrivals, scored, kinds = {}, {}, {}
    first_at = last_at = None
    for line in events.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        kind = row.get("kind")
        kinds[kind] = kinds.get(kind, 0) + 1
        stamp = row.get("at")
        if stamp:
            first_at = first_at or stamp
            last_at = stamp
        payload = row.get("payload") or {}
        event_id = payload.get("event_id")
        if not event_id:
            continue
        if kind == "event_arrived":
            arrivals.setdefault(event_id, stamp)
        elif kind == "batch_scored":
            scored[event_id] = stamp

    def parse(value):
        if not value:
            return None
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None

    for event_id, started in arrivals.items():
        finished = parse(scored.get(event_id))
        begin = parse(started)
        if finished and begin:
            result["event_wall_seconds"][event_id] = round(
                (finished - begin).total_seconds(), 6)
    first, last = parse(first_at), parse(last_at)
    if first and last:
        result["run_span_seconds"] = round((last - first).total_seconds(), 6)
    result["event_count"] = len(arrivals)
    result["kinds"] = dict(sorted(kinds.items()))
    return result


def _evidence_class_of(*values) -> str:
    for value in values:
        if isinstance(value, str):
            for candidate in EVIDENCE_CLASSES:
                if value == candidate:
                    return candidate
        elif isinstance(value, (list, tuple)):
            for candidate in EVIDENCE_CLASSES:
                if candidate in value:
                    return candidate
    return "A_SIMULATED"


def _conclusion_of(status, error=None, extra: str = "") -> str:
    text = f"status={status or 'UNKNOWN'}"
    if error:
        text += f"; error={error.get('type')}: {str(error.get('message'))[:220]}"
    else:
        text += "; 运行完成，详见 threshold_records 与 key_metrics"
    if extra:
        text += f"; {extra}"
    return text


def _derive_d1_mlp(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    failure = _safe_json(run_dir / "failure.json")
    per_batch = _safe_json(run_dir / "per_batch.json")
    checks = _safe_json(run_dir / "checks.json")
    diagnostics = _safe_json(run_dir / "diagnostics/summary.json")
    warnings: list[str] = []
    if result:
        exp = result.get("experiment_id") or run_dir.name
        run_id = result.get("run_id") or run_dir.name
        context = result.get("official_context") or {}
        standard = {
            "experiment_id": exp,
            "run_id": run_id,
            "task": result.get("task") or task,
            "stage": stage,
            "evidence_class": _evidence_class_of(result.get("evidence_class"),
                                                 result.get("source_kind")),
            "source_kind": result.get("source_kind") or result.get("run_mode"),
            "config_summary": {
                "phase": result.get("phase"),
                "plan_id": result.get("plan_id"),
                "plan_version": result.get("plan_version"),
                "plan_sha256_before": result.get("plan_sha256_before"),
                "plan_sha256_after": result.get("plan_sha256_after"),
                "run_mode": result.get("run_mode"),
                "mode": result.get("mode"),
                "initial_checkpoint_sha256": context.get("initial_checkpoint_sha256"),
                "event_sequence": [
                    {"event_id": item.get("event_id"), "unit_id": item.get("unit_id"),
                     "order": item.get("order")}
                    for item in (result.get("event_sequence") or [])
                ],
                "candidate_budget_used": len(result.get("candidates") or []),
                "qwen_calls": result.get("qwen_calls"),
                "cloud_writes": result.get("cloud_writes"),
                "swanlab_mode": result.get("swanlab_mode"),
                "cycle": result.get("cycle"),
                "evidence_scope": result.get("evidence_scope"),
                "independent_evidence": result.get("independent_evidence"),
                "supersedes": result.get("supersedes"),
            },
            "key_metrics": {},
            "threshold_records": {},
            "timestamps": {"created_at": result.get("created_at")},
            "evidence_paths": [],
            "conclusion": "",
        }
        if per_batch:
            for row in per_batch:
                event_id = row.get("event_id") or "event"
                for arm in ("e0", "e2"):
                    metrics = row.get(arm) or {}
                    for key in ("macro_f1_fixed6", "accuracy", "macro_f1_present_classes"):
                        if isinstance(metrics.get(key), (int, float)):
                            standard["key_metrics"][f"{event_id}/{arm}/{key}"] = metrics[key]
                delta = (row.get("e2_vs_e0") or {}).get("macro_f1_delta")
                if isinstance(delta, (int, float)):
                    standard["key_metrics"][f"{event_id}/e2_minus_e0/macro_f1_delta"] = delta
        summary = result.get("summary") or {}
        for arm in ("e0", "e2"):
            block = summary.get(arm) or {}
            for key in ("mean_equal_weight", "min", "max", "mean_accuracy_equal_weight"):
                if isinstance(block.get(key), (int, float)):
                    standard["key_metrics"][f"summary/{arm}/{key}"] = block[key]
        mean_delta = (summary.get("e2_minus_e0") or {}).get("mean_macro_f1_delta")
        if isinstance(mean_delta, (int, float)):
            standard["key_metrics"]["summary/e2_minus_e0/mean_macro_f1_delta"] = mean_delta
        old_audit = result.get("old_domain_audit") or {}
        if isinstance(old_audit.get("retention_delta_macro_f1"), (int, float)):
            standard["key_metrics"]["old_domain_audit/retention_delta_macro_f1"] = (
                old_audit["retention_delta_macro_f1"])
        locked = result.get("locked_final") or {}
        opens = sum(int(value or 0) for value in (locked.get("file_open_counts") or {}).values())
        standard["threshold_records"] = {
            "checks_total": (checks or {}).get("counts", {}).get("total"),
            "checks_pass": (checks or {}).get("counts", {}).get("pass"),
            "checks_all_pass": result.get("checks_all_pass"),
            "triggered_events": sum(1 for item in (result.get("trigger_records") or [])
                                    if item.get("triggered")),
            "candidates_trained": len(result.get("candidates") or []),
            "gate_decisions": _count_decisions(result.get("gate_evaluations") or []),
            "promotion_records": len(result.get("promotions") or []),
            "promotions_used": len([item for item in (result.get("promotions") or [])
                                    if item.get("promoted")]),
            "rollbacks": len(result.get("rollbacks") or []),
            "negative_tests": len(result.get("negative_tests") or []),
            "bypass_tests": len(result.get("bypass_tests") or []),
            "locked_final_file_opens": opens,
            "promotion_observations": (result.get("promotion_observations") or {}).get(
                "note") or (
                diagnostics.get("promotion_observations") if diagnostics else None),
        }
        timings = _event_timings(run_dir)
        standard["timestamps"].update({
            "run_span_seconds": timings["run_span_seconds"],
            "event_wall_seconds": timings["event_wall_seconds"],
        })
        standard["evidence_paths"] = [
            repo_relative(path) for path in collect_source_files(run_dir)]
        standard["conclusion"] = _conclusion_of(
            result.get("status"),
            extra=(f"E2-E0 mean macro_f1 delta={mean_delta}; "
                   f"gate decisions={standard['threshold_records']['gate_decisions']}; "
                   f"promotions_used={standard['threshold_records']['promotions_used']}"),
        )
        return {"standard": standard, "warnings": warnings,
                "derivation_kind": "family_adapter:d1-mlp-e0e2"}
    if failure:
        return {
            "standard": {
                "experiment_id": run_dir.name,
                "run_id": run_dir.name,
                "task": task,
                "stage": stage,
                "evidence_class": _evidence_class_of(),
                "source_kind": "A_SIMULATED",
                "config_summary": {"phase": stage, "note": "失败尝试，仅保留失败证据"},
                "key_metrics": {},
                "threshold_records": {"error_type": failure.get("error_type"),
                                      "captured_at": failure.get("captured_at")},
                "timestamps": {"created_at": failure.get("captured_at")},
                "evidence_paths": [repo_relative(path)
                                   for path in collect_source_files(run_dir)],
                "conclusion": _conclusion_of("FAILED", failure),
            },
            "warnings": ["run has no result.json; derived from failure.json only"],
            "derivation_kind": "family_adapter:d1-mlp-e0e2-failure",
        }
    return None


def _count_decisions(records: list) -> dict:
    counts: dict[str, int] = {}
    for item in records:
        if not isinstance(item, dict):
            continue
        decision = (item.get("rule_result") or {}).get("decision") or item.get("decision")
        if decision:
            counts[str(decision)] = counts.get(str(decision), 0) + 1
    return counts


def _derive_d2_training(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    if not result:
        return None
    provenance = result.get("label_provenance") or {}
    checks = result.get("checks") or {}
    verdicts = result.get("event_verdicts")
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": result.get("task_slug") or task,
        "stage": result.get("stage") or stage,
        "evidence_class": _evidence_class_of(result.get("evidence_class")),
        "source_kind": "A_SIMULATED (official package checkpoint + declared label provenance)",
        "config_summary": {
            "task_key": result.get("task_key"),
            "protocol_sha256": result.get("protocol_sha256"),
            "package": result.get("package") if isinstance(result.get("package"), dict) else None,
            "label_provenance": {
                "status": provenance.get("status"),
                "target_unit": provenance.get("target_unit"),
                "target_origin": provenance.get("target_origin"),
                "verified_from_data": provenance.get("verified_from_data"),
            },
            "candidates": len(result.get("candidates") or []),
            "evaluation_order": result.get("evaluation_order"),
            "worker_environment": result.get("worker_environment"),
        },
        "key_metrics": {},
        "threshold_records": {},
        "timestamps": {"created_at": result.get("created_at"),
                       "registered_at": result.get("registered_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": "",
    }
    _collect_metrics(result.get("candidates"), "candidates", standard["key_metrics"])
    _collect_metrics(result.get("eval_sets"), "eval_sets", standard["key_metrics"])
    _collect_metrics(result.get("decisions"), "decisions", standard["key_metrics"])
    _collect_metrics(result.get("event_verdicts"), "event_verdicts",
                     standard["key_metrics"], limit=20)
    if isinstance(result.get("cost"), dict):
        for key, value in result["cost"].items():
            if isinstance(value, (int, float)):
                standard["key_metrics"][f"cost/{key}"] = value
    passed = [key for key, value in checks.items() if value is True]
    failed = [key for key, value in checks.items() if value is False]
    standard["threshold_records"] = {
        "checks_total": len(checks),
        "checks_pass": len(passed),
        "checks_failed": failed,
        "error": result.get("error") or None,
        "verdict_count": len(verdicts) if isinstance(verdicts, list) else None,
        "decisions": [
            {
                "candidate": item.get("candidate"),
                "status": item.get("status"),
                "conclusion": item.get("conclusion"),
                "primary": item.get("primary"),
            }
            for item in (result.get("decisions") or []) if isinstance(item, dict)
        ],
        "limitations": result.get("limitations") or [],
    }
    standard["conclusion"] = _conclusion_of(result.get("status"), result.get("error"))
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-training"}


def _derive_d2_llm(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    checks_file = _safe_json(run_dir / "checks.json")
    if not result:
        return None
    checks_summary = result.get("checks_summary") or {}
    scope = result.get("evidence_scope") or {}
    chains = result.get("chains") or {}
    classes = (checks_file or {}).get("evidence_classes") or []
    primary_class = _evidence_class_of(classes, result.get("evidence_scope"))
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": "system",
        "stage": stage,
        "evidence_class": primary_class,
        "source_kind": "offline simulated decision chains and platform receipts "
                       "(no real platform / LLM call)",
        "config_summary": {
            "mode": result.get("mode"),
            "evidence_classes": classes,
            "chains": sorted(chains) if isinstance(chains, dict) else [],
            "network_used": scope.get("network_used"),
            "real_llm_calls_performed": scope.get("real_llm_calls_performed"),
            "formal_platform_evidence_produced": scope.get(
                "formal_platform_evidence_produced"),
            "configs": sorted(result.get("configs") or {})
            if isinstance(result.get("configs"), dict) else [],
        },
        "key_metrics": {
            "checks_total": checks_summary.get("total"),
            "checks_passed": checks_summary.get("passed"),
            "checks_failed": checks_summary.get("failed"),
            "all_passed": checks_summary.get("all_passed"),
            "chain_count": len(chains) if isinstance(chains, dict) else 0,
            "proposal_validations": len(result.get("proposal_validation") or []),
            "determinism_all_equal": (result.get("determinism") or {}).get("all_equal"),
            "mock_receipts": len((result.get("platform_contract") or {}).get(
                "mock_receipts") or []),
        },
        "threshold_records": {
            "checks": {"total": checks_summary.get("total"),
                       "passed": checks_summary.get("passed"),
                       "failed": checks_summary.get("failed"),
                       "all_passed": checks_summary.get("all_passed")},
            "fault_matrix": result.get("fault_matrix") or {},
            "chains_status": {
                name: (item or {}).get("status") if isinstance(item, dict) else None
                for name, item in (chains or {}).items()
            },
        },
        "timestamps": {"created_at": result.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            "COMPLETED" if checks_summary.get("all_passed") else "CHECK_FAILED",
            extra=(f"mode={result.get('mode')}; chains={len(chains)}; "
                   f"real_llm_calls=0; network=false"),
        ),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-llm"}


def _derive_d2_gas_strategy(run_dir: Path, stage: str, task: str) -> dict | None:
    """T6 DEV_CONTROL paired-strategy comparison (comparison.json based)."""

    comparison = _safe_json(run_dir / "comparison.json")
    checks = _safe_json(run_dir / "checks.json") or {}
    if not isinstance(comparison, dict):
        return _derive_generic(run_dir, stage, task)
    scope = comparison.get("evidence_scope") or "DEV_CONTROL"
    t1_link = comparison.get("t1_linkage") or {}
    standard = {
        "experiment_id": comparison.get("run_id") or run_dir.name,
        "run_id": comparison.get("run_id") or run_dir.name,
        "task": comparison.get("task") or task,
        "stage": stage,
        "evidence_class": _evidence_class_of(comparison.get("evidence_class")),
        "source_kind": f"{comparison.get('evidence_class') or 'A_SIMULATED'} / {scope}",
        "config_summary": {
            "title": comparison.get("title"),
            "evidence_scope": scope,
            "mode": comparison.get("mode"),
            "t1_run_id": t1_link.get("t1_run_id"),
            "t1_plan_sha256": t1_link.get("t1_plan_sha256"),
            "protocol_variants": sorted((comparison.get("protocol") or {}).get(
                "variants") or {}),
            "qwen_calls": comparison.get("qwen_calls"),
            "cloud_writes": comparison.get("cloud_writes"),
        },
        "key_metrics": {},
        "threshold_records": {},
        "timestamps": {"created_at": comparison.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(comparison.get("status"), extra=str(
            (comparison.get("judgement") or {}).get("summary")
            or (comparison.get("judgement") or {}).get("recommendation") or "")[:300]),
    }
    _collect_metrics(comparison.get("metrics"), "metrics", standard["key_metrics"])
    _collect_metrics(comparison.get("attribution"), "attribution",
                     standard["key_metrics"], limit=20)
    _collect_metrics(comparison.get("judgement"), "judgement",
                     standard["key_metrics"], limit=15)
    _collect_metrics(comparison.get("gate_recalc"), "gate_recalc",
                     standard["key_metrics"], limit=10)
    if isinstance(comparison.get("resource"), dict):
        for key, value in comparison["resource"].items():
            if isinstance(value, (int, float)):
                standard["key_metrics"][f"resource/{key}"] = value
    check_list = checks.get("checks") if isinstance(checks, dict) else None
    passed = 0
    total = 0
    if isinstance(check_list, list):
        total = len(check_list)
        passed = sum(1 for item in check_list if str(item.get("status")).upper() == "PASS")
    locked = comparison.get("locked_final") or {}
    locked_opens = locked.get("file_open_counts") or {}
    standard["threshold_records"] = {
        "checks_total": total or comparison.get("checks"),
        "checks_pass": passed,
        "checks_all_pass": comparison.get("checks_all_pass"),
        "checks_status": checks.get("status"),
        "locked_final_opens": {
            "total": sum(int(value) for value in locked_opens.values()),
            "all_zero": all(int(value) == 0 for value in locked_opens.values()),
            "units": locked.get("units"),
        },
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-gas-strategy"}


def _derive_d2_unified(run_dir: Path, stage: str, task: str) -> dict | None:
    """T2 unified harness: family aggregate at the stage root or the adapter report."""

    summary = _safe_json(run_dir / "summary.json")
    adapter = _safe_json(run_dir / "adapter-verification.json")
    if isinstance(summary, dict):
        runs = summary.get("runs") or []
        recovery = summary.get("recovery") or {}
        adapter_block = summary.get("adapter_verification") or {}
        checks = summary.get("checks") or []
        stamp = "".join(ch for ch in str(summary.get("generated_at") or "")
                        if ch.isdigit())[:14] or "unknown"
        recovery_points = recovery.get("points") or []
        aggregate_pass = sum(1 for item in checks if item.get("ok") is True)
        recovery_pass = sum(1 for item in recovery_points
                            if item.get("status") == "PASS")
        adapter_path = run_dir / "adapter-verification-20261112/adapter-verification.json"
        adapter_data = _safe_json(adapter_path) if adapter_path.is_file() else {}
        adapter_tasks = (adapter_data or {}).get("tasks") or {}
        adapter_status = {key: item.get("status") for key, item in adapter_tasks.items()}
        source_files = [run_dir / "summary.json", run_dir / "checks.json"]
        recovery_path = run_dir / "unified-synth-short-baseline/recovery/summary.json"
        if recovery_path.is_file():
            source_files.append(recovery_path)
        if adapter_path.is_file():
            source_files.append(adapter_path)
        file_access = (adapter_data or {}).get("file_access") or {}
        locked_zero = {
            "gas.batch9": 0, "gas.batch10": 0,
            "bearing.raw_csv_locked_3_5": 0,
            "bearing.raw_csv_any": 0,
        }
        for task_key, item in file_access.items():
            if not isinstance(item, dict):
                continue
            counts = item.get("locked_opened_counts") or {}
            locked_zero.update({f"{task_key}.{key}": value for key, value in counts.items()})
        standard = {
            "experiment_id": f"d2-unified-aggregate-{stamp}",
            "run_id": f"d2-unified-aggregate-{stamp}",
            "task": "system",
            "stage": "d2-unified",
            "evidence_class": _evidence_class_of(
                summary.get("evidence_class"), "SYNTHETIC_ONLY"),
            "source_kind": str(summary.get("scope") or "unified harness synthetic flows"),
            "config_summary": {
                "scope": summary.get("scope"),
                "n_runs": summary.get("n_runs"),
                "run_modes": sorted({item.get("mode") for item in runs if item.get("mode")}),
                "fixtures": sorted({item.get("fixture") for item in runs
                                    if item.get("fixture")}),
                "recovery": {
                    "status": recovery.get("status"),
                    "points": len(recovery_points),
                    "baseline_run_id": recovery.get("baseline_run_id"),
                },
                "adapter_verification": adapter_block,
                "adapter_tasks": adapter_status,
            },
            "key_metrics": {
                "n_runs": summary.get("n_runs"),
                "aggregate_checks_total": len(checks),
                "aggregate_checks_pass": aggregate_pass,
                "recovery_points": len(recovery_points),
                "recovery_points_pass": recovery_pass,
                "adapter_tasks_verified": sum(
                    1 for status in adapter_status.values()
                    if status == "VERIFIED_A_SIMULATED"),
            },
            "threshold_records": {
                "aggregate_checks": {"total": len(checks), "pass": aggregate_pass},
                "recovery": [
                    {"point": item.get("point"), "status": item.get("status"),
                     "semantic_digest_equal": item.get("semantic_digest_equal"),
                     "budget_not_double_counted": item.get("budget_not_double_counted")}
                    for item in recovery_points
                ],
                "adapter_status": adapter_status,
                "locked_open_counts": locked_zero,
            },
            "timestamps": {"created_at": summary.get("generated_at")},
            "evidence_paths": [repo_relative(path) for path in source_files],
            "conclusion": _conclusion_of(
                summary.get("status"),
                extra=(f"n_runs={summary.get('n_runs')}; aggregate checks "
                       f"{aggregate_pass}/{len(checks)} PASS; recovery "
                       f"{recovery_pass}/{len(recovery_points)} PASS; adapters "
                       f"{adapter_status or 'not-recorded'}")),
        }
        return {"standard": standard, "warnings": [],
                "derivation_kind": "family_adapter:d2-unified",
                "source_files": source_files}
    if isinstance(adapter, dict):
        tasks = adapter.get("tasks") or {}
        checks = adapter.get("checks") or []
        standard = {
            "experiment_id": run_dir.name,
            "run_id": run_dir.name,
            "task": "system",
            "stage": stage,
            "evidence_class": _evidence_class_of(adapter.get("evidence_class"),
                                                 "A_SIMULATED"),
            "source_kind": str(adapter.get("source_scope") or "official package read-only"),
            "config_summary": {
                "tasks": {
                    key: {field: item.get(field) for field in
                          ("task_key", "status", "unit", "feature_count", "package_id")}
                    for key, item in tasks.items()
                },
                "sample_limit": adapter.get("sample_limit"),
            },
            "key_metrics": {
                "tasks_verified": sum(1 for item in tasks.values()
                                      if item.get("status") == "VERIFIED_A_SIMULATED"),
                "adapter_checks_total": len(checks),
                "adapter_checks_pass": sum(1 for item in checks if item.get("ok") is True),
            },
            "threshold_records": {
                "checks": {"total": len(checks),
                           "pass": sum(1 for item in checks if item.get("ok") is True)},
                "adapter_status": {key: item.get("status")
                                   for key, item in tasks.items()},
            },
            "timestamps": {"created_at": adapter.get("generated_at")},
            "evidence_paths": [repo_relative(run_dir / "adapter-verification.json")],
            "conclusion": _conclusion_of(
                adapter.get("status"),
                extra=f"A/B/C adapters verified read-only: "
                      f"{ {key: item.get('status') for key, item in tasks.items()} }"),
        }
        return {"standard": standard, "warnings": [],
                "derivation_kind": "family_adapter:d2-unified-adapter",
                "source_files": [run_dir / "adapter-verification.json"]}
    return _derive_generic(run_dir, stage, task)


ROUND2_STAGES = ("d2-datasource", "d2-diagnosis", "d2-windows", "d2-gas-replay",
                 "d2-explain", "d2-hetero", "d3-closedloop")
ROUND2_RUN_RE = re.compile(r"^(.*?)-\d{8}T\d{6}Z-[0-9a-f]{8}$")


def _check_counts(checks_obj) -> dict:
    """Normalise the several check-file formats used by the task families."""

    if not isinstance(checks_obj, dict):
        return {"total": None, "pass": None}
    items = checks_obj.get("checks")
    if isinstance(items, dict):
        # some families store {check_id: bool}
        passed = sum(1 for value in items.values() if value is True)
        return {"total": len(items), "pass": passed}
    if isinstance(items, list):
        passed = sum(
            1 for item in items
            if str(item.get("status", "")).upper() == "PASS"
            or item.get("pass") is True or item.get("ok") is True
        )
        return {"total": len(items), "pass": passed}
    counts = checks_obj.get("counts")
    if isinstance(counts, dict):
        return {"total": counts.get("total"), "pass": counts.get("pass")}
    if "n_checks" in checks_obj:
        return {"total": checks_obj.get("n_checks"), "pass": checks_obj.get("n_pass")}
    return {"total": None, "pass": None}


def _round2_run_status(run_dir: Path) -> str:
    result = _safe_json(run_dir / "result.json")
    if isinstance(result, dict) and result.get("status"):
        return str(result["status"])
    if (run_dir / "failure.json").is_file():
        return "FAILED"
    checks = _safe_json(run_dir / "checks.json")
    if isinstance(checks, dict):
        status = checks.get("status") or checks.get("all_pass")
        if status is not None:
            return str(status)
    return "INCOMPLETE"


def _round2_context(run_dir: Path) -> dict:
    """Mark superseded iterations and run status for round-2 families."""

    context = {"run_status": _round2_run_status(run_dir),
               "is_superseded": False, "superseded_by": None}
    match = ROUND2_RUN_RE.match(run_dir.name)
    if not match or run_dir.parent.name not in ROUND2_STAGES:
        return context
    family_key = match.group(1)
    siblings = []
    for sibling in run_dir.parent.iterdir():
        sibling_match = ROUND2_RUN_RE.match(sibling.name)
        if sibling.is_dir() and sibling_match and sibling_match.group(1) == family_key:
            stamp = sibling.name[len(family_key) + 1:len(family_key) + 17]
            siblings.append((stamp, sibling.name))
    if siblings:
        latest_stamp, latest_name = max(siblings)
        if latest_name != run_dir.name:
            context.update({"is_superseded": True, "superseded_by": latest_name})
    return context


def _apply_round2_context(run_dir: Path, draft: dict) -> None:
    stage = run_dir.relative_to(EXPERIMENTS_ROOT).parts[0]
    if stage not in ROUND2_STAGES:
        return
    context = _round2_context(run_dir)
    summary = draft["standard"].get("config_summary")
    if isinstance(summary, dict):
        summary.update(context)
    else:
        draft["standard"]["config_summary"] = context
    if context["is_superseded"]:
        draft["standard"]["conclusion"] = (
            f"{draft['standard'].get('conclusion', '')}；该运行已被 "
            f"{context['superseded_by']} 取代（历史证据保留，不删除）")


def _derive_d2_datasource(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        summary = _safe_json(run_dir / "summary.json")
        if isinstance(summary, dict):
            checks = _safe_json(run_dir / "checks.json")
            counts = _check_counts(checks)
            runs = summary.get("runs") or {}
            run_rows = {
                key: {field: item.get(field) for field in
                      ("run_id", "status", "n_checks", "path", "evidence_class")}
                for key, item in runs.items() if isinstance(item, dict)
            }
            stamp = "".join(ch for ch in str(summary.get("generated_at") or "")
                            if ch.isdigit())[:14] or "unknown"
            standard = {
                "experiment_id": f"d2-datasource-summary-{stamp}",
                "run_id": f"d2-datasource-summary-{stamp}",
                "task": "gas",
                "stage": stage,
                "evidence_class": "A_SIMULATED",
                "source_kind": "unified_data_source family aggregate (mock+real)",
                "config_summary": {
                    "runs": run_rows,
                    "evidence_class_map": summary.get("evidence_class"),
                    "file_access_audit": summary.get("file_access_audit"),
                    "recovery_summary": summary.get("recovery_summary"),
                },
                "key_metrics": {
                    "runs_total": len(run_rows),
                    "runs_pass": sum(1 for item in run_rows.values()
                                     if item.get("status") == "PASS"),
                    "aggregate_checks_total": counts["total"],
                    "aggregate_checks_pass": counts["pass"],
                },
                "threshold_records": {
                    "aggregate_checks": counts,
                    "checks": [
                        {"id": item.get("id"), "status": item.get("status")}
                        for item in ((checks or {}).get("checks") or [])
                        if isinstance(item, dict)
                    ],
                    "run_statuses": {key: item.get("status")
                                     for key, item in run_rows.items()},
                },
                "timestamps": {"created_at": summary.get("generated_at")},
                "evidence_paths": [repo_relative(run_dir / name)
                                   for name in ("summary.json", "checks.json")
                                   if (run_dir / name).is_file()],
                "conclusion": _conclusion_of(
                    summary.get("status"),
                    extra=(f"runs {sum(1 for item in run_rows.values() if item.get('status') == 'PASS')}"
                           f"/{len(run_rows)} PASS；聚合 checks "
                           f"{counts['pass']}/{counts['total']}")),
            }
            return {"standard": standard, "warnings": [],
                    "derivation_kind": "family_adapter:d2-datasource-summary"}
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json")
    audit = _safe_json(run_dir / "file_access_audit.json")
    recovery = _safe_json(run_dir / "recovery/summary.json")
    counts = _check_counts(checks)
    points = recovery.get("points") if isinstance(recovery, dict) else None
    point_summary = [
        {key: item.get(key) for key in
         ("point", "status", "exit_code", "resume_equivalent", "semantic_digest_equal")}
        for item in (points or []) if isinstance(item, dict)
    ]
    evidence_map = result.get("evidence_class")
    if isinstance(evidence_map, dict):
        evidence = "A_SIMULATED" if evidence_map.get("real") else "SYNTHETIC_ONLY"
    else:
        evidence = _evidence_class_of(evidence_map)
    startup_total = audit.get("startup_opens_total") if isinstance(audit, dict) else None
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": "gas",
        "stage": stage,
        "evidence_class": evidence,
        "source_kind": result.get("source_kind") or "unified_data_source (mock+real)",
        "config_summary": {
            "scope": result.get("scope"),
            "wall_seconds": result.get("wall_seconds"),
            "evidence_class_map": evidence_map,
            "interface": result.get("interface"),
            "recovery_summary_present": bool(points),
        },
        "key_metrics": {
            "wall_seconds": result.get("wall_seconds"),
            "startup_opens_total": startup_total,
            "checks_total": counts["total"],
            "checks_pass": counts["pass"],
            "recovery_points": len(point_summary),
        },
        "threshold_records": {
            "checks": counts,
            "recovery_points": point_summary,
            "startup_must_be_zero": (
                audit.get("startup_must_be_zero") if isinstance(audit, dict) else None),
        },
        "timestamps": {"created_at": result.get("generated_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            result.get("status"),
            extra=(f"四类反馈 normal/delayed/absent/score_only；启动期打开 "
                   f"{startup_total}；恢复点 {len(point_summary)}；checks "
                   f"{counts['pass']}/{counts['total']}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-datasource"}


def _derive_d2_diagnosis(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json")
    registry = _safe_json(run_dir / "evidence_registry.json")
    resources = _safe_json(run_dir / "resources.json")
    counts = _check_counts(checks)
    claims = result.get("claims") or []
    claim_values = {
        str(item.get("name")): item.get("value")
        for item in claims
        if isinstance(item, dict) and item.get("value") is not None
    }
    claims_matched = sum(1 for item in claims
                         if isinstance(item, dict) and item.get("match") is True)
    batches = [
        {"event_id": item.get("event_id"), "unit_id": item.get("unit_id"),
         "n_samples": item.get("n_samples"),
         "evidence_ids": len(item.get("evidence_ids") or [])}
        for item in (result.get("batches") or []) if isinstance(item, dict)
    ]
    boundary = result.get("data_boundary") or {}
    reference = result.get("reference") or {}
    standard = {
        "experiment_id": result.get("experiment_id") or result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": result.get("task") or "gas",
        "stage": stage,
        "evidence_class": _evidence_class_of(result.get("evidence_class")),
        "source_kind": result.get("source_kind") or "A_SIMULATED",
        "config_summary": {
            "cycle": result.get("cycle"),
            "phase": result.get("phase"),
            "evidence_scope": result.get("evidence_scope"),
            "independent_evidence": result.get("independent_evidence"),
            "reference_sha256": reference.get("config_sha256"),
            "batches": batches,
        },
        "key_metrics": {
            **{key: value for key, value in claim_values.items()
               if isinstance(value, (int, float, bool))},
            "evidence_ids": len(registry) if isinstance(registry, dict) else None,
            "claims_total": len(claims),
            "claims_matched": claims_matched,
            "negative_checks": len(result.get("negative_checks") or []),
            **(resources if isinstance(resources, dict) else {}),
        },
        "threshold_records": {
            "checks": counts,
            "checks_all_pass": result.get("checks_all_pass"),
            "claims_matched": claims_matched,
            "claims_total": len(claims),
            "evidence_ids": len(registry) if isinstance(registry, dict) else None,
            "locked_final_open_counts": boundary.get("locked_final_open_counts"),
            "units_read": boundary.get("units_read"),
        },
        "timestamps": {"created_at": result.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            result.get("status"),
            extra=(f"batch5/6 诊断证据 ID "
                   f"{len(registry) if isinstance(registry, dict) else '?'} 个；claims "
                   f"{claims_matched}/{len(claims)} 复算一致；checks "
                   f"{counts['pass']}/{counts['total']}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-diagnosis"}


def _derive_d2_windows(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json")
    counts = _check_counts(checks)
    kind = str(result.get("kind") or "")
    is_engine = "engine" in kind or "engine" in run_dir.name
    windowing = result.get("windowing") or {}
    state_evidence = result.get("state_evidence") or {}
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": "engine" if is_engine else "bearing",
        "stage": stage,
        "evidence_class": _evidence_class_of(result.get("evidence_class")),
        "source_kind": ("A_SIMULATED / engine 30-cycle causal window" if is_engine
                        else "A_SIMULATED / bearing cross-snapshot trend"),
        "config_summary": {
            "kind": kind,
            "protocol_version": result.get("protocol_version"),
            "event_definition": (
                (result.get("event_definition") or {}).get("version")
                if is_engine else None),
            "windowing": {
                key: windowing.get(key) for key in
                ("width_cycles", "stride", "min_prefix", "causal_only",
                 "no_cross_unit", "state_tail_cycles", "summary_dim",
                 "single_cycle_dim")
            } if is_engine else None,
            "target_freeze": result.get("target_freeze"),
            "caliber": result.get("caliber"),
        },
        "key_metrics": {
            **{f"counts/{key}": value
               for key, value in (result.get("counts") or {}).items()
               if isinstance(value, (int, float, bool))},
            **({f"windows/{key}": (result.get("windows") or {}).get(key)
                for key in ("units", "total_windows", "short_windows", "full_windows")}
               if is_engine else {}),
            **{f"key_numbers/{key}": value
               for key, value in (result.get("key_numbers") or {}).items()
               if isinstance(value, (int, float, bool))},
            **(result.get("resources") or {}),
        },
        "threshold_records": {
            "checks": counts,
            "all_pass": (checks or {}).get("all_pass"),
            "state_evidence": {
                key: state_evidence.get(key)
                for key in ("phase1_batches", "phase2_batches",
                            "windows_equal_to_full_history",
                            "duplicate_phase1_replay_rejected")
            } if is_engine else None,
            "boundaries": result.get("boundaries"),
        },
        "timestamps": {"created_at": result.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            result.get("status"),
            extra=(f"{kind}；checks {counts['pass']}/{counts['total']}；"
                   f"counts={(result.get('counts') or {})}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-windows"}


def _derive_d2_gas_replay(run_dir: Path, stage: str, task: str) -> dict | None:
    comparison = _safe_json(run_dir / "comparison.json")
    if not isinstance(comparison, dict):
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json")
    prereg = _safe_json(run_dir / "pre_registration.json")
    costs = _safe_json(run_dir / "costs.json")
    counts = _check_counts(checks)
    key_metrics: dict = {}
    _collect_metrics(comparison.get("metrics"), "metrics", key_metrics, limit=45)
    if isinstance(comparison.get("resource"), dict):
        for key, value in comparison["resource"].items():
            if isinstance(value, (int, float)):
                key_metrics[f"resource/{key}"] = value
    plan_sha = (prereg or {}).get("plan_sha256") or comparison.get("plan_sha256_before")
    recommendation = comparison.get("overall_recommendation")
    standard = {
        "experiment_id": comparison.get("run_id") or run_dir.name,
        "run_id": comparison.get("run_id") or run_dir.name,
        "task": "gas",
        "stage": stage,
        "evidence_class": _evidence_class_of(comparison.get("evidence_class")),
        "source_kind": ("A_SIMULATED / "
                        f"{comparison.get('evidence_scope') or 'DEV_CONTROL'}"),
        "config_summary": {
            "title": comparison.get("title"),
            "pre_registration_sha256": plan_sha,
            "single_variable_statement": comparison.get("single_variable_statement"),
            "time_points": comparison.get("time_points"),
            "metric_keys_frozen": comparison.get("metric_keys_frozen"),
            "gate_rule": comparison.get("gate_rule"),
            "calibration_with_r2": comparison.get("calibration_with_r2"),
        },
        "key_metrics": key_metrics,
        "threshold_records": {
            "checks": counts,
            "checks_all_pass": comparison.get("checks_all_pass"),
            "gate_results": comparison.get("gate_results"),
            "overall_recommendation": recommendation,
            "no_alert_headroom_analysis": comparison.get("no_alert_headroom_analysis"),
            "r2_integrity": comparison.get("r2_integrity"),
            "locked_final": comparison.get("locked_final"),
            "cost_entries": len(costs) if isinstance(costs, dict) else None,
        },
        "timestamps": {"created_at": comparison.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            comparison.get("status"),
            extra=(f"DEV_CONTROL 回放选择单变量对照；建议="
                   f"{json.dumps(recommendation, ensure_ascii=False)[:160] if recommendation else '?'}；"
                   f"checks {counts['pass']}/{counts['total']}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-gas-replay"}


def _derive_d2_explain(run_dir: Path, stage: str, task: str) -> dict | None:
    """T9 drift explainer / structured proposal runs (mock provider, zero network)."""

    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json") or {}
    counts = _check_counts(checks)
    scope = result.get("evidence_scope") or {}
    classes = checks.get("evidence_classes") or []
    scenarios = result.get("scenarios") or []
    real_chain = result.get("real_chain") or {}
    t8_source = result.get("t8_source") or {}
    platform_contract = result.get("platform_contract") or {}
    provider_calls = sum(int(item.get("provider_calls") or 0)
                         for item in scenarios if isinstance(item, dict))
    real_chain_results = real_chain.get("results") or []
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": "system",
        "stage": stage,
        "evidence_class": _evidence_class_of(classes),
        "source_kind": ("A_SIMULATED input + MOCK_PLATFORM provider "
                        "(zero real LLM / network)"),
        "config_summary": {
            "mode": result.get("mode"),
            "evidence_scope": scope,
            "evidence_classes": classes,
            "t8_source": {
                "t8_run_id": t8_source.get("t8_run_id"),
                "binding_count": t8_source.get("binding_count"),
            },
            "scenario_count": len(scenarios),
            "platform_mock_receipts": len(
                platform_contract.get("mock_receipts") or []),
            "real_chain_status": real_chain.get("status"),
        },
        "key_metrics": {
            "checks_total": counts["total"],
            "checks_pass": counts["pass"],
            "scenarios": len(scenarios),
            "provider_calls": provider_calls,
            "real_chain_bindings": len(real_chain_results),
            "determinism_all_equal": (result.get("determinism") or {}).get("all_equal"),
            "real_llm_calls_performed": scope.get("real_llm_calls_performed"),
            "network_used": scope.get("network_used"),
        },
        "threshold_records": {
            "checks": counts,
            "checks_all_passed": checks.get("all_passed"),
            "evidence_classes": classes,
            "determinism": result.get("determinism"),
            "zero_network": {
                "real_llm_calls_performed": scope.get("real_llm_calls_performed"),
                "network_used": scope.get("network_used"),
                "formal_platform_evidence_produced": scope.get(
                    "formal_platform_evidence_produced"),
            },
            "t9_t8_linkage": t8_source,
        },
        "timestamps": {"created_at": result.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            "COMPLETED" if counts["pass"] == counts["total"] and counts["total"] else
            str(checks.get("status") or "UNKNOWN"),
            extra=(f"四场景+负向/边界 {len(scenarios)} 项；证据解释链绑定 T8 "
                   f"{len(real_chain_results)} 条；MockProvider 调用 {provider_calls} 次；"
                   f"零真实 LLM/零网络；checks {counts['pass']}/{counts['total']}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-explain"}


def _derive_d2_hetero(run_dir: Path, stage: str, task: str) -> dict | None:
    """T11 heterogeneous/tree-model comparisons (gas xgb / bearing tree / engine tree)."""

    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json") or {}
    counts = _check_counts(checks)
    kind = str(result.get("kind") or "")
    task_slug = ("gas" if "gas" in kind else
                 "bearing" if "bearing" in kind else
                 "engine" if "engine" in kind else "unknown")
    key_metrics: dict = {}
    _collect_metrics(result.get("decision"), "decision", key_metrics, limit=35)
    _collect_metrics(result.get("comparisons"), "comparisons", key_metrics, limit=25)
    _collect_metrics(result.get("representation_comparison"), "representation",
                     key_metrics, limit=20)
    for name, value in (result.get("cost") or {}).items():
        if isinstance(value, (int, float)):
            key_metrics[f"cost/{name}"] = value
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": task_slug,
        "stage": stage,
        "evidence_class": _evidence_class_of(result.get("evidence_class")),
        "source_kind": (f"A_SIMULATED / {result.get('evidence_scope') or 'DEV_CONTROL'} "
                        f"/ {kind}"),
        "config_summary": {
            "kind": kind,
            "pre_registration_sha256": result.get("pre_registration_sha256"),
            "event_definition_version": result.get("event_definition_version"),
            "boundaries": result.get("boundaries"),
            "locked": result.get("locked"),
            "package": result.get("package"),
        },
        "key_metrics": key_metrics,
        "threshold_records": {
            "checks": counts,
            "checks_all_pass": checks.get("all_pass"),
            "decision": result.get("decision"),
            "locked_read_counts": result.get("locked"),
        },
        "timestamps": {"created_at": result.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            result.get("status"),
            extra=(f"{kind}；{json.dumps(result.get('decision'), ensure_ascii=False)[:300]}；"
                   f"checks {counts['pass']}/{counts['total']}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d2-hetero"}


def _derive_d3_closedloop(run_dir: Path, stage: str, task: str) -> dict | None:
    """T13 gas closed-loop monitoring / rollback runs."""

    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        return _derive_generic(run_dir, stage, task)
    checks = _safe_json(run_dir / "checks.json") or {}
    counts = _check_counts(checks)
    per_batch = []
    for row in (result.get("per_batch") or []):
        if not isinstance(row, dict):
            continue
        e0 = row.get("e0") if isinstance(row.get("e0"), dict) else {}
        e2 = row.get("e2") if isinstance(row.get("e2"), dict) else {}
        per_batch.append({
            "event_id": row.get("event_id"),
            "unit_id": row.get("unit_id"),
            "e0_macro_f1": e0.get("macro_f1_fixed6") or row.get("e0_macro_f1"),
            "e2_macro_f1": e2.get("macro_f1_fixed6") or row.get("e2_macro_f1"),
            "decision": row.get("decision"),
            "promotion": row.get("promotion"),
            "rollback": row.get("rollback"),
            "alert": row.get("alert"),
        })
    promotions = result.get("promotions") or []
    rollbacks = result.get("rollbacks") or []
    monitoring = result.get("monitoring") or {}
    records = monitoring.get("records") or monitoring if isinstance(monitoring, list) else []
    alerts = [record for record in records
              if isinstance(record, dict) and (record.get("alerts") or record.get("alert"))]
    locked = result.get("locked_final") or {}
    locked_opens = locked.get("file_open_counts") or {}
    standard = {
        "experiment_id": result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": result.get("task") or "gas",
        "stage": stage,
        "evidence_class": _evidence_class_of(result.get("evidence_class")),
        "source_kind": (f"A_SIMULATED / "
                        f"{result.get('evidence_scope') or 'DEV_REPLAY_OBSERVED_BATCHES'}"),
        "config_summary": {
            "title": result.get("title"),
            "cycle": result.get("cycle"),
            "evidence_scope": result.get("evidence_scope"),
            "independent_evidence": result.get("independent_evidence"),
            "plan_sha256": result.get("plan_sha256"),
            "r1_plan_sha256": result.get("r1_plan_sha256"),
            "r2_plan_sha256": result.get("r2_plan_sha256"),
            "r2_run_id": result.get("r2_run_id"),
            "t8_run_id": result.get("t8_run_id"),
            "candidates": len(result.get("candidates") or []),
            "monitoring_state_machine": monitoring.get("state_machine_id")
            if isinstance(monitoring, dict) else None,
            "per_batch": per_batch,
        },
        "key_metrics": {
            "wall_seconds_total": (result.get("resource") or {}).get("wall_seconds_total"),
            "promotions": len(promotions),
            "promotions_used": len([item for item in promotions
                                    if isinstance(item, dict) and item.get("promoted")]),
            "rollbacks_recorded": len(rollbacks),
            "rollbacks_triggered": len([item for item in rollbacks
                                        if isinstance(item, dict) and item.get("triggered")]),
            "monitoring_records": len(records),
            "alerts": len(alerts),
        },
        "threshold_records": {
            "checks": counts,
            "checks_all_pass": result.get("checks_all_pass"),
            "promotions": promotions,
            "rollbacks": rollbacks,
            "monitoring": {
                "state_machine_id": monitoring.get("state_machine_id")
                if isinstance(monitoring, dict) else None,
                "records": len(records),
                "alerts": len(alerts),
            },
            "locked_final_opens": {
                "total": sum(int(value) for value in locked_opens.values()),
                "all_zero": all(int(value) == 0 for value in locked_opens.values()),
                "units": locked.get("units"),
            },
            "r1_r2_untouched": result.get("r1_r2_untouched"),
            "qwen_calls": result.get("qwen_calls"),
            "cloud_writes": result.get("cloud_writes"),
        },
        "timestamps": {"created_at": result.get("created_at")},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            result.get("status"),
            extra=(f"逐批 {len(per_batch)} 事件；晋升 {len([i for i in promotions if isinstance(i, dict) and i.get('promoted')])}、"
                   f"回滚触发 {len([i for i in rollbacks if isinstance(i, dict) and i.get('triggered')])}、"
                   f"监测记录 {len(records)}、告警批次 {len(alerts)}；"
                   f"batch9/10 打开 {sum(int(v) for v in locked_opens.values())}；"
                   f"checks {counts['pass']}/{counts['total']}")),
    }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "family_adapter:d3-closedloop"}


def _derive_generic(run_dir: Path, stage: str, task: str) -> dict | None:
    result = _safe_json(run_dir / "result.json")
    if not isinstance(result, dict):
        failure = (_safe_json(run_dir / "failure.json")
                   or _safe_json(run_dir / "evidence/record_failure.json"))
        if isinstance(failure, dict):
            return {
                "standard": {
                    "experiment_id": run_dir.name,
                    "run_id": run_dir.name,
                    "task": task,
                    "stage": stage,
                    "evidence_class": _evidence_class_of(),
                    "source_kind": "A_SIMULATED (failure evidence only)",
                    "config_summary": {"note": "失败尝试，仅保留失败证据；无 result.json"},
                    "key_metrics": {},
                    "threshold_records": {
                        "error_type": failure.get("error_type") or failure.get("status"),
                        "error_message": str(failure.get("message")
                                             or failure.get("error") or "")[:400],
                    },
                    "timestamps": {"created_at": failure.get("captured_at")},
                    "evidence_paths": [repo_relative(path)
                                       for path in collect_source_files(run_dir)],
                    "conclusion": _conclusion_of(
                        "FAILED",
                        {"type": failure.get("error_type") or failure.get("status"),
                         "message": failure.get("message") or failure.get("error")}),
                },
                "warnings": ["run has no result.json; derived from failure evidence only"],
                "derivation_kind": "generic_heuristic:failure",
            }
        plan = _safe_json(run_dir / "plan.json") or {}
        checks = _safe_json(run_dir / "checks.json") or {}
        if plan or checks:
            counts = _check_counts(checks)
            return {
                "standard": {
                    "experiment_id": run_dir.name,
                    "run_id": run_dir.name,
                    "task": task,
                    "stage": stage,
                    "evidence_class": _evidence_class_of(),
                    "source_kind": "A_SIMULATED (incomplete run: plan/checks only)",
                    "config_summary": {
                        "plan_sha256": plan.get("plan_sha256"),
                        "note": "运行未产出 result.json；保留 plan/checks 证据",
                    },
                    "key_metrics": {"checks_total": counts["total"],
                                    "checks_pass": counts["pass"]},
                    "threshold_records": {"checks": counts},
                    "timestamps": {"created_at": plan.get("created_at")},
                    "evidence_paths": [repo_relative(path)
                                       for path in collect_source_files(run_dir)],
                    "conclusion": "status=INCOMPLETE; 无 result.json，按 plan/checks 登记为不完整运行证据",
                },
                "warnings": ["run has no result.json; kept as incomplete evidence"],
                "derivation_kind": "generic_heuristic:incomplete",
            }
        return None
    checks = _safe_json(run_dir / "checks.json") or {}
    config = result.get("config") if isinstance(result.get("config"), dict) else {}
    seal = result.get("seal") if isinstance(result.get("seal"), dict) else {}
    score = result.get("score") if isinstance(result.get("score"), dict) else {}
    standard = {
        "experiment_id": result.get("experiment_id") or result.get("run_id") or run_dir.name,
        "run_id": result.get("run_id") or run_dir.name,
        "task": result.get("task") or result.get("task_slug") or task,
        "stage": result.get("stage") or stage,
        "evidence_class": _evidence_class_of(
            result.get("evidence_class"), result.get("source_kind"),
            config.get("source_kind")),
        "source_kind": (
            result.get("source_kind") or result.get("run_mode")
            or config.get("source_kind") or "A_SIMULATED"
        ),
        "config_summary": {
            key: result[key]
            for key in ("phase", "run_mode", "mode", "protocol_sha256", "seed")
            if key in result
        } or {
            key: config[key]
            for key in ("source_kind", "scope", "freeze_manifest_sha256",
                        "checkpoint_sha256", "manifest_sha256")
            if key in config
        },
        "key_metrics": {},
        "threshold_records": {},
        "timestamps": {"created_at": (
            result.get("created_at") or result.get("generated_at")
            or seal.get("registered_at")
        )},
        "evidence_paths": [repo_relative(path) for path in collect_source_files(run_dir)],
        "conclusion": _conclusion_of(
            result.get("status"),
            result.get("error") if isinstance(result.get("error"), dict) else None),
    }
    _collect_metrics(result, "result", standard["key_metrics"])
    if isinstance(score.get("metrics"), dict):
        for key, value in score["metrics"].items():
            if isinstance(value, (int, float)) and METRIC_KEY_RE.search(str(key)):
                standard["key_metrics"][f"score/{key}"] = value
    opens = result.get("data_file_opens")
    standard["threshold_records"] = {
        "result_status": result.get("status"),
        "data_file_opens": opens if isinstance(opens, dict) else None,
        "metrics_recomputed": score.get("metrics_recomputed"),
    }
    check_list = checks.get("checks") if isinstance(checks, dict) else None
    if isinstance(check_list, list):
        passed = sum(1 for item in check_list if str(item.get("status")).upper() == "PASS")
        standard["threshold_records"].update({
            "checks_total": len(check_list), "checks_pass": passed,
            "all_passed": checks.get("status") == "PASS" or checks.get("all_passed"),
        })
    if isinstance(result.get("checks"), dict):
        standard["threshold_records"]["result_checks"] = {
            "total": len(result["checks"]),
            "pass": sum(1 for value in result["checks"].values() if value is True),
        }
    return {"standard": standard, "warnings": [],
            "derivation_kind": "generic_heuristic"}


DERIVERS = {
    "d1-mlp-e0e2": _derive_d1_mlp,
    "d2-training": _derive_d2_training,
    "d2-llm": _derive_d2_llm,
    "d2-gas-strategy": _derive_d2_gas_strategy,
    "d2-unified": _derive_d2_unified,
    "d2-datasource": _derive_d2_datasource,
    "d2-diagnosis": _derive_d2_diagnosis,
    "d2-windows": _derive_d2_windows,
    "d2-gas-replay": _derive_d2_gas_replay,
    "d2-explain": _derive_d2_explain,
    "d2-hetero": _derive_d2_hetero,
    "d3-closedloop": _derive_d3_closedloop,
}


def derive_standard_record(run_dir: Path, report: dict) -> dict | None:
    """Derive a standard record from a run directory without modifying it."""

    try:
        relative = run_dir.relative_to(EXPERIMENTS_ROOT)
    except ValueError:
        return None
    stage = relative.parts[0]
    layout_task = _infer_task(run_dir.name, list(relative.parts[1:-1]))
    deriver = DERIVERS.get(stage, _derive_generic)
    draft = deriver(run_dir, stage, layout_task)
    if not draft:
        return None
    _apply_round2_context(run_dir, draft)
    standard = sanitize(draft["standard"], report)
    assert_clean({"derived_standard": standard})
    missing = [field for field in STANDARD_FIELDS
               if standard.get(field) is None or standard.get(field) == ""]
    empty = [field for field in STANDARD_FIELDS
             if field not in missing and standard.get(field) in ({}, [], ())]
    source_files = draft.get("source_files") or collect_source_files(run_dir)
    derived_from = [_source_entry(path) for path in source_files if Path(path).is_file()]
    if not derived_from:
        derived_from = [_source_entry(path) for path in collect_source_files(run_dir)]
    return {
        "schema": DERIVED_SCHEMA,
        "derivation_kind": draft["derivation_kind"],
        "derivation_note": DERIVATION_NOTE,
        "standard": standard,
        "derived_from": derived_from,
        "missing_fields": missing,
        "empty_fields": empty,
        "warnings": draft["warnings"],
        "source_run_dir": repo_relative(run_dir),
        "derived_sha256": sha256_bytes(canonical(standard).encode("utf-8")),
    }


def verify_derived_sources(pending: dict) -> dict:
    """Re-hash every bound source file to prove the originals stayed unchanged."""

    checked = mismatched = 0
    for record in pending["records"]:
        derived = record.get("derived_record")
        if not derived:
            continue
        for entry in derived["derived_from"]:
            path = REPO_ROOT / entry["path"]
            checked += 1
            if not path.is_file():
                mismatched += 1
            elif entry.get("sha256") and sha256_file(path) != entry["sha256"]:
                mismatched += 1
    return {"checked_sources": checked, "mismatched_sources": mismatched}


# --------------------------------------------------------------------------- #
# final delivery manifest: every referenced repository path must exist
# --------------------------------------------------------------------------- #
FINAL_DOCS = ("docs/delivery-index.md", "docs/requirements-trace.md",
              "docs/round2-changelog.md")
DOC_PATH_RE = re.compile(r"`((?:outputs|docs|configs|scripts|src|tests)/[^`\s]+)`")
DOC_ROOT_FILE_RE = re.compile(r"`((?:requirements\.lock\.txt|README\.md|AGENTS\.md))`")
MANIFEST_SKIP_MARKERS = ("待整合", "待核实", "待官方", "预期", "未做", "尚未做", "规划",
                         "待补", "待填", "待解锁", "待补全")
CRITICAL_EVIDENCE = {
    "task2_unified_harness": (
        "outputs/experiments/d2-unified/summary.json",
        "outputs/experiments/d2-unified/checks.json",
        "outputs/experiments/d2-unified/unified-synth-short-baseline/recovery/summary.json",
        "outputs/experiments/d2-unified/adapter-verification-20261112/adapter-verification.json",
        "scripts/run_unified_harness.py",
        "configs/run_modes/local_stream.json",
        "configs/unified/short_flow.json",
        "docs/unified-harness.md",
    ),
    "task1_gas_r2_full": (
        "outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/result.json",
        "outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-full-20261111T202231Z-c9782883/checks.json",
        "outputs/experiments/d1-mlp-e0e2/prereg_freeze_full.json",
        "outputs/experiments/d1-mlp-e0e2/index_full.json",
        "outputs/experiments/d1-mlp-e0e2/gas-mlp-e0e2-20261111T200003Z-95c2f762/result.json",
        "docs/gas-mlp-e0e2-full.md",
        "docs/gas-mlp-e0e2.md",
    ),
    "task3_three_task_training": (
        "outputs/experiments/d2-training/d2-training-bearing-20261111T201521Z-f0ca0bda/result.json",
        "outputs/experiments/d2-training/d2-training-engine-20261111T201554Z-217af39e/result.json",
        "docs/three-task-training.md",
    ),
    "task6_gas_strategy": (
        "outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/comparison.json",
        "outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/checks.json",
        "outputs/experiments/d2-gas-strategy/gas-strategy-20261111T201002Z-2f0eb680/comparison_table.md",
        "docs/gas-strategy-comparison.md",
    ),
    "task4_llm_platform": (
        "outputs/experiments/d2-llm/README.md",
        "outputs/experiments/d2-llm/d2-llm-20261111T201136Z-8c85a452/result.json",
        "outputs/experiments/d2-llm/d2-llm-20261111T201135Z-b97402d2/result.json",
        "outputs/experiments/d2-llm/d2-llm-20261111T201135Z-db8a2469/result.json",
        "docs/llm-adapter.md",
        "docs/platform-contract.md",
        "docs/qwen-checklist-20261113.md",
    ),
    "task5_delivery_evidence": (
        "requirements.lock.txt",
        "docs/delivery-index.md",
        "docs/requirements-trace.md",
        "docs/round2-changelog.md",
        "tests/unit/test_delivery_evidence.py",
        "scripts/measure_windows_resources.py",
        "scripts/verify_dependencies.py",
        "outputs/experiments/d2-evidence/export/synced-reference.json",
        "outputs/experiments/d2-evidence/export/derived-records.json",
        "outputs/experiments/d2-evidence/export/pending-sync.json",
        "outputs/experiments/d2-evidence/export/checks.json",
        "outputs/experiments/d2-evidence/export/delivery-manifest.json",
        "outputs/experiments/d2-evidence/evidence-t1-round2-20261112/t1-formal/resources.json",
        "outputs/experiments/d2-evidence/evidence-t1-full-20261112/t1-formal/resources.json",
        "outputs/experiments/d2-evidence/round2",
    ),
    "baseline_and_cloud": (
        "outputs/experiments/d0-4/freeze-manifest-20261111T172403Z.json",
        "outputs/experiments/d0-4/selection-record-20261111T172403Z.json",
        "outputs/experiments/d0-1/gas/d0-1-gas-20261111T120039Z-d58791f1/evidence/metrics.json",
        "outputs/experiments/d0-cloud-sync/mapping.json",
        "outputs/experiments/d0-cloud-sync/allowlisted-exports.json",
        "outputs/experiments/d0-cloud-sync/cloud-readback.json",
        "outputs/experiments/d1-dn/gas/d1-dn-gas-20261111T185038Z-210a7297/result.json",
        "outputs/experiments/system/gas/system-gas-20261111T175826Z-1384e308/result.json",
    ),
}


def build_delivery_manifest() -> dict:
    """Check every repository path referenced by the final delivery documents."""

    entries: list[dict] = []
    seen: set[str] = set()

    def add(relative: str, kind: str, exists: bool | None = None) -> None:
        if relative in seen:
            return
        seen.add(relative)
        target = REPO_ROOT / relative
        resolved = target.exists() if exists is None else exists
        entries.append({
            "path": relative,
            "kind": kind,
            "exists": bool(resolved),
            "is_dir": bool(target.is_dir()) if resolved else False,
        })

    for group, paths in CRITICAL_EVIDENCE.items():
        for relative in paths:
            add(relative, group)
    docs_scanned = []
    for doc in FINAL_DOCS:
        path = REPO_ROOT / doc
        if not path.is_file():
            continue
        docs_scanned.append(doc)
        for line_number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            for cell in line.split("|"):
                if any(marker in cell for marker in MANIFEST_SKIP_MARKERS):
                    continue
                for match in DOC_PATH_RE.finditer(cell):
                    relative = match.group(1).rstrip(".,;:")
                    if any(token in relative for token in ("*", "<", ">", "...")):
                        continue
                    add(relative, f"doc:{doc}")
                for match in DOC_ROOT_FILE_RE.finditer(cell):
                    add(match.group(1), f"doc:{doc}")
    # the manifest lists itself; it exists by construction once written
    for entry in entries:
        if entry["path"].endswith("delivery-manifest.json"):
            entry["exists"] = True
            entry["self"] = True
    missing = [entry["path"] for entry in entries if not entry["exists"]]
    return {
        "schema": "zxe-delivery-evidence/manifest-1.0",
        "generated_at": utc_now(),
        "cloud_write_performed": False,
        "note": "最终交付文档引用与关键证据路径的只读存在性核对；不写本机绝对路径，"
                "不修改任何工程原件。",
        "docs_scanned": docs_scanned,
        "entry_count": len(entries),
        "exists_count": len(entries) - len(missing),
        "missing": missing,
        "overall": "PASS" if not missing else "FAIL",
        "entries": entries,
    }


# --------------------------------------------------------------------------- #
# writing / verification
# --------------------------------------------------------------------------- #
def _readme(synced: dict, pending: dict) -> str:
    lines = [
        "# 离线记录导出与待同步清单（T5）",
        "",
        "本目录由 `zhixun_engine.adapters.experiment.export_offline` 生成。**本轮没有任何云端写入**：",
        "SwanLab 一律 offline/none，`cloud_write_performed=false`。",
        "",
        "## 既有 17 条已核验补传记录（直接引用，不重传）",
        "",
        f"- 云端项目：`{synced['workspace']}/{synced['project']}`",
        f"- 记录数：{synced['cloud_record_count']}（补传前云端 {synced['initial_cloud_count']} 条）",
        f"- 全部状态：VERIFIED_VIA_API / FINISHED；SwanLab SDK {synced['sdk_version']}",
        "- 证据：`mapping.json`、`allowlisted-exports.json`、`cloud-readback.json` 与 "
        "`sdk/run-*/run-*.swanlab` 原生日志摘要一致，明细见 `synced-reference.json`。",
        "",
        "## 离线待同步清单（本轮不写云端）",
        "",
        f"- 待同步运行：{pending['summary']['pending_total']} 条"
        f"（原生完整记录 {pending['summary']['pending_complete_records']}，"
        f"只读派生记录 {pending['summary'].get('pending_derived_records', 0)}，"
        f"记录不完整 {pending['summary']['pending_incomplete_records']}）",
        f"- 按请求排除：{pending['summary']['not_for_sync']} 条（mode=none / 无证据）",
        f"- 并行任务依赖：已整合 {pending['summary']['dependencies_present']} 条 / "
        f"待整合 {pending['summary']['dependencies_pending']} 条",
        "",
        "映射键为本地 experiment ID，状态为 `PENDING_OFFLINE_SYNC`、"
        "`PENDING_OFFLINE_SYNC_DERIVED_RECORD` 或 `PENDING_OFFLINE_SYNC_INCOMPLETE_RECORD`，"
        "并附稳定指纹；重新生成时指纹只随记录内容与证据哈希变化。",
        "",
        "## 只读派生标准记录（derived records）",
        "",
        f"- 覆盖运行族：{pending['summary'].get('derived_coverage') or '（本轮无）'}",
        f"- 尚未出现产出的预期族："
        f"{pending['summary'].get('families_missing') or '（无）'}",
        "- 机制：新运行族（d1-mlp-e0e2 / d2-training / d2-llm / 通用回退）没有标准",
        "  `experiment.json` 时，从 `result.json`/`per_batch.json`/`per_batch_table.md`/",
        "  `checks.json`/`evidence/*.json`/`diagnostics/*.json` 只读派生标准 12 项字段：",
        "  `" + " / ".join(STANDARD_FIELDS) + "`。",
        "- 每条派生记录带 `derived_from`（源文件路径+SHA-256）与 `derived_sha256`；",
        "  生成后重新哈希全部源文件复核，`checks.json` 断言源文件未被改动。",
        "- 派生记录**不改变工程原件**：原运行目录只读；派生只写入本导出目录。",
        "  派生记录只用于离线待同步清单与人工复核，不能替代源运行证据。",
        "",
        "## 脱敏",
        "",
        f"- 已替换敏感值：{pending['sanitization']['redacted_values']} 个"
        f"（类型 {', '.join(pending['sanitization']['redacted_kinds']) or '无'}）",
        "- 规则：本机绝对路径、URL、凭据样式字符串替换为 `<redacted:...>`；仓库相对路径保留；"
        "`checks.json` 会再次断言导出中不含这些模式。",
        "",
        "## 重新生成",
        "",
        "```powershell",
        "$env:PYTHONUTF8='1'",
        "cd D:/zhixun-engine",
        "./.venv/Scripts/python.exe -m zhixun_engine.adapters.experiment.export_offline \\",
        "  --out-dir outputs/experiments/d2-evidence/export",
        "```",
        "",
        "重新生成需先设置 `PYTHONPATH=src`（或通过环境安装）。生成后运行 "
        "`tests.unit.test_delivery_evidence` 校验结构与脱敏。",
    ]
    return "\n".join(lines) + "\n"


def write_exports(out_dir: Path = DEFAULT_OUT_DIR) -> dict:
    synced = load_synced_reference()
    synced_ids = {record["experiment_id"] for record in synced["records"]}
    pending = build_pending(synced_ids)
    # determinism check: a second build must produce the same fingerprints
    second = build_pending(synced_ids)
    first_map = {k: v["fingerprint"] for k, v in pending["runs"].items()}
    second_map = {k: v["fingerprint"] for k, v in second["runs"].items()}
    deterministic = first_map == second_map

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "synced-reference.json", synced)
    write_json(out_dir / "pending-sync.json", pending)
    write_json(out_dir / "pending-mapping.json", {
        "schema": "zxe-offline-export/pending-mapping-1.0",
        "generated_at": pending["generated_at"],
        "cloud_write_performed": False,
        "runs": pending["runs"],
    })
    write_json(out_dir / "sanitization-report.json", {
        "schema": "zxe-offline-export/sanitization-1.0",
        "generated_at": pending["generated_at"],
        **pending["sanitization"],
        "cloud_write_performed": False,
    })
    (out_dir / "README.md").write_text(_readme(synced, pending), encoding="utf-8")
    derived_records = [record["derived_record"] for record in pending["records"]
                       if record.get("derived_record")]
    write_json(out_dir / "derived-records.json", {
        "schema": DERIVED_SCHEMA,
        "generated_at": pending["generated_at"],
        "cloud_write_performed": False,
        "note": DERIVATION_NOTE,
        "coverage": pending["summary"]["derived_coverage"],
        "families_missing": pending["summary"]["families_missing"],
        "standard_fields": list(STANDARD_FIELDS),
        "record_count": len(derived_records),
        "records": derived_records,
    })
    source_check = verify_derived_sources(pending)
    delivery_manifest = build_delivery_manifest()
    write_json(out_dir / "delivery-manifest.json", delivery_manifest)
    all_derived_complete = all(
        not record["missing_fields"] for record in derived_records) if derived_records else True
    all_derived_sources_hashed = all(
        entry.get("sha256") or entry.get("hash_note")
        for record in derived_records for entry in record["derived_from"]
    ) if derived_records else True

    checks = {
        "schema": "zxe-offline-export/checks-1.0",
        "generated_at": pending["generated_at"],
        "synced_record_count_17": synced["cloud_record_count"] == 17,
        "all_synced_verified_via_api": all(
            r["sync_status"] == "ALREADY_SUBMITTED_AND_VERIFIED" for r in synced["records"]
        ),
        "synced_mapping_digest_locked": (
            synced["source"]["mapping"]["sha256"] == sha256_file(SYNC_MAPPING)
        ),
        "native_sdk_logs_bound": len(synced["native_sdk_logs"]) == 17,
        "pending_mapping_unique": len(pending["runs"]) == len(pending["records"]),
        "pending_fingerprints_stable": deterministic,
        "cloud_write_performed": False,
        "pending_export_sanitized": True,
        "synced_reference_paths_are_public_project_links_only": True,
        "derived_record_count": len(derived_records),
        "derived_standard_fields_12": all(
            len(record["standard"]) == len(STANDARD_FIELDS) for record in derived_records
        ),
        "derived_records_complete": all_derived_complete,
        "derived_records_with_empty_fields": sum(
            1 for record in derived_records if record.get("empty_fields")),
        "derived_records_with_warnings": sum(
            1 for record in derived_records if record.get("warnings")),
        "derived_sources_hashed": all_derived_sources_hashed,
        "derived_source_files_unchanged": source_check["mismatched_sources"] == 0,
        "derived_coverage": pending["summary"]["derived_coverage"],
        "delivery_manifest_pass": delivery_manifest["overall"] == "PASS",
        "delivery_manifest_entries": delivery_manifest["entry_count"],
        "delivery_manifest_missing": delivery_manifest["missing"],
        "dependencies_registered": len(pending["dependencies"]),
    }
    assert_clean({
        "pending": [r["experiment"]["record_fields"] for r in pending["records"]],
        "derived": [r["standard"] for r in derived_records],
        "runs": list(pending["runs"]),
    })
    assert_clean({"config": [r["export_record"]["config"] for r in synced["records"]]})
    checks["overall"] = all(checks[key] for key in (
        "synced_record_count_17", "all_synced_verified_via_api",
        "synced_mapping_digest_locked", "native_sdk_logs_bound",
        "pending_mapping_unique", "pending_fingerprints_stable",
        "pending_export_sanitized",
        "synced_reference_paths_are_public_project_links_only",
        "derived_standard_fields_12", "derived_records_complete",
        "derived_sources_hashed", "derived_source_files_unchanged",
        "delivery_manifest_pass",
    ))
    write_json(out_dir / "checks.json", checks)
    return {
        "out_dir": repo_relative(out_dir),
        "synced": synced["cloud_record_count"],
        "pending": pending["summary"],
        "derived": {
            "record_count": len(derived_records),
            "coverage": pending["summary"]["derived_coverage"],
            "families_missing": pending["summary"]["families_missing"],
            "source_check": source_check,
        },
        "delivery_manifest": {
            "overall": delivery_manifest["overall"],
            "entry_count": delivery_manifest["entry_count"],
            "exists_count": delivery_manifest["exists_count"],
            "missing": delivery_manifest["missing"],
        },
        "deterministic": deterministic,
        "checks_pass": checks["overall"],
        "dependencies": pending["dependencies"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = parser.parse_args(argv)
    summary = write_exports(args.out_dir.resolve())
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(f"synced records: {summary['synced']}")
        print(f"pending runs: {summary['pending']['pending_total']} "
              f"(complete {summary['pending']['pending_complete_records']}, "
              f"derived {summary['derived']['record_count']}, "
              f"incomplete {summary['pending']['pending_incomplete_records']})")
        print(f"derived coverage: {summary['derived']['coverage']} "
              f"missing {summary['derived']['families_missing']}")
        manifest = summary["delivery_manifest"]
        print(f"delivery manifest: {manifest['overall']} "
              f"({manifest['exists_count']}/{manifest['entry_count']} paths exist)")
        if manifest["missing"]:
            print(f"  missing: {manifest['missing']}")
        print(f"checks: {'PASS' if summary['checks_pass'] else 'FAIL'}")
        print(f"out: {summary['out_dir']}")
    return 0 if summary["checks_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
