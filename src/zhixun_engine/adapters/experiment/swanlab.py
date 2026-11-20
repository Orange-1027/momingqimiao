"""Separate active experiment recording from historical replay."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


REPO_ROOT = Path(__file__).resolve().parents[4]
SETTINGS_FILE = REPO_ROOT / "configs" / "m0" / "manifest.v1.json"
STAGES = {"d0-1", "d0-2", "d0-3", "d0-4", "d1-dn", "system"}
TASKS = {"gas", "bearing", "engine", "system"}
RECORD_FIELDS = (
    "dataset", "data_scope", "initial_checkpoint_sha256", "model_config",
    "training_config", "model_version", "seed", "validation_metrics", "runtime_seconds",
    "resources", "artifact_sha256", "conclusion",
)


def _settings():
    return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))["swanlab"]


def _utc_now():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def new_experiment(stage, task):
    if stage not in STAGES or task not in TASKS:
        raise ValueError("Unknown experiment stage or task")
    experiment_id = f"{stage}-{task}-{_utc_now()}-{uuid4().hex[:8]}"
    out_dir = REPO_ROOT / _settings()["new_output_root"] / stage / task / experiment_id
    out_dir.mkdir(parents=True, exist_ok=False)
    return experiment_id, out_dir


def historical_experiment_path(experiment_id):
    """Locate archived evidence for explicit read-only checks."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment_id):
        raise ValueError("Expected one historical experiment ID")
    root = os.environ.get("ZHIXUN_HISTORY_ROOT")
    if not root:
        raise ValueError("Set ZHIXUN_HISTORY_ROOT to the historical archive root")
    return Path(root) / "outputs" / "experiments" / experiment_id


def retire_historical_command():
    raise SystemExit("历史实验已冻结。请从归档读取原始记录；此入口已停止执行和写入。")


def ensure_historical_output(out_dir):
    """Keep explicit legacy replays out of the repository and archive."""
    target = out_dir.resolve()
    archive = os.environ.get("ZHIXUN_HISTORY_ROOT")
    if (target.is_relative_to(REPO_ROOT.resolve())
            or "历史实验归档" in target.parts
            or (archive and target.is_relative_to(Path(archive).resolve()))):
        raise ValueError("Historical replay requires an external scratch directory")


def log_new(experiment_id, out_dir, *, config, mode=None, **record):
    stage = out_dir.parent.parent.name
    task = out_dir.parent.name
    root = REPO_ROOT / _settings()["new_output_root"]
    expected = root / stage / task / experiment_id
    pattern = rf"{re.escape(stage)}-{re.escape(task)}-\d{{8}}T\d{{6}}Z-[0-9a-f]{{8}}"
    if (stage not in STAGES or task not in TASKS
            or not re.fullmatch(pattern, experiment_id)
            or out_dir.resolve() != expected.absolute()
            or not out_dir.is_dir()):
        raise ValueError("Active experiments must use their allocated stage/task path and ID")
    missing = set(RECORD_FIELDS).difference(config)
    if missing and stage != "system":
        raise ValueError("Missing experiment record fields: " + ", ".join(sorted(missing)))
    with (out_dir / "swanlab_mapping.json").open("x", encoding="utf-8") as handle:
        status = _record(experiment_id, out_dir, "new_project", mode, config=config, **record)
        json.dump(status, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    local_record = {field: config.get(field) for field in RECORD_FIELDS}
    local_record.update(experiment_id=experiment_id, stage=stage, task=task,
                        swanlab_run_id=status["swanlab_run_id"])
    with (out_dir / "experiment.json").open("x", encoding="utf-8") as handle:
        json.dump(local_record, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return status


def log_historical(experiment_id, out_dir, *, mode=None, **record):
    # Historical SDK logs may be created in a separate replay directory only.
    if any(experiment_id.startswith(stage + "-") for stage in STAGES):
        raise ValueError("Active experiment IDs cannot use historical logging")
    if mode != "none":
        ensure_historical_output(out_dir)
    return _record(experiment_id, out_dir, "historical_project", mode, **record)


def _record(experiment_id, out_dir, project_key, mode, *, tags, config,
            description, emit):
    settings = _settings()
    mode = settings["default_mode"] if mode in (None, "auto") else mode
    if mode not in {"online", "offline", "none"}:
        raise ValueError("Unknown SwanLab mode")
    workspace = settings["workspace"]
    project = settings[project_key]
    status = {
        "experiment_id": experiment_id, "workspace": workspace, "project": project,
        "requested_mode": mode, "mode": None, "sdk_version": None,
        "run_status": "SKIPPED_BY_REQUEST" if mode == "none" else "NOT_STARTED",
        "sync_status": "LOCAL_ONLY", "swanlab_run_id": None, "url": None,
        "tags": list(tags), "started_at": _utc_now(), "error": None,
    }
    if mode == "none":
        return status

    sdk_config = {**config, "workspace": workspace, "project": project,
                  "experiment_id": experiment_id}
    try:
        import swanlab
        status["sdk_version"] = getattr(swanlab, "__version__", None)
        run = swanlab.init(
            workspace=workspace, project=project, name=experiment_id,
            log_dir=str(out_dir / settings["new_swanlab_log_dir"]),
            config=sdk_config, tags=list(tags), description=description,
            group=config.get("group"), job_type=config.get("job_type"),
            mode=mode, on_online_error="raise", resume="never",
        )
        status["mode"] = mode
        status["swanlab_run_id"] = getattr(run, "id", None)
        try:
            emit(swanlab)
        finally:
            run.finish()
        if mode == "online" and status["swanlab_run_id"]:
            status["url"] = (
                f"https://swanlab.cn/@{workspace}/{project}/runs/{status['swanlab_run_id']}"
            )
        status["run_status"] = "COMPLETED"
        status["sync_status"] = ("CLOUD_SUBMITTED_UNVERIFIED" if mode == "online"
                                 else "LOCAL_SAVED_PENDING_SYNC")
    except Exception as exc:
        status["run_status"] = "INTERRUPTED" if status["swanlab_run_id"] else "FAILED"
        status["sync_status"] = "CLOUD_STATUS_UNVERIFIED" if mode == "online" else "LOCAL_ONLY"
        status["error"] = type(exc).__name__
    status["finished_at"] = _utc_now()
    return status
