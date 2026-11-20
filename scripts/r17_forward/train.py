"""Production training wrapper for the R17 forward evaluation.

Every candidate is produced by the production ``baselines.train.train_run`` with
the R17 frozen preset (A/C) or the legacy preset (B, and the R_legacy ablation).
The fit data is assembled from legally released labels only; the public
validation projection is passed through unchanged and is never used for fitting.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from common import (LEARNING_RATES, PRESETS, PUBLIC, RECIPE_ID, REPO, Timer,
                    checkpoint_sha256, validation_path, write_json)
from events import init_fit_rows, platform_rows, write_jsonl
from baselines.model import Model
from baselines.train import train_run
from round_decision import summary_metrics


def parent_model(checkpoint: Path) -> Model:
    return Model.load(checkpoint)


def fit_rows(task: str, executor, released_events: list) -> list:
    """init fit + all previously released events (strictly before the round)."""
    rows = list(init_fit_rows(executor, task))
    for event in released_events:
        rows.extend({"sample_id": sid, "features": feat, "label": label,
                     "event_id": event["event_id"]}
                    for sid, feat, label in zip(event["sample_ids"], event["features"],
                                                event["labels"]))
    return rows


def assemble_fit_jsonl(task: str, parent_path: Path, rows: list, path: Path) -> dict:
    model = parent_model(parent_path)
    classes = list(model.meta["classes"]) if model.meta.get("classes") else None
    payload = platform_rows(task, rows, list(model.meta["paths"]), classes)
    ids = [row["id"] for row in payload]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate fit sample ids for {task}")
    write_jsonl(path, payload)
    counts = {}
    if classes:
        for row in payload:
            counts[row["answer"]] = counts.get(row["answer"], 0) + 1
    return {"path": str(path), "rows": len(payload), "class_counts": counts or None,
            "id_sha256": __import__("hashlib").sha256(
                "\n".join(ids).encode("utf-8")).hexdigest(), "feature_paths": len(model.meta["paths"])}


def train_candidate(task: str, parent_path: Path, rows: list, output: Path,
                    preset: dict, *, recipe: bool = False, stage_id: str,
                    seed: int | None = None) -> dict:
    """Run one production continuation step and describe the candidate."""
    output = Path(output)
    if output.exists():
        raise ValueError(f"candidate output already exists: {output}")
    fit = assemble_fit_jsonl(task, parent_path, rows, output.parent / "fit.jsonl")
    options = {"epochs": preset["epochs"], "learning_rate": preset["learning_rate"]}
    if recipe:
        options = {"recipe_id": RECIPE_ID}
    if seed is not None:
        options["seed"] = seed
    timer = Timer()
    report = train_run(task, fit["path"], validation_path(task), output,
                       resume=str(parent_path), stage_id=stage_id, **options)
    resource = timer.stop()
    checkpoint = output / "checkpoint.npz"
    sha = checkpoint_sha256(checkpoint)
    model = parent_model(checkpoint)
    before = summary_metrics(report.get("validation_before") or {})
    after = summary_metrics(report.get("validation_after") or {})
    training_detail = {
        "fit": fit,
        "epochs": report.get("final_epochs", 0) - report.get("initial_epochs", 0),
        "initial_epochs": report.get("initial_epochs"),
        "final_epochs": report.get("final_epochs"),
        "learning_rate": report.get("learning_rate"),
        "batch_size": report.get("batch_size"),
        "initial_steps": report.get("initial_steps"),
        "final_steps": report.get("final_steps"),
        "seed": report.get("seed"),
        "validation_before": before,
        "validation_after": after,
        "report_sha256": __import__("hashlib").sha256(
            (output / "training.json").read_bytes()).hexdigest(),
        "history_sha256": __import__("hashlib").sha256(
            (output / "history.jsonl").read_bytes()).hexdigest(),
        "predict_calibration_present": bool(model.meta.get("predict_calibration")),
    }
    if recipe:
        training_detail["recipe"] = {
            "recipe_id": RECIPE_ID,
            "identity": (report.get("training_recipe") or {}).get("identity"),
            "fit_block": (report.get("training_recipe") or {}).get("fit"),
        }
    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": sha,
        "parent_checkpoint_sha256": checkpoint_sha256(parent_path),
        "training": training_detail,
        "resource": resource,
        "profile": task,
        "preset": {"id": preset["id"], "epochs": preset["epochs"],
                   "learning_rate": preset["learning_rate"],
                   "source": preset["source"], "recipe": recipe},
    }
