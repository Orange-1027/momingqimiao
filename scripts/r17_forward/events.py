"""R17 forward event streams: legal releases over the three A-package tasks.

Reuses the R15 executors and release procedure unchanged (seal -> predict ->
legal label release), and adds the R17 stream definition:

* A: the six legal gas development batches 3..8 (batch9/10 are the locked test
  batches and are never read by this workstream).
* B: the five R15 development bearings plus the three R15 historical-gate
  bearings promoted to sequential stream releases -> 8 legal events.
* C: the twelve R15 engine development segments (unchanged).

The data ceiling per task is reported in ``matrix.json``: the R17 stream is
100% of the legal releases available to this workstream.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from common import BASELINE, DATA, REPO, digest, read_json, write_json  # noqa: F401
from r15_executors import (BEARING_DEVICES, BearingDevelopmentSource,
                           GasExecutor, RegressionExecutor, extracted_facts)
from r15_multitask import release as r15_release
from r15_multitask import read_json as r15_read_json
from zhixun_engine.tasks.regression_stream_driver import build_inputs

CONFIG = REPO / "configs/experiments/r15_multitask.json"
R15_CONFIG = r15_read_json(CONFIG)

# B stream: R15 dev bearings keep their order; the three R15 historical-gate
# bearings become releases 6..8 so the strong rule also has domain-diverse data.
B_STREAM = list(BEARING_DEVICES) + ["Bearing1_3", "Bearing2_2", "Bearing2_3"]


class ExtendedBearingSource(BearingDevelopmentSource):
    """R15 B source with the 8 legal units exposed as one sequential stream."""

    def list_events_unmarked(self):
        rows = []
        for order, name in enumerate(B_STREAM, 1):
            rows.append(self.spec(name, order, "dev_stream"))
        return rows


class ExtendedBearingExecutor(RegressionExecutor):
    def __init__(self, task, settings, repo, baseline, raw, root, raw_hashes):
        super().__init__(task, settings, repo, baseline, raw, root, raw_hashes)
        # Replace the source while keeping the same facts/init payload.
        facts, _ = extracted_facts(repo, baseline, task)
        source = ExtendedBearingSource(facts, baseline_root=baseline, data_root=raw)
        self.source = source
        self.init = source.load_init_fit()["init_fit"]



def build_executor(task: str, work: Path):
    cfg = {**R15_CONFIG["tasks"][task],
           "max_candidate_wall_seconds": R15_CONFIG["max_candidate_wall_seconds"]}
    if task == "A":
        executor = GasExecutor(cfg, BASELINE, DATA, work)
    elif task == "B":
        executor = ExtendedBearingExecutor(
            task, cfg, REPO, BASELINE, DATA, work, R15_CONFIG["engine_train_sha256"])
    else:
        executor = RegressionExecutor(
            task, cfg, REPO, BASELINE, DATA, work, R15_CONFIG["engine_train_sha256"])
    return executor


def stream_specs(executor, task: str):
    return executor.events()


def event_ceiling(task: str) -> dict:
    return {
        "A": {"natural_releases": 6, "locked_excluded": ["gas.batch9", "gas.batch10"],
              "stream": "gas batches 3..8 (R15 Round6GasDriver dev stream)"},
        "B": {"natural_releases": 8,
              "stream": "R15 5 dev bearings + 3 historical-gate bearings re-sequenced"},
        "C": {"natural_releases": 12, "stream": "R15 12 engine development segments"},
    }[task]


def validation_projection(task: str) -> dict:
    """The host public validation projection used by evidence and the gate."""
    from common import parent_checkpoint_path, validation_path
    from baselines.data import read_dataset
    from baselines.model import Model

    path = validation_path(task)
    model = Model.load(parent_checkpoint_path(task))
    data = read_dataset(path, model.meta["task"], model.meta.get("classes") or None,
                        model.meta["paths"])
    return {"path": str(path), "rows": len(data["ids"]), "sha256": data["sha256"],
            "task": model.meta["task"]}



def release_event(executor, parent, root: Path, spec, static_parent=None):
    return r15_release(executor, parent, root, spec, static_parent)


def init_fit_rows(executor, task: str) -> list:
    return executor.init["init_fit"] if task == "A" else executor.init


def rows_for_events(events: list) -> list:
    rows = []
    for event in events:
        rows.extend({"sample_id": sid, "features": feat, "label": label,
                     "event_id": event["event_id"], "group": event.get("unit_id"),
                     "fit_eligible_from_round": event.get("fit_eligible_from_round")}
                    for sid, feat, label in zip(event["sample_ids"], event["features"],
                                                event["labels"]))
    return rows


def platform_rows(task: str, rows: list, feature_paths: list, classes) -> list:
    """Materialise fit rows as official platform JSONL rows (inputs/answer/id)."""
    out = []
    for row in rows:
        label = row["label"]
        if classes:
            answer = classes[int(label) - 1] if isinstance(label, (int, np.integer)) else str(label)
        else:
            answer = float(label)
        out.append({"id": str(row["sample_id"]),
                    "inputs": build_inputs(feature_paths, row["features"]),
                    "answer": answer})
    return out


def write_jsonl(path: Path, rows: list) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return path
