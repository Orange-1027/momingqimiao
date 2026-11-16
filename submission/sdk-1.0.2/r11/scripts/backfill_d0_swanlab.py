"""Publish the accepted D0 records as allowlisted SwanLab summaries."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import swanlab
from swanlab.api import Api
from swanlab.sdk import Settings

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "outputs/experiments"
OUT = ROOT / "d0-cloud-sync"
WORKSPACE = "zhixun-momingqimiao-2026"
PROJECT = "zhixun-engine"
TARGET = f"{WORKSPACE}/{PROJECT}"
API_HOST = "https://api.swanlab.cn"
WEB_HOST = "https://swanlab.cn"
EXPECTED = {
    "d0-1": {"xp1h4mo1", "qt0uvs7d", "yqnnbafn", "m90prxcv", "h608njeq", "pl28eebs"},
    "d0-2": {"vglv4xih", "ubk43dbf", "vb589l6s"},
    "d0-3": {"0yfhxabo", "ym1449gw", "wmsd2zpw", "vzgu42jn", "aj9wgmp4", "dnno3buo",
             "5j1ytdng", "zbvorp05"},
}
NOTES = {
    "0yfhxabo": "Supersedes the logging attempt d0-3-gas-20261111T143220Z-a613e9c0. "
                "Training and paired scoring completed. SwanLab registration failed on train_rows.",
    "ym1449gw": "The sampling-disabled verification reproduced this control's checkpoint, "
                "sealed predictions and metrics exactly. That verification is local evidence.",
    "wmsd2zpw": "The sampling-disabled verification reproduced this control's checkpoint, "
                "sealed predictions and metrics exactly. That verification is local evidence.",
    "5j1ytdng": "D0-4 retained the official gas checkpoint. The posthoc analysis attributes "
                "98.05% of the fixed-six macro-F1 gain to Toluene (validation support 5). "
                "Acetaldehyde recall stayed 0. The gain was insufficient for adoption.",
    "zbvorp05": "D0-4 retained the official bearing checkpoint. Balanced sampling worsened "
                "overall RMSE by 1.9914% compared with the matched control.",
    "aj9wgmp4": "D0-4 selected this one-epoch, lr=0.0002 engine checkpoint for local simulation.",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, content):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    staged.replace(path)


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def select_fields(obj, keys):
    return {key: obj[key] for key in keys.split() if key in obj and obj[key] is not None}


def scalar_fields(block):
    return {key: value for key, value in block.items()
            if type(value) in (int, float) and math.isfinite(value)}


def equivalent(expected, actual):
    if isinstance(expected, dict):
        return (isinstance(actual, dict) and expected.keys() == actual.keys()
                and all(equivalent(value, actual[key]) for key, value in expected.items()))
    if isinstance(expected, list):
        return (isinstance(actual, list) and len(expected) == len(actual)
                and all(equivalent(want, got) for want, got in zip(expected, actual)))
    if isinstance(expected, float) and type(actual) in (float, int):
        return math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-15)
    return expected == actual


def prepare():
    exports = []
    for stage, expected in EXPECTED.items():
        found = set()
        for path in sorted((ROOT / stage).glob("*/*/swanlab_mapping.json")):
            mapping = read_json(path)
            run_id = mapping["swanlab_run_id"]
            if run_id not in expected:
                continue
            exp = read_json(path.parent / "experiment.json")
            if (run_id in found or exp["swanlab_run_id"] != run_id
                    or exp["experiment_id"] != mapping["experiment_id"]
                    or mapping["experiment_id"] != path.parent.name
                    or mapping["sdk_version"] != "0.10.5"
                    or mapping["mode"] != "offline" or mapping["run_status"] != "COMPLETED"
                    or mapping["workspace"] != WORKSPACE or mapping["project"] != PROJECT):
                raise RuntimeError(f"Local identity mismatch: {path.parent.name}")
            found.add(run_id)
            [native] = (path.parent / "swanlab").rglob(f"run-{run_id}.swanlab")
            if not native.stat().st_size:
                raise RuntimeError(f"Empty native log: {run_id}")
            cfg = select_fields(exp, "experiment_id stage task dataset data_scope seed model_version "
                                      "runtime_seconds initial_checkpoint_sha256")
            cfg.update({
                "original_sdk_run_id": run_id,
                "source_scope": "CPU_BASELINE_ZIP_PUBLIC",
                "backfill_kind": "allowlisted_summary_from_accepted_local_record",
                "original_run_at": mapping["started_at"],
                "original_sdk_log_sha256": hashlib.sha256(native.read_bytes()).hexdigest(),
                "model": select_fields(exp["model_config"], "task_type unit classes hidden "
                                                            "parameter_count feature_count feature_schema_sha256"),
                "training": select_fields(exp["training_config"], "epochs learning_rate batch_size "
                                          "initial_steps final_steps initial_epochs final_epochs steps_increment "
                                          "training_seconds sampling_seconds actual_consumed_samples "
                                          "unique_rows_consumed resume from_baseline d0_1_reference_experiment_id"),
                "artifact_sha256": select_fields(exp["artifact_sha256"], "checkpoint_expected "
                                                  "official_checkpoint_expected official_parent_expected "
                                                  "retrained_checkpoint candidate_checkpoint"),
            })
            validation = exp["validation_metrics"]
            metrics = {f"{stage}/rows": validation["rows"]}
            description = exp["conclusion"]
            supplement = "supplement" in mapping["tags"]
            if supplement:
                paired = validation["candidate_vs_first_round_control"]
                cfg["matched_control_experiment_id"] = paired["control_experiment_id"]
                cfg["sampling"] = select_fields(exp["training_config"]["sampling"],
                                                 "strategy seed cap per_epoch_samples indices_sha256")
                cfg["decision"] = select_fields(validation["decision"], "beneficial carry_forward d0_start")
                for key, value in scalar_fields(paired["overall"]).items():
                    metrics[f"d0-3-supp/candidate/{key}"] = value
                    if key in scalar_fields(paired["control"]):
                        metrics[f"d0-3-supp/delta_vs_control/{key}"] = value - paired["control"][key]
                metrics["d0-3-supp/draws"] = cfg["sampling"]["per_epoch_samples"]
                metrics["d0-3-supp/beneficial"] = int(cfg["decision"]["beneficial"])
                if run_id == "5j1ytdng":
                    description = ("Capped class-balanced one-epoch continuation, matched-budget "
                                   "comparison. Fixed-six macro-F1 +0.008094 versus the control.")
            else:
                namespace = "candidate" if stage == "d0-3" else "validation"
                metrics.update({f"{stage}/{namespace}/{key}": value
                                for key, value in scalar_fields(validation["actual"]).items()})
                metrics.update({f"{stage}/target_abs_diff/{key}": value
                                for key, value in scalar_fields(validation.get("abs_diff", {})).items()})
                metrics.update({f"{stage}/delta/{key}": value
                                for key, value in scalar_fields(validation.get("delta", {})).items()})
                if "target_pass" in validation:
                    metrics[f"{stage}/target_pass"] = int(validation["target_pass"])
                if "decision" in validation:
                    cfg["decision"] = validation["decision"]
            for key, value in scalar_fields(cfg["training"]).items():
                metrics.setdefault(f"{stage}/{key}", value)
            if (path.parent / "consistency.json").is_file():
                check = read_json(path.parent / "consistency.json")
                cfg["repeat_consistency"] = select_fields(check, "consistent experiment_ids performed")
            if run_id in NOTES:
                cfg["evidence_summary"] = NOTES[run_id]
                description = f"{description} {NOTES[run_id]}"
            payload = {"config": cfg, "description": description, "metrics": metrics,
                       "tags": mapping["tags"], "group": "d0-3-supplement" if supplement else stage}
            serialized = json.dumps(payload, allow_nan=False)
            if re.search(r"(?i)(?:[a-z]:[\\/]|https?://|authorization|api[_-]?key)", serialized):
                raise RuntimeError(f"Unexpected path, URL or credential field in export: {run_id}")
            exports.append(payload)
        if found != expected:
            raise RuntimeError(f"Missing allowlisted logs for {stage}: {expected - found}")
    return exports


def verify(api, run_id, payload):
    expected = payload["config"]
    for attempt in range(8):
        remote = api.run(f"{TARGET}/{run_id}")
        profile = remote.profile
        cfg = profile.get("config") or {}
        if cfg and all(isinstance(value, dict) and "value" in value for value in cfg.values()):
            cfg = {key: item["value"] for key, item in cfg.items()}
        summary = remote.summary(keys=list(payload["metrics"]))
        matched = set()
        for key, value in payload["metrics"].items():
            item = summary.get(key, {})
            if isinstance(item.get("value"), (int, float)) and math.isclose(item["value"], value,
                                                                           rel_tol=1e-6, abs_tol=1e-10):
                matched.add(key)
        config_diff = [key for key, val in expected.items() if not equivalent(val, cfg.get(key))]
        if (remote.name == expected["experiment_id"] and remote.state == "FINISHED"
                and remote.description == payload["description"]
                and not config_diff
                and len(matched) == len(payload["metrics"])):
            return {"status": "VERIFIED_VIA_API", "cloud_run_id": remote.run_id,
                    "cloud_run_slug": remote.url.split("/runs/", 1)[1].split("/", 1)[0],
                    "url": remote.url, "cloud_state": remote.state, "verified_at": timestamp(),
                    "metrics_verified": len(matched),
                    "evidence_summary_verified": "evidence_summary" in expected}
        if attempt < 7:
            time.sleep(2)
    raise RuntimeError(f"Cloud readback differs for {run_id}: state={remote.state}, "
                       f"config_diff={config_diff}, metric_keys={list(summary)}, "
                       f"matched={len(matched)}/{len(payload['metrics'])}")


def publish(exports, limit):
    api = Api(host=API_HOST)
    project = api.project(TARGET).wrapper().json()
    if not project["ok"] or project["data"]["path"] != TARGET:
        raise RuntimeError("Could not verify the authorized target project")
    listing = api.runs_get(TARGET, all=True).wrapper().json()
    if not listing["ok"] or len(listing["data"]["list"]) != listing["data"]["total"]:
        raise RuntimeError("Could not read the complete run list for deduplication")
    existing = listing["data"]["list"]
    map_path = OUT / "mapping.json"
    mapping = read_json(map_path) if map_path.exists() else {
        "workspace": WORKSPACE, "project": PROJECT, "project_url": project["data"]["url"],
        "sdk_version": swanlab.__version__, "initial_cloud_count": len(existing),
        "started_at": timestamp(), "runs": {},
    }
    settings = Settings.model_validate({
        "api_host": API_HOST, "web_host": WEB_HOST,
        "terminal": {"proxy_type": "none"},
        "probe": dict.fromkeys(("hardware", "runtime", "requirements", "conda", "git", "swanlab", "monitor"),
                               False),
    })
    for item in exports:
        config = item["config"]
        mapping["runs"].setdefault(config["experiment_id"], {
            "local_sdk_run_id": config["original_sdk_run_id"],
            "original_sdk_log_sha256": config["original_sdk_log_sha256"],
            "status": "PENDING",
        })
    write_json(map_path, mapping)
    for item in exports[:limit]:
        cfg = item["config"]
        name, local_id = cfg["experiment_id"], cfg["original_sdk_run_id"]
        state = mapping["runs"][name]
        matches = [remote for remote in existing
                   if remote["name"] == name or remote["run_id"] == local_id
                   or f"/runs/{local_id}/" in remote["url"]]
        try:
            if matches:
                if len(matches) != 1 or matches[0]["name"] != name:
                    raise RuntimeError(f"Ambiguous cloud identity for {name}")
                remote_id = matches[0]["run_id"]
            else:
                state.update(status="WRITE_ATTEMPTED", attempted_at=timestamp())
                write_json(map_path, mapping)
                run = swanlab.init(mode="online", on_online_error="raise",
                                   workspace=WORKSPACE, project=PROJECT, name=name,
                                   id=local_id, resume="allow", config=cfg, description=item["description"],
                                   tags=item["tags"], group=item["group"], log_dir=str(OUT / "sdk"),
                                   settings=settings)
                remote_id = run.id
                state.update(cloud_run_id=remote_id, url=run.url)
                write_json(map_path, mapping)
                try:
                    if remote_id != local_id:
                        raise RuntimeError(f"Unexpected cloud run ID for {name}: {remote_id}")
                    run.log(item["metrics"], step=0)
                finally:
                    run.finish()
            state.update(verify(api, remote_id, item))
            state.pop("error", None)
            print(f"{name} {state['status']} {state['url']}", flush=True)
        except Exception as exc:
            state.update(status="CHECK_CLOUD", error=str(exc))
            raise
        finally:
            write_json(map_path, mapping)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--publish", action="store_true", help=f"Write to {TARGET}")
    parser.add_argument("--limit", type=int, default=17)
    args = parser.parse_args()
    if not 1 <= args.limit <= 17:
        parser.error("--limit must be 1 through 17")
    if swanlab.__version__ != "0.10.5":
        raise RuntimeError("Run this backfill with SwanLab SDK 0.10.5")
    OUT.mkdir(parents=True, exist_ok=True)
    exports = prepare()
    write_json(OUT / "allowlisted-exports.json", exports)
    if args.publish:
        publish(exports, args.limit)
    else:
        print(f"Prepared {len(exports)} allowlisted run summaries")


if __name__ == "__main__":
    main()
