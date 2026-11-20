"""Run preregistered round-six CPU experiments without changing frozen inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.harness.live_stream import DecisionRecord
from zhixun_engine.tasks.gas.round6 import Round6GasDriver
from zhixun_engine.tasks.regression_stream_driver import EngineStreamDriver

DEFAULT_OUT = ROOT / "outputs/experiments/d5r6"
FROZEN = {
    "gas-r5": "gas_stream_r5",
    "gas-horizon": "gas_stream_r5",
    "gas-adaptive": "gas_stream_r5",
    "gas-recent": "gas_stream_r5",
    "bearing-r5": "bearing_stream_r5",
    "engine-r5": "engine_stream_r5",
    "engine-conservative": "engine_stream_r5_conservative",
    "engine-anchor": "engine_stream_r5",
    "engine-anchor-shift": "engine_stream_r5",
}
FROZEN_FIELDS = ("source", "gate_rule", "budget", "baseline_claim", "monitoring",
                 "rollback_rule", "metric_policy")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class ShiftEngineDriver(EngineStreamDriver):
    def trigger(self, *, event, arm_metrics, static_metrics, history, trigger_rule):
        observed = super().trigger(event=event, arm_metrics=arm_metrics,
                                   static_metrics=static_metrics, history=history,
                                   trigger_rule=trigger_rule)
        scored = [row for row in history if row.get("judgeable")]
        # Stream metadata identifies the group of the current, already scored batch.
        if observed.decision == "KEEP" and len(scored) > 1:
            prior = scored[-2]["unit_id"].split(":", 1)[0]
            current = event.meta["subset"]
            if current != prior:
                return DecisionRecord(
                    "TRAIN", "RULE", f"Current scored cohort changed from {prior} to {current}",
                    preset_id=self.config["fit_rule"]["presets"][0]["preset_id"],
                    reason_code="OBSERVED_COHORT_SHIFT")
        return observed


def freeze(out):
    config_dir = out / "preregistered"
    record = {}
    for name, original in FROZEN.items():
        baseline = ROOT / "configs/drift" / (original + ".json")
        config = read_json(baseline)
        path = baseline
        if name in {"gas-horizon", "gas-adaptive", "gas-recent"}:
            config["round6"] = {"scored_horizon": 6,
                                "policy": "horizon_only" if name == "gas-horizon" else "adaptive"}
            if name != "gas-horizon":
                config["trigger_rule"].pop("r5_schedule", None)
            if name == "gas-recent":
                config["fit_rule"]["presets"][0]["round6_recent_replay"] = True
            path = config_dir / (name + ".json")
        if name.startswith("engine-anchor"):
            config["round6"] = {"trigger_on_cohort_change": name.endswith("shift")}
            preset = config["fit_rule"]["presets"][0]
            preset["official_anchor"] = 0.5
            preset["custom_trainer_module"] = "zhixun_engine.tasks.engine_rul.round6"
            path = config_dir / (name + ".json")
        if path != baseline:
            config["config_id"] = name + "-r6"
            config["description"] = "Round-six paired CPU experiment " + name
            assert all(config.get(key) == read_json(baseline).get(key)
                       for key in FROZEN_FIELDS)
            write_json(path, config)
        record[name] = {"config": path.relative_to(ROOT).as_posix(), "sha256": sha(path),
                        "frozen_config": baseline.relative_to(ROOT).as_posix(),
                        "frozen_sha256": sha(baseline)}
    code = [Path(__file__), ROOT / "src/zhixun_engine/tasks/gas/round6.py",
            ROOT / "src/zhixun_engine/tasks/engine_rul/round6.py",
            ROOT / "src/zhixun_engine/harness/training_opportunity.py"]
    write_json(config_dir / "manifest.json", {
        "evidence": "A_SIMULATED / DEV_REPLAY",
        "data_policy": "No locked data, no future labels, rule only",
        "frozen_fields": FROZEN_FIELDS, "arms": record,
        "code_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in code},
        "tests": {"gas": "horizon vs r5, adaptive vs horizon, recent vs adaptive",
                  "engine": "anchor vs r5, cohort trigger vs anchor, compare to conservative",
                  "bearing": "reproduce frozen r5; no new promotion claim"},
    })


def run(out, name, suffix):
    entry = read_json(out / "preregistered/manifest.json")["arms"][name]
    path = ROOT / entry["config"]
    baseline = ROOT / entry["frozen_config"]
    if sha(path) != entry["sha256"] or sha(baseline) != entry["frozen_sha256"]:
        raise ValueError("A preregistered configuration changed")
    config = read_json(path)
    if config["decision"]["policy"] != "rule" or config["budget"]["max_qwen_calls"] != 0:
        raise ValueError("Round-six dev experiments require local rules")
    baseline_root = Path(os.environ["BASELINE_ROOT"])
    data_root = Path(os.environ["ZHIXUN_DATA_ROOT"])
    driver = None
    if name in {"gas-horizon", "gas-adaptive", "gas-recent"}:
        driver = Round6GasDriver(config=config, baseline_root=baseline_root)
    if name == "engine-anchor-shift":
        driver = ShiftEngineDriver(config=config, baseline_root=baseline_root)
    result = run_live_stream(config_path=path, baseline_root=baseline_root,
                             data_root=data_root, out_root=out / "runs",
                             experiment_id=name + suffix, driver=driver)
    print(json.dumps({"run": result["run_id"], "status": result["status"],
                      "verdict": result["verdict"]["status"], "budget": result["budget"]["used"],
                      "aggregate": result["aggregation"], "digest": result["semantic_digest"]},
                     ensure_ascii=False), flush=True)
    if result["status"] != "COMPLETED" or not all(c["ok"] for c in result["checks"]):
        raise RuntimeError("Round-six stream checks failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    if any(name not in FROZEN for name in args.arms):
        parser.error("Unknown experiment arm")
    if args.action == "freeze":
        freeze(args.out.resolve())
    else:
        for name in args.arms:
            run(args.out.resolve(), name, args.suffix)


if __name__ == "__main__":
    main()
