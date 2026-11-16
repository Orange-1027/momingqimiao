"""Preregister and execute paired round-seven DEV_REPLAY experiments."""

import argparse
import json
import os
from pathlib import Path

from run_round6 import (FROZEN_FIELDS, ROOT, ShiftEngineDriver, read_json, sha,
                        write_json)
from round6_audit import examine, gas_class4_diagnostic
from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.tasks.gas.round6 import Round6GasDriver
from zhixun_engine.tasks.gas.round7 import Round7GasDriver

OUT = ROOT / "outputs/experiments/d5r7"
R6 = OUT.with_name("d5r6")
ARMS = {
    "gas-control": ("gas-horizon", "gas-horizon"),
    "gas-svc": ("gas-horizon", "gas-horizon"),
    "gas-contrast": ("gas-horizon", "gas-horizon"),
    "bearing-control": ("bearing-r5", "bearing-r5-postfix"),
    "engine-control": ("engine-anchor-shift", "engine-anchor-shift-fixed"),
    "engine-budget": ("engine-anchor-shift", "engine-anchor-shift-fixed"),
    "engine-bounded": ("engine-anchor-shift", "engine-anchor-shift-fixed"),
}


def freeze():
    manifest = read_json(R6 / "preregistered/manifest.json")
    records = {}
    for arm, (control, old_run) in ARMS.items():
        entry = manifest["arms"][control]
        original = ROOT / entry["config"]
        if sha(original) != entry["sha256"]:
            raise ValueError(f"Frozen configuration changed: {control}")
        config = read_json(original)
        config["config_id"] = f"{arm}-r7"
        preset = config["fit_rule"]["presets"][0]
        if arm in ("gas-svc", "gas-contrast"):
            config["fit_rule"]["presets"][0] = {
                "preset_id": preset["preset_id"], "sensor_contrasts": arm == "gas-contrast"}
        if arm in ("engine-budget", "engine-bounded"):
            config["decision"]["skip_after_promotion_budget"] = True
        if arm == "engine-bounded":
            preset.update(upward_limit_cycles=15.0,
                          custom_trainer_module="zhixun_engine.tasks.engine_rul.round7")
        path = OUT / "preregistered" / f"{arm}.json"
        write_json(path, config)
        old_result = R6 / "runs" / old_run / "result.json"
        records[arm] = {"config": str(path.relative_to(ROOT)), "sha256": sha(path),
                        "control": str(original.relative_to(ROOT)),
                        "control_sha256": sha(original),
                        "reference_result": str(old_result.relative_to(ROOT)),
                        "reference_sha256": sha(old_result)}
    files = [Path(__file__), ROOT / "scripts/round6_audit.py"]
    for name in ("tasks/gas/round7", "tasks/engine_rul/round7", "harness/live_stages"):
        files.append(ROOT / f"src/zhixun_engine/{name}.py")
    write_json(OUT / "preregistered/manifest.json", {
        "scope": "A_SIMULATED / DEV_REPLAY", "arms": records,
        "frozen_fields": FROZEN_FIELDS,
        "code": {str(path.relative_to(ROOT)): sha(path) for path in files},
        "hypotheses": {
            "gas": "Per-row signed-log sensor contrasts improve forward classification versus raw SVC; require original gates and improvement over MLP control.",
            "engine": "Cap only upward revisions at 15 cycles; require lower pooled RMSE, improved FD003 overestimate, unchanged gates and no worsening of event RMSE guard or FD003 positive-error P95.",
            "harness": "Stop proposing candidates after irreversible promotion-budget exhaustion; require identical scored predictions to control.",
        },
    })


def run(arm, suffix):
    manifest = read_json(OUT / "preregistered/manifest.json")
    entry = manifest["arms"][arm]
    for path, expected in manifest["code"].items():
        if sha(ROOT / path) != expected:
            raise ValueError(f"Registered source changed: {path}")
    path = ROOT / entry["config"]
    control_path = ROOT / entry["control"]
    if (sha(path) != entry["sha256"] or sha(control_path) != entry["control_sha256"]
            or sha(ROOT / entry["reference_result"]) != entry["reference_sha256"]):
        raise ValueError("Registered configuration or reference changed")
    config, control = read_json(path), read_json(control_path)
    if any(config.get(key) != control.get(key) for key in FROZEN_FIELDS):
        raise ValueError("Frozen replay fields changed")
    if config["decision"]["policy"] != "rule" or config["budget"]["max_qwen_calls"]:
        raise ValueError("Real data replay is local-only")
    baseline = Path(os.environ["BASELINE_ROOT"])
    data = Path(os.environ["ZHIXUN_DATA_ROOT"])
    kind = {"gas-control": Round6GasDriver, "gas-svc": Round7GasDriver,
            "gas-contrast": Round7GasDriver}.get(arm)
    if arm.startswith("engine-"):
        kind = ShiftEngineDriver
    driver = kind(config=config, baseline_root=baseline) if kind else None
    name = arm + suffix
    result = run_live_stream(config_path=path, baseline_root=baseline, data_root=data,
                             out_root=OUT / "runs", experiment_id=name, driver=driver)
    if result["status"] != "COMPLETED" or not all(row["ok"] for row in result["checks"]):
        raise RuntimeError(f"Replay did not pass its checks: {name}")
    report = examine(OUT / "runs" / name)
    if arm.startswith("gas-") and list((OUT / "runs" / name / "seals/candidates").glob(
            "seal-gas-mlp-dev-05-*.json")):
        report["gas_batch7"] = gas_class4_diagnostic(OUT / "runs" / name)
    write_json(OUT / "audit" / f"{name}.json", report)
    print(json.dumps({"run": name, "verdict": report["verdict"],
                      "E2_mean": report["E2_mean"], "pooled": report.get("dev_pooled"),
                      "budget": report["budget"]}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("arms", nargs="*")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    if any(arm not in ARMS for arm in args.arms):
        parser.error("Unknown arm")
    if args.action == "freeze":
        freeze()
    else:
        for arm in args.arms:
            run(arm, args.suffix)
