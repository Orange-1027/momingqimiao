"""One fixed gain-augmentation probe using the frozen MLP and training budget."""

from dataclasses import replace
import os
from pathlib import Path

import numpy as np

from round6_audit import examine, gas_class4_diagnostic
from run_round7 import FROZEN_FIELDS, OUT, ROOT, read_json, sha, write_json
from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.tasks.gas.round6 import Round6GasDriver


class GainAugmentedGasDriver(Round6GasDriver):
    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        rng = np.random.default_rng(int(preset["seed"]))
        features = np.asarray([row.features for row in fit_samples], dtype=float)
        features = features.reshape(-1, 16, 8)
        altered = rng.random(len(features)) < .5
        sigma = float(preset["gain_log_sigma"])
        gain = np.exp(np.clip(rng.normal(0, sigma, (int(altered.sum()), 16, 1)), -.3, .3))
        features[altered] *= gain
        rows = [replace(row, features=matrix) for row, matrix in
                zip(fit_samples, features.reshape(-1, 128), strict=True)]
        candidate = super().train_candidate(
            base=base, fit_samples=rows, preset=preset, out_dir=out_dir,
            candidate_id=candidate_id, round_index=round_index)
        candidate.fit_summary["gain_augmentation"] = {
            "perturbed_source_rows": int(altered.sum()), "sigma": sigma,
            "budget": "Same sample count, MLP epochs and minibatches"}
        return candidate


def run(suffix):
    directory = OUT / "gain-preregistration"
    config_path = directory / "gas-gain.json"
    protocol_path = directory / "protocol.json"
    baseline_path = OUT / "preregistered/gas-control.json"
    baseline = read_json(baseline_path)
    if not suffix:
        config = read_json(baseline_path)
        config["config_id"] = "gas-gain-r7"
        config["fit_rule"]["presets"][0]["gain_log_sigma"] = .12
        write_json(config_path, config)
        write_json(protocol_path, {"scope": "A_SIMULATED / DEV_REPLAY",
                   "hypothesis": "Independent correlated sensor gain noise improves forward robustness while retaining absolute intensity.",
                   "selection": "One fixed magnitude, no selection on batch7. Beat MLP control with all frozen checks and no deterioration in worst-batch Macro-F1.",
                   "config_sha256": sha(config_path), "control_sha256": sha(baseline_path),
                   "code_sha256": sha(Path(__file__))})
    protocol = read_json(protocol_path)
    config = read_json(config_path)
    if (sha(Path(__file__)) != protocol["code_sha256"]
            or sha(config_path) != protocol["config_sha256"]
            or sha(baseline_path) != protocol["control_sha256"]
            or any(config.get(key) != baseline.get(key) for key in FROZEN_FIELDS)
            or config["decision"]["policy"] != "rule" or config["budget"]["max_qwen_calls"]):
        raise ValueError("Registered gain experiment changed")
    name = "gas-gain" + suffix
    baseline_root = Path(os.environ["BASELINE_ROOT"])
    result = run_live_stream(config_path=config_path, baseline_root=baseline_root,
                             data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
                             out_root=OUT / "runs", experiment_id=name,
                             driver=GainAugmentedGasDriver(config=config, baseline_root=baseline_root))
    if result["status"] != "COMPLETED" or not all(row["ok"] for row in result["checks"]):
        raise RuntimeError("Gain replay did not pass its checks")
    path = OUT / "runs" / name
    report = examine(path)
    if list((path / "seals/candidates").glob("seal-gas-mlp-dev-05-*.json")):
        report["gas_batch7"] = gas_class4_diagnostic(path)
    write_json(OUT / "audit" / f"{name}.json", report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suffix", default="")
    run(parser.parse_args().suffix)
