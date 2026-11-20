"""Replay the frozen gas schedule from the exact official parent."""

import argparse
import os
from pathlib import Path

from round6_audit import examine
from round9_harness import R8, read_json, sha, write_json
from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.tasks.gas.round6 import Round6GasDriver

OUT = R8.parent / "d5r10"


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    frozen = R8 / "preregistered/gas-control.json"
    config = read_json(frozen)
    config["source"]["plan_config"] = "configs/data_splits/gas_e0e2_mlp_full.json"
    for key in ("initial_artifact_sha256", "initial_artifact_path"):
        config["source"].pop(key, None)
    path = out / "config.json"
    write_json(path, config)
    write_json(out / "protocol.json", {"control_config_sha256": sha(frozen),
               "experimental_config_sha256": sha(path),
               "code_sha256": sha(Path(__file__)), "changed": "exact official gas MLP initialization"})
    baseline = Path(os.environ["BASELINE_ROOT"])
    result = run_live_stream(config_path=path, baseline_root=baseline,
                             data_root=os.environ["ZHIXUN_DATA_ROOT"], out_root=out,
                             experiment_id="official-parent",
                             driver=Round6GasDriver(config=config, baseline_root=baseline))
    assert result["status"] == "COMPLETED"
    assert result["initial_arm_sha256"] == sha(baseline / "cpu-a-guide-20261110-v1/checkpoint.npz")
    audit = examine(out / "official-parent")
    assert all(item["ok"] for item in audit["checks"])
    write_json(out / "audit.json", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "gas-official-parent-repro")
    run(parser.parse_args().out.resolve())
