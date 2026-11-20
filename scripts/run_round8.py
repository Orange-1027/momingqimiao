"""Freeze and run round-eight paired industrial development replays."""

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path

import numpy as np

from round6_audit import examine
from run_round6 import FROZEN_FIELDS, ROOT, ShiftEngineDriver, read_json, sha, write_json
from run_round7 import OUT as R7
from zhixun_engine.harness.live_runner import run_live_stream
from zhixun_engine.tasks.gas.round6 import Round6GasDriver
from zhixun_engine.tasks.gas.stream_driver import _replay_fit_samples

OUT = ROOT / "outputs/experiments/d5r8"
ARMS = {"gas-control": "gas-control", "gas-domain": "gas-control",
        "engine-control": "engine-budget", "engine-stage": "engine-budget"}
ENGINE = ROOT / "src/zhixun_engine/tasks/engine_rul/round8.py"


class DomainReplayGasDriver(Round6GasDriver):
    def train_candidate(self, *, fit_samples, preset, **kwargs):
        replay = _replay_fit_samples(fit_samples, preset["replay"])
        quotas = Counter(int(row.label) for row in replay)
        by_label = defaultdict(lambda: defaultdict(list))
        for row in fit_samples:
            by_label[int(row.label)][row.source_event_id].append(row)
        rng = np.random.default_rng(int(preset["seed"]))
        selected = []
        for label, quota in sorted(quotas.items()):
            pools = [rng.permutation(len(rows)) for rows in by_label[label].values()]
            batches = list(by_label[label].values())
            # Within each class, cycle over domains and exhaust unique rows
            # before reusing any row from that class.
            interleaved = [rows[order[i]] for i in range(max(map(len, pools)))
                           for rows, order in zip(batches, pools, strict=True) if i < len(order)]
            selected.extend(interleaved[i % len(interleaved)] for i in range(quota))
        if len(selected) != len(fit_samples):
            raise ValueError("Domain replay changed the sample budget")
        candidate = super().train_candidate(
            fit_samples=selected, preset={**preset, "replay": ""}, **kwargs)
        candidate.fit_summary["domain_replay"] = {
            str(label): dict(Counter(row.source_event_id for row in selected if row.label == label))
            for label in sorted(quotas)}
        return candidate


def freeze():
    manifest = {"scope": "A_SIMULATED / DEV_REPLAY", "arms": {},
                "code": {str(p.relative_to(ROOT)): sha(p) for p in (Path(__file__), ENGINE)},
                "acceptance": {
                    "gas": "Beat paired six-class Macro-F1 and worst batch, retain IMPROVE.",
                    "engine": "Lower pooled RMSE, FD003 overestimate rate and positive P95; no worse worst relative event; retain IMPROVE."},
                "hypotheses": {
                    "gas": "Balance release-domain representation within frozen class quotas, without recent-domain weighting.",
                    "engine": "Cap upward revisions at 15 cycles during cycles 1-30 and 101+ in observable near-zero-altitude settings."}}
    for arm, reference in ARMS.items():
        control = R7 / "preregistered" / f"{reference}.json"
        config = read_json(control)
        config["config_id"] = f"{arm}-r8"
        if arm == "engine-stage":
            config["fit_rule"]["presets"][0]["custom_trainer_module"] = (
                "zhixun_engine.tasks.engine_rul.round8")
        path = OUT / "preregistered" / f"{arm}.json"
        write_json(path, config)
        manifest["arms"][arm] = {"config": sha(path), "reference_config": sha(control),
                                 "reference_run": sha(R7 / "runs" / reference / "result.json")}
    write_json(OUT / "preregistered/manifest.json", manifest)


def run(arm, suffix):
    manifest = read_json(OUT / "preregistered/manifest.json")
    for name, digest in manifest["code"].items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"Registered source changed: {name}")
    reference = ARMS[arm]
    control_path = R7 / "preregistered" / f"{reference}.json"
    path = OUT / "preregistered" / f"{arm}.json"
    entry = manifest["arms"][arm]
    if (sha(path) != entry["config"] or sha(control_path) != entry["reference_config"]
            or sha(R7 / "runs" / reference / "result.json") != entry["reference_run"]):
        raise ValueError("Frozen config or reference changed")
    config, control = read_json(path), read_json(control_path)
    if (any(config.get(key) != control.get(key) for key in FROZEN_FIELDS)
            or config["decision"]["policy"] != "rule" or config["budget"]["max_qwen_calls"]):
        raise ValueError("A frozen field or local-only policy changed")
    baseline = Path(os.environ["BASELINE_ROOT"])
    driver_type = {"gas-control": Round6GasDriver, "gas-domain": DomainReplayGasDriver}.get(
        arm, ShiftEngineDriver)
    name = arm + suffix
    if (OUT / "runs" / name).exists():
        raise FileExistsError(name)
    result = run_live_stream(config_path=path, baseline_root=baseline,
                             data_root=Path(os.environ["ZHIXUN_DATA_ROOT"]),
                             out_root=OUT / "runs", experiment_id=name,
                             driver=driver_type(config=config, baseline_root=baseline))
    if result["status"] != "COMPLETED" or not all(row["ok"] for row in result["checks"]):
        raise RuntimeError(f"Replay checks failed: {name}")
    write_json(OUT / "audit" / f"{name}.json", examine(OUT / "runs" / name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "run"))
    parser.add_argument("arms", nargs="*", metavar="ARM")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    if any(arm not in ARMS for arm in args.arms):
        parser.error("Unknown arm")
    if args.action == "freeze":
        freeze()
    else:
        for arm in args.arms:
            run(arm, args.suffix)
