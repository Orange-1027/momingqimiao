"""Publish aggregate R32-P2 results using the existing SwanLab research adapter."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zhixun_engine.adapters.experiment.swanlab import log_new, new_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--mode", choices=("online","offline"), default="online")
    args = parser.parse_args()
    summary = json.loads((args.root/"acceptance.json").read_bytes())
    training = json.loads((args.root/"lora/training-plan.json").read_bytes())
    if summary["missing"] or summary["live_failures"]:
        parser.error("Acceptance matrix still incomplete")
    trial, directory = new_experiment("system","system")

    def emit(sdk):
        step = 0
        for row in summary["records"]:
            prefix = f'{row["role"]}/{row["task"]}/r{row["event"]}/{row["arm"]}'
            names = ("in_service","parent","work","candidates","industrial_cpu_s","gateway_attempts",
                     "gateway_success","gateway_tokens","gateway_latency_s")
            info = {k: row[k] for k in names if row[k] is not None}
            info.update(row["risk"])
            info["promoted"] = int(bool(row["promoted"]))
            sdk.log({f"{prefix}/{k}": val for k,val in info.items()},step=step)
            step += 1
        for arm,row in summary["specialty"].items():
            sdk.log({f"specialty/{arm}/{k}": row[k] for k in ("strict_correct","content_correct","n",
                                                              "input_tokens","output_tokens","seconds")},step=step)
            step += 1
        for index in range(1,len(training["batches"])+1):
            row = json.loads((args.root/f"lora/loss-{index:02d}.json").read_bytes())
            sdk.log({f"train/{k}": v for k,v in row["metrics"].items()},step=step)
            step += 1

    info = log_new(trial, directory, mode=args.mode, tags=["r32-p2","A_SIMULATED"],
                   config={"group":"R32-P2","job_type":"industrial-sft-study","rows":len(summary["records"]),
                           "training_examples":training["examples"],"training_tokens":training["training_tokens"],
                           "train_sources":["A","B"],"heldout_source":"C","terminal_data":"excluded"},
                   description="Budget-bounded research LoRA, source-held-out capability and fixed-SDK matched outcomes.",
                   emit=emit)
    with (args.root/f"swanlab-{args.mode}.json").open("x",encoding="utf8") as handle:
        json.dump(info,handle,ensure_ascii=False,indent=2)
    print(directory)
    print(json.dumps(info,ensure_ascii=True))
    return 0 if info["run_status"]=="COMPLETED" else 1


if __name__=="__main__":
    raise SystemExit(main())
