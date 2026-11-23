"""Debug: why does the frozen selection accept/reject the new MLP family?"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\zhixun-engine")
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk" / "sdk"), str(ROOT / "scripts")]
import r27_aux  # noqa: E402
from r28_b_diagnose import load_projection  # noqa: E402
from r28_b_verify_mlp import predict_mlp, train_mlp_sqrt, metrics  # noqa: E402

ENGINE_SEED = 42 + 20261124
E2 = ROOT / "outputs/experiments/r27-final-20261123/E2-B"


def full_selection(tag, union_or_public, main_prediction, family_prediction, parent_prediction):
    selection = r27_aux._select_weight(
        "B", main_prediction, family_prediction, union_or_public["y"],
        list(union_or_public["bearing"]), [], parent_predictions=parent_prediction)
    print("\n=== %s ===" % tag)
    print("main", selection["main"])
    print("family", selection["family"])
    for row in selection["candidates"]:
        print("  w=%.2f rmse=%8.2f mae=%8.2f sev=%.4f" % (
            row["weight"], row["rmse"], row["mae"], row["severe_overestimate_rate"]))
    print("selected weight", selection["selected_weight"])
    return selection


def main():
    union = load_projection("val_r1")
    fit1 = load_projection("train_r01")
    fit5 = load_projection("train_r05")
    public5 = load_projection("validation_r05")
    from baselines.model import Model
    r05 = Model.load(E2 / "artifacts/r25-E2-B-candidate-r05/checkpoint.npz")
    r02 = Model.load(E2 / "artifacts/r25-E2-B-candidate-r02/checkpoint.npz")
    r01 = Model.load(E2 / "artifacts/r25-E2-B-candidate-r01/checkpoint.npz")
    from run_r20_replay import Protocol
    cfg = json.loads((E2 / "frozen-config.json").read_text(encoding="utf-8"))
    baseline_dir = Path(cfg["invocation"][cfg["invocation"].index("--baseline") + 1])
    data_dir = Path(cfg["invocation"][cfg["invocation"].index("--data") + 1])
    protocol = Protocol(ROOT / "configs/data_protocols/r20-frozen-v2", "high_utilization",
                        "B", baseline_dir, data_dir)
    initial = protocol.model

    # families for R1 and R5
    seeds = (ENGINE_SEED, ENGINE_SEED + 1, ENGINE_SEED + 2, ENGINE_SEED + 3, ENGINE_SEED + 4)
    for round_number, fit, public, main_model, parent_model in (
            (1, fit1, union, r01, initial), (5, fit5, public5, r05, r02)):
        family = {}
        for seed in seeds:
            model = train_mlp_sqrt(fit["x"], fit["y"], seed)
            family[seed] = model
        single = predict_mlp(family[seeds[0]], public["x"])
        ens3 = np.mean([predict_mlp(family[seed], public["x"]) for seed in seeds[:3]], axis=0)
        ens5 = np.mean([predict_mlp(family[seed], public["x"]) for seed in seeds], axis=0)
        for tag, prediction in (("single", single), ("ens3", ens3), ("ens5", ens5)):
            full_selection("R%d %s" % (round_number, tag), public,
                           main_model.predict(public["x"]), prediction,
                           parent_model.predict(public["x"]))
        # also union metrics of the family for reference
        for tag, model in (("single", family[seeds[0]]),):
            pass
    # R1: what does the union-metric of each family variant look like?
    for tag, predictor in (("ens3", np.mean([predict_mlp(train_mlp_sqrt(fit1["x"], fit1["y"], s),
                                                         union["x"]) for s in seeds[:3]], axis=0)),):
        print("\nR1 family %s union:" % tag, metrics(predictor, union)["rmse"])


if __name__ == "__main__":
    main()
