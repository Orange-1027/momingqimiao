"""Register the frozen R25 gas single-factor ablation recipes in A.json.

Every variant is the verified ``r6_boundary_hard_nocalib`` recipe with exactly
one frozen mechanism change.  The generator is deterministic and idempotent; it
never reads validation/test labels and never touches the frozen R6 entries.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "platform_sdk/baselines/configs/A.json"
BASE = "r6_boundary_hard_nocalib"
CAUSAL = ("only this round's authorized cumulative FIT pool and the current official "
          "parent are used; no validation/test labels, no future release, no external file")


def balance(mode, *, decay=None, share=None, note=""):
    return {"enabled": True, "mode": mode, "decay": decay, "history_share": share,
            "causal_note": CAUSAL + (" " + note if note else "")}


VARIANTS = {
    "r25_a_hist_equal":
        ("R25 A1 single-factor arm: identical R6 boundary-hard sampling, inverse-sqrt class weights, "
         "label smoothing and frozen budget, but the per-class sampling mass is equalised across every "
         "authorized historical source batch so a later batch cannot starve earlier ones.",
         lambda mechanisms: mechanisms.__setitem__("history_balance", balance(
             "batch_equal", note="equal batch mass equalises forgetting pressure."))),
    "r25_a_hist_decay":
        ("R25 A1 single-factor arm: identical R6 mechanisms and budget, with a frozen geometric decay "
         "0.6 applied to the sampling mass of older authorized FIT batches (limited history retention).",
         lambda mechanisms: mechanisms.__setitem__("history_balance", balance(
             "batch_decay", decay=0.6, note="older batches keep 0.6^age relative sampling mass."))),
    "r25_a_hist_limited":
        ("R25 A1 single-factor arm: identical R6 mechanisms and budget, with older authorized batches "
         "capped at a frozen 35% total effective sampling share (explicit limited-history budget).",
         lambda mechanisms: mechanisms.__setitem__("history_balance", balance(
             "batch_decay", decay=1.0, share=0.35,
             note="history_share caps the non-newest batch mass at 0.35."))),
    "r25_a_gentle_weights":
        ("R25 A2 single-factor arm: identical R6 boundary-hard sampling, label smoothing and budget, "
         "with the inverse-sqrt class weight replaced by the gentler inverse fourth root (power 0.25).",
         lambda mechanisms: mechanisms["class_weights"].__setitem__(
             "formula", "inverse_sqrt_gentle")),
    "r25_a_uniform_weights":
        ("R25 A2 single-factor arm: identical R6 boundary-hard sampling, label smoothing and budget, "
         "with class weights removed (uniform weight 1.0) to isolate the rare-class upweighting.",
         lambda mechanisms: mechanisms["class_weights"].__setitem__("formula", "uniform")),
    "r25_a_boundary_soft":
        ("R25 A2 single-factor arm: identical R6 class weights, label smoothing and budget, with the "
         "boundary-hard temperature raised 0.5 -> 1.0 (softer hard-example emphasis).",
         lambda mechanisms: mechanisms["boundary_hard"].__setitem__("temperature", 1.0)),
    "r25_a_quota_mild":
        ("R25 A2 single-factor arm: identical R6 class weights, label smoothing and budget, with the "
         "frozen class4/class6 quota share reduced 0.34 -> 0.20.",
         lambda mechanisms: mechanisms["boundary_hard"].__setitem__(
             "quota_policy", "class46_mild")),
    "r25_a_raw_pool":
        ("R25 A2 single-factor arm: identical R6 class weights, label smoothing and budget, but the "
         "boundary-hard resample and class4/class6 quota are disabled so the full authorized FIT pool "
         "is used in its recorded distribution.",
         lambda mechanisms: mechanisms.__setitem__("raw_pool", True)),
    "r25_a_hist_limited_quota_mild":
        ("R25 A3 combination arm: the two independently validated A mechanisms combined unchanged - "
         "older authorized batches capped at 35% total sampling mass plus the milder class4/class6 "
         "quota share 0.20; every other R6 mechanism and the frozen budget are identical.",
         lambda mechanisms: (mechanisms.__setitem__("history_balance", balance(
             "batch_decay", decay=1.0, share=0.35,
             note="history_share caps the non-newest batch mass at 0.35.")),
             mechanisms["boundary_hard"].__setitem__("quota_policy", "class46_mild"))),
}


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    recipes = config["training_recipes"]
    base = recipes[BASE]
    for recipe_id, (description, mutate) in VARIANTS.items():
        recipe = copy.deepcopy(base)
        recipe["recipe_id"] = recipe_id
        recipe["description"] = description
        mutate(recipe["mechanisms"])
        if recipe_id == "r25_a_raw_pool":
            recipe["mechanisms"]["boundary_hard"]["enabled"] = False
        recipe["provenance"] = {**base["provenance"],
                                "r25_basis": ("R25 single-factor derivative of %s; only the change "
                                              "named in the description differs. Historical evidence "
                                              "numbers are not claimed as R25 results." % BASE),
                                "registered_at": "2026-11-23",
                                "scope": "A_SIMULATED"}
        recipes[recipe_id] = recipe
    CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("registered:", ", ".join(VARIANTS))


if __name__ == "__main__":
    main()
