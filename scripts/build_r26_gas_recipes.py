"""Register the frozen R26 gas single-factor recipes in A.json.

Every variant is the selected R25 ``r25_a_hist_limited`` recipe with exactly one
frozen change (history share, history decay or the class4/6 quota share).  The
generator is deterministic and idempotent and never touches the R6 or R25 entries.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "platform_sdk/baselines/configs/A.json"
BASE = "r25_a_hist_limited"
CAUSAL = ("only this round's authorized cumulative FIT pool and the current official "
          "parent are used; no validation/test labels, no future release, no external file")


def main():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    recipes = config["training_recipes"]
    base = recipes[BASE]
    variants = {
        "r26_a_hist_share50": (
            "R26 A single-factor arm: R25 hist_limited with the historical sampling-share "
            "cap raised 0.35 -> 0.50 (more old-batch protection).",
            lambda mechanisms: mechanisms["history_balance"].update(history_share=0.50)),
        "r26_a_hist_share65": (
            "R26 A single-factor arm: R25 hist_limited with the historical sampling-share "
            "cap raised 0.35 -> 0.65 (strong old-batch protection).",
            lambda mechanisms: mechanisms["history_balance"].update(history_share=0.65)),
        "r26_a_hist_share25": (
            "R26 A single-factor arm: R25 hist_limited with the historical sampling-share "
            "cap lowered 0.35 -> 0.25 (leaner history budget).",
            lambda mechanisms: mechanisms["history_balance"].update(history_share=0.25)),
        "r26_a_hist_decay09": (
            "R26 A single-factor arm: R25 hist_limited with the history decay set to 0.9 "
            "(cap 0.35 kept; slightly favours newer batches inside the cap).",
            lambda mechanisms: mechanisms["history_balance"].update(decay=0.9)),
        "r26_a_quota27": (
            "R26 A single-factor arm: R25 hist_limited with the class4/6 quota share moved "
            "0.34 -> 0.27 (intermediate between the frozen R6 0.34 and R25 mild 0.20).",
            lambda mechanisms: mechanisms["boundary_hard"].update(quota_policy="class46_mid")),
    }
    for recipe_id, (description, mutate) in variants.items():
        recipe = copy.deepcopy(base)
        recipe["recipe_id"] = recipe_id
        recipe["description"] = description
        mutate(recipe["mechanisms"])
        recipe["provenance"] = {**base["provenance"],
                                "r26_basis": ("R26 single-factor derivative of %s; only the change "
                                              "named in the description differs. No R26 result is "
                                              "claimed from historical evidence." % BASE),
                                "registered_at": "2026-11-23",
                                "scope": "A_SIMULATED"}
        recipes[recipe_id] = recipe
    CONFIG.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("registered:", ", ".join(variants))


if __name__ == "__main__":
    main()
