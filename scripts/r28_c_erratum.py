"""R28-C erratum evidence: R27's C sqrt-family predictor was scored on the wrong scale.

R27's ``AuxBlendedModel.predict`` blended the main-MLP prediction with the *native*
family prediction and never applied the declared ``sqrt`` inverse transform, while
``build_candidate`` did apply it when it selected the blend weight.  For dataset B/A
the declared transform is ``identity`` so the two paths agreed; for dataset C the
declared transform is ``sqrt``, so every C candidate that attached a family was
scored at predict time on a mixed raw/sqrt scale (clean RMSE ~77-103 instead of
~50) and the production gate rejected every promotion of those candidates.

This script re-derives the evidence from the frozen R27 records and artifacts and
compares, on each round's clean audit rows:

* the legacy arithmetic (no inverse transform; what R27 recorded), and
* the fixed arithmetic (inverse transform then raw blend; what the frozen R28
  loader produces for the same artifact).

It never trains anything and never reads the locked terminal set.

Writes ``outputs/experiments/r28-c/erratum/r27-c-erratum.json``.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "platform_sdk"),
                str(ROOT / "platform_sdk/sdk"), str(ROOT / "scripts")]

import aux_family  # noqa: E402
from baselines.model import Model  # noqa: E402

R27 = ROOT / "outputs/experiments/r27-final-20261123"
CACHE = ROOT / "outputs/experiments/r28-c/screening/cache"
OUT = ROOT / "outputs/experiments/r28-c/erratum"
RUNS = ("E1f-C", "E2-C")
TASKS = {"E1f-C": "C", "E2-C": "C"}


def records(run):
    path = R27 / run / "rounds.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def candidate_artifact(run, number):
    matches = sorted(path for path in (R27 / run / "artifacts").iterdir()
                     if path.name.endswith("candidate-r%02d" % number))
    if not matches:
        raise SystemExit("missing candidate artifact %s round %d" % (run, number))
    return matches[0]


def nasa_score(error):
    return float(np.expm1(np.where(error < 0, -error / 13.0, error / 10.0)).sum())


def legacy_blend(main_prediction, native_family, weight):
    """R27 AuxBlendedModel.predict: raw blend of the native (sqrt-scale) family."""
    return (1.0 - weight) * main_prediction + weight * native_family


def fixed_blend(main_prediction, native_family, weight, transform, space):
    """Frozen R28 path: inverse transform, then the declared blend space."""
    family = aux_family.target_inverse(native_family, transform)
    return aux_family.blend(main_prediction, family, weight, space)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "zhixun.r28-c-erratum/1",
        "scope": "A_SIMULATED",
        "claim": "R27 AuxBlendedModel.predict did not apply the declared sqrt inverse "
                 "transform, so every C candidate with an attached sqrt-target numpy family "
                 "was scored on the wrong scale and every promotion of those candidates was "
                 "rejected by the production gate.",
        "runs": {},
        "unaffected": {
            "A-and-B-paths": "declared target_transform is 'identity' for A/B, so the legacy "
                             "and fixed arithmetic are identical (verified by reloading the "
                             "R27 E2-B/E1f-B/E1-B final artifacts: 636.599181 / 621.021796 / "
                             "655.315579); R27 E1-A/E1-B/E1-C use mode off and never load an "
                             "aux model.",
        },
    }
    for run in RUNS:
        per_round = []
        for row in records(run):
            record = row["decision"].get("r27") or {}
            if not record.get("attached"):
                per_round.append({"round": row["round"], "attached": False,
                                  "weight": record.get("weight")})
                continue
            number = row["round"]
            artifact = candidate_artifact(run, number)
            cache_meta = CACHE / f"task-{TASKS[run]}.r{number:02d}.json"
            cache_npz = CACHE / f"task-{TASKS[run]}.r{number:02d}.npz"
            if not (cache_meta.is_file() and cache_npz.is_file()):
                per_round.append({"round": number, "attached": True,
                                  "note": "screening cache missing; skipped"})
                continue
            arrays = np.load(cache_npz)
            x = np.asarray(arrays["x_clean"], dtype=np.float64)
            y = np.asarray(arrays["y_clean"], dtype=np.float64)
            declaration = json.loads((artifact / "aux_r27.json").read_text(encoding="utf-8"))
            backend = aux_family.get(declaration["family"])
            main_model = Model.load(artifact / "checkpoint.npz")
            family_model = backend.load(artifact)
            main_prediction = np.asarray(main_model.predict(x), dtype=np.float64)
            native_family = np.asarray(backend.predict(family_model, x), dtype=np.float64)
            weight = float(declaration["blend_weight"])
            transform = declaration.get("target_transform", "identity")
            space = declaration.get("blend_space", "raw")
            legacy = legacy_blend(main_prediction, native_family, weight)
            fixed = fixed_blend(main_prediction, native_family, weight, transform, space)
            recorded_candidate = (row["audit_clean"].get("candidate") or {})
            per_round.append({
                "round": number, "artifact": artifact.name, "attached": True,
                "weight": weight, "family": declaration["family"],
                "target_transform": transform, "blend_space": space,
                "declaration_sha256": "sha256:" + hashlib.sha256(
                    (artifact / "aux_r27.json").read_bytes()).hexdigest(),
                "recorded_candidate_rmse": recorded_candidate.get("rmse"),
                "legacy_predictor_rmse": float(np.sqrt(np.mean((legacy - y) ** 2))),
                "legacy_predictor_nasa": nasa_score(legacy - y),
                "fixed_predictor_rmse": float(np.sqrt(np.mean((fixed - y) ** 2))),
                "fixed_predictor_nasa": nasa_score(fixed - y),
            })
        payload["runs"][run] = per_round
        print("[erratum] %s: %d attached round(s) re-derived" %
              (run, sum(1 for item in per_round if item.get("attached"))), flush=True)
    target = OUT / "r27-c-erratum.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
                      encoding="utf-8")
    for run, per_round in payload["runs"].items():
        for item in per_round:
            if item.get("attached") and item.get("recorded_candidate_rmse") is not None:
                print("%s R%02d w=%.2f recorded=%.6f legacy=%.6f fixed=%.6f (nasa fixed %.3e)"
                      % (run, item["round"], item["weight"], item["recorded_candidate_rmse"],
                         item["legacy_predictor_rmse"], item["fixed_predictor_rmse"],
                         item["fixed_predictor_nasa"]), flush=True)
    print("[erratum] wrote %s" % target)


if __name__ == "__main__":
    main()
