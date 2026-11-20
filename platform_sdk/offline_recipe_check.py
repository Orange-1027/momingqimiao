"""Image-level acceptance of the opt-in gas R6 recipe (second round).

Runs the real image (4 vCPU / 8 GiB / no network / read-only root) against the
same local workspace-v2 host stub used by ``offline_smoke.py`` and checks:

1. the image default recipe is still ``legacy`` (env unset -> default source);
2. an A round with ``CONTEST_GAS_RECIPE=r6_boundary_hard`` trains a candidate
   from the host parent, records the frozen-recipe evidence and keeps the
   unchanged public guard (it may legitimately reject: the recipe is under test);
3. the calibrated checkpoint metadata is internally consistent (boost/prior);
4. the real ``predict`` entry applies the calibration, is deterministic across
   two runs and matches the host-side calibrated model within tolerance;
5. a second identical round produces the same candidate bytes (deterministic
   continuation from the same parent);
6. a ``legacy`` round in the same image still trains the unchanged round-1
   candidate (no recipe evidence, no calibration key).

Evidence class stays ``LOCAL_OFFLINE_HOST_STUB``: no platform/Gateway contact.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "sdk"))
import offline_smoke as smoke  # noqa: E402
from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model, checkpoint_digest  # noqa: E402
from baselines.train import (build_calibration, classification_detail, metrics,  # noqa: E402
                             replay_fit_indices, select_recipe)

BASELINE_PACKAGE = smoke.PACKAGES["A"]
RECIPE_ENV = "CONTEST_GAS_RECIPE"


def digest_bytes(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def container_default_recipe(image):
    command = ["docker", "run", "--rm", "--network", "none", "--read-only",
               "--entrypoint", "python3", image, "-c",
               "import os;print(os.environ.get('CONTEST_GAS_RECIPE'))"]
    import subprocess
    output = subprocess.check_output(command, text=True).strip()
    return output


def calibration_expectation(recipe, fit_labels):
    """Expected calibration from the frozen recipe and the *resampled* FIT labels.

    The class46 quota fixes the per-class sample counts, so the calibration prior
    is deterministic even if the parent probabilities differ by numpy build.
    """
    by_class = {label: [] for label in range(6)}
    for index, label in enumerate(fit_labels.tolist()):
        by_class[int(label)].append(index)
    selected = replay_fit_indices(by_class, recipe["mechanisms"]["boundary_hard"]["quota_policy"])
    selected_labels = np.asarray([int(fit_labels[index]) for index in selected], dtype=np.int64)
    return build_calibration(selected_labels, recipe["mechanisms"].get("calibration"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--image", default="zhixun-r11-sdk:round2-gas-r6")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise SystemExit("refusing to overwrite existing evidence: %s" % output)
    package = args.baseline / BASELINE_PACKAGE
    validation = package / "public" / "validation.jsonl"
    train_path = package / "public" / "train.jsonl"
    classes = smoke.dataset_classes("A")
    recipe = select_recipe(json.loads((HERE / "baselines" / "configs" / "A.json").read_text(encoding="utf-8")),
                           "r6_boundary_hard")
    checks = []
    result = {"format": "r2.gas-recipe-image-check/1", "image": args.image,
              "evidence_class": smoke.EVIDENCE_CLASS, "platform_contacted": False,
              "real_model_calls": 0, "docker_run_options": smoke.BASE_RUN,
              "docker_run_options_summary": smoke.RUN_LIMITS,
              "checks": checks}

    def check(name, condition, detail=None):
        checks.append({"name": name, "passed": bool(condition),
                       "detail": detail if detail is not None else None})
        if not condition:
            raise AssertionError("image check failed: %s (%r)" % (name, detail))

    describe, = smoke.execute([args.image, "describe"])
    result["describe"] = describe
    check("protocol", describe.get("protocol") == smoke.PROTOCOL, describe)
    result["image_identity"] = smoke.docker_image_identity(args.image)
    result["container_env_default_recipe"] = container_default_recipe(args.image)
    check("image_default_recipe_unset",
          result["container_env_default_recipe"] in ("", "None"),
          result["container_env_default_recipe"])

    with tempfile.TemporaryDirectory(prefix="r2-gas-recipe-host-") as directory:
        scratch = Path(directory)
        stderr_root = scratch / "stderr"
        stderr_root.mkdir()
        # --- legacy round in the same image ------------------------------------
        legacy_scratch = scratch / "legacy"
        legacy_scratch.mkdir()
        (legacy_scratch / "round-1").mkdir()
        baseline_id, legacy_artifacts = smoke.initial_artifact(package, legacy_scratch, "A")
        legacy_result, _ = smoke.round_trip(
            args.image, "A", 1, 512, validation, train_path, legacy_scratch / "round-1",
            baseline_id, legacy_artifacts, [], (None, ""), '{"action":"KEEP"}', baseline_id,
            None, stderr_root / "legacy-01.stderr.jsonl", score_via_prediction=True)
        legacy_decision = json.loads(
            (legacy_scratch / "round-1" / "state" / "A-r01" / "decision.json").read_text(encoding="utf-8"))
        legacy_candidate = legacy_artifacts[f"local-A-candidate-1"][0]
        legacy_model = Model.load(legacy_candidate)
        result["legacy"] = {
            "round_policy": legacy_result["round_policy"],
            "checkpoint_sha256": checkpoint_digest(legacy_candidate),
            "steps": [legacy_decision["initial_steps"], legacy_decision["final_steps"]],
            "calibration_present": legacy_model.meta.get("predict_calibration") is not None,
            "recipe_evidence_present": "recipe_evidence" in legacy_decision,
            "guard_passed": legacy_decision["deterministic_guard_passed"],
        }
        check("legacy_effective_recipe_default", legacy_result["round_policy"].get("gas_recipe") == "legacy",
              legacy_result["round_policy"])
        check("legacy_recipe_evidence_absent",
              "recipe_evidence" not in legacy_decision and "training_recipe" not in legacy_decision["policy"])
        check("legacy_no_calibration", legacy_model.meta.get("predict_calibration") is None)
        check("legacy_steps", legacy_decision["final_steps"] - legacy_decision["initial_steps"] == 4,
              legacy_decision["final_steps"])

        # --- two identical recipe rounds from the same parent ------------------
        recipe_scratch = scratch / "recipe"
        recipe_scratch.mkdir()
        parent_id, artifacts = smoke.initial_artifact(package, recipe_scratch, "A")
        history, state = [], (None, "")
        observed = []
        for index in (1, 2):
            root = recipe_scratch / f"round-{index}"
            root.mkdir()
            parent = artifacts[parent_id][0]
            observed_round, state = smoke.round_trip(
                args.image, "A", index, 512, validation, train_path, root, parent_id,
                artifacts, history, state, '{"action":"KEEP"}', parent_id, None,
                stderr_root / f"recipe-{index:02d}.stderr.jsonl", score_via_prediction=True,
                gas_recipe="r6_boundary_hard")
            decision = json.loads(
                (root / "state" / f"A-r{index:02d}" / "decision.json").read_text(encoding="utf-8"))
            candidate = artifacts[f"local-A-candidate-{index}"][0]
            observed_round["candidate_path"] = candidate
            observed_round["decision"] = decision
            observed.append(observed_round)
        first, second = observed
        d1, d2 = first["decision"], second["decision"]
        c1, c2 = first["candidate_path"], second["candidate_path"]
        result["recipe_round_1"] = {
            "round_policy": first["round_policy"],
            "checkpoint_sha256": checkpoint_digest(c1),
            "steps": [d1["initial_steps"], d1["final_steps"]],
            "guard_passed": d1["deterministic_guard_passed"],
            "guard_reason": d1["candidate_guard_reason"],
            "recipe": d1.get("training_recipe"),
            "recipe_evidence_keys": sorted((d1.get("recipe_evidence") or {}).keys()),
        }
        result["recipe_round_2"] = {
            "checkpoint_sha256": checkpoint_digest(c2),
            "steps": [d2["initial_steps"], d2["final_steps"]],
            "inheritance_status": (d2.get("lineage") or {}).get("inheritance", {}).get("status"),
            "recipe": d2.get("training_recipe"),
        }
        check("recipe_effective_env", first["round_policy"].get("gas_recipe") == "r6_boundary_hard"
              and first["round_policy"].get("gas_recipe_source") == "env", first["round_policy"])
        check("recipe_applied_A", (d1.get("training_recipe") or {}).get("applied") is True,
              d1.get("training_recipe"))
        evidence = d1.get("recipe_evidence") or {}
        check("recipe_evidence_identity",
              (evidence.get("identity") or {}).get("recipe_id") == "r6_boundary_hard"
              and (evidence.get("identity") or {}).get("budget", {}).get("epochs") == 5,
              evidence.get("identity"))
        check("recipe_budget_steps", d1["final_steps"] - d1["initial_steps"] == 20, d1["final_steps"])
        model = Model.load(c1)
        calibration = model.meta.get("predict_calibration")
        expected = calibration_expectation(recipe, np.asarray(
            [classes.index(row["answer"]) for row in smoke.read_jsonl(train_path)], dtype=np.int64))
        check("calibration_present", calibration is not None)
        check("calibration_matches_frozen_recipe",
              calibration is not None
              and [float(v) for v in calibration["boost"]] == [float(v) for v in expected["boost"]]
              and [float(v) for v in calibration["fit_prior"]] == [float(v) for v in expected["fit_prior"]],
              {"candidate": (calibration or {}).get("boost"),
               "expected": expected["boost"]})
        detail = classification_detail(model, read_dataset(validation, "classification", classes))
        check("guard_is_conservative",
              d1["deterministic_guard_passed"] is False
              and d1["candidate_guard_reason"] in ("public_guard_rejected", "host_local_metrics_disagree"),
              {"guard": d1["deterministic_guard_passed"],
               "reason": d1["candidate_guard_reason"]})
        check("recipe_deterministic_same_parent",
              checkpoint_digest(c1) == checkpoint_digest(c2),
              {"first": checkpoint_digest(c1), "second": checkpoint_digest(c2)})
        check("recipe_inheritance_match",
              (d2.get("lineage") or {}).get("inheritance", {}).get("status") == smoke.MATCH,
              (d2.get("lineage") or {}).get("inheritance"))

        # --- predict entry: calibration applied, deterministic, parseable ------
        receipt = artifacts[f"local-A-candidate-1"][1]
        records, consistency = smoke.predict_consistency(
            args.image, "A", c1, validation, "local-A-candidate-1", receipt["artifact"], limit=40)
        image_scores = smoke.predict_scores(
            args.image, "A", c1, validation, "local-A-candidate-1", receipt["artifact"])[0]
        host_rows = smoke.read_jsonl(validation)
        host_model = Model.load(c1)
        host_calibrated = metrics(host_model, read_dataset(validation, "classification", classes))
        raw_model = Model.load(c1)
        raw_model.meta.pop("predict_calibration", None)
        raw_model.validate()
        raw_scores = metrics(raw_model, read_dataset(validation, "classification", classes))
        argmax_image = [classes.index(max(row["outputs"], key=lambda item: item["score"])["label"])
                        for row in records]
        argmax_host = host_model.predict(
            read_dataset(validation, "classification", classes)["x"]).argmax(axis=1)
        result["predict"] = {
            "consistency": consistency,
            "image_public_scores": image_scores,
            "host_calibrated_scores": host_calibrated,
            "host_raw_scores": raw_scores,
            "argmax_agreement_on_40_rows": int(np.sum(np.asarray(argmax_image) == argmax_host[:len(argmax_image)])),
            "rows": len(argmax_image),
            "calibration_changed_argmax_rows": int(np.sum(raw_model.predict(
                read_dataset(validation, "classification", classes)["x"]).argmax(axis=1) != argmax_host)),
            "validation_detail": detail,
        }
        check("predict_consistency", consistency["passed"] is True)
        check("image_predict_matches_host_calibrated",
              abs(image_scores["macro_f1"] - host_calibrated["macro_f1"]) <= 1e-9
              and abs(image_scores["accuracy"] - host_calibrated["accuracy"]) <= 1e-9,
              {"image": image_scores, "host": host_calibrated})
        check("image_predict_not_raw_model",
              abs(image_scores["macro_f1"] - raw_scores["macro_f1"]) > 1e-6,
              {"image": image_scores, "raw": raw_scores})
        check("image_argmax_agreement", result["predict"]["argmax_agreement_on_40_rows"] == len(argmax_image),
              result["predict"]["argmax_agreement_on_40_rows"])

    result["passed"] = all(item["passed"] for item in checks)
    result["checks_total"] = len(checks)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({"passed": result["passed"], "checks": len(checks),
                      "recipe_round_1": result["recipe_round_1"],
                      "recipe_round_2": result["recipe_round_2"]},
                     ensure_ascii=False, indent=1))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
