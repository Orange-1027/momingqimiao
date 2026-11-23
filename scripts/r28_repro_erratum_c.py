"""R28 erratum verification: R27 C nested-family (sqrt target) predict-path bug.

R27 final runs trained the nested C family on ``sqrt(RUL)`` (``target_transform =
"sqrt"``) and the *selection* step squared the family predictions back to the
original scale (``build_candidate`` lines 284-287 in the R27-run
``platform_sdk/r27_aux.py``, sha256 f247b-endorsed version).  The *deployed*
``AuxBlendedModel.predict`` blended the raw family output (sqrt scale) with the
MLP (original scale) without inverting the transform, so every scored C
candidate was on a mixed/wrong scale.

This script independently replays that evidence read-only:

* reconstructs the frozen R20 round validation rows with the same protocol code;
* loads one R27 C candidate artifact (checkpoint + aux_r27.npz/json);
* scores it three ways:
    old   = the exact R27-run ``AuxBlendedModel.predict`` (extracted from
            git commit 9ca5235, imported as a standalone module);
    manual= (1-w)*main + w*family_raw               (what the bug does),
    fixed = (1-w)*main + w*square(max(family_raw,0)) (what the transform requires);
* compares ``old`` RMSE with the number recorded in the R27 rounds.jsonl and
  ``fixed`` with the module's own weight-selection record in host-state.

If old == recorded and fixed == selection-selected_metrics, the erratum is
confirmed: the negative R27 C nested-family result was produced by a broken
predict path, not by the model family.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "platform_sdk/sdk"), str(ROOT / "scripts"),
                str(ROOT / "platform_sdk"), str(ROOT / "src")]

from run_r20_replay import Protocol, sha  # noqa: E402
from baselines.data import read_dataset  # noqa: E402
from baselines.model import Model  # noqa: E402
import numpy_family  # noqa: E402

R27_AUX_COMMIT = "9ca5235"


def load_json(path):
    return json.loads(Path(path).read_bytes())


def read_rows(folder):
    return [json.loads(line) for line in
            (Path(folder) / "rounds.jsonl").read_bytes().splitlines() if line.strip()]


def rmse(prediction, expected):
    prediction = np.asarray(prediction, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return float(np.sqrt(np.mean((prediction - expected) ** 2)))


def mae(prediction, expected):
    prediction = np.asarray(prediction, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    return float(np.mean(np.abs(prediction - expected)))


def extract_r27_aux(destination):
    """Write the exact R27-run r27_aux.py bytes (git 9ca5235) and import it."""
    import subprocess
    raw = subprocess.run(["git", "show", "%s:platform_sdk/r27_aux.py" % R27_AUX_COMMIT],
                         cwd=str(ROOT), capture_output=True, check=True).stdout
    destination.write_bytes(raw)
    spec = importlib.util.spec_from_file_location("r27_aux_9ca5235", destination)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.R27_RUN_SHA256 = sha(destination)
    return module


def validation_rows_for_rounds(protocol_dir, baseline, data_dir, workdir, rounds):
    """Rebuild the frozen R20 public validation file for each requested round."""
    protocol = Protocol(protocol_dir, "high_utilization", "C", baseline, data_dir)
    paths = {}
    for number in range(1, max(rounds) + 1):
        directory = workdir / ("round-%02d" % number)
        round_paths, _evidence = protocol.project(number, directory)
        if number in rounds:
            paths[number] = Path(round_paths["validation"])
        else:
            shutil.rmtree(directory, ignore_errors=True)
    return paths


def score_round(run_dir, dataset_round, validation_path, candidate_id, parent_checkpoint, old_aux):
    rows = read_rows(run_dir)
    record = rows[dataset_round - 1]
    artifact_dir = Path(run_dir) / "artifacts" / candidate_id
    checkpoint = artifact_dir / "checkpoint.npz"
    declaration = load_json(artifact_dir / "aux_r27.json")
    family_model = numpy_family.load_family(artifact_dir / "aux_r27.npz")

    main_model = Model.load(checkpoint)
    main_predictions = np.asarray(main_model.predict(
        read_dataset(validation_path, main_model.meta["task"],
                     main_model.meta["classes"], main_model.meta["paths"])["x"]),
        dtype=np.float64)
    data = read_dataset(validation_path, main_model.meta["task"],
                        main_model.meta["classes"], main_model.meta["paths"])
    expected = np.asarray(data["y"], dtype=np.float64)
    feature_x = np.asarray(data["x"], dtype=np.float64)
    main_predictions = np.asarray(main_model.predict(feature_x), dtype=np.float64)
    weight = float(declaration.get("blend_weight") or 0.0)
    target_transform = declaration.get("target_transform")

    raw_family = np.asarray(numpy_family.predict_family(family_model, feature_x),
                            dtype=np.float64)
    manual_old = (1.0 - weight) * main_predictions + weight * raw_family
    manual_fixed = ((1.0 - weight) * main_predictions
                    + weight * np.square(np.maximum(raw_family, 0.0)))

    # 1) score with the exact R27-run module code (the buggy bytes).
    old_model = old_aux.load_checkpoint_predictor(checkpoint)
    old_prediction = np.asarray(old_model.predict(feature_x), dtype=np.float64)

    # 2) parent score for sanity (parent is the initial checkpoint for E1f-C).
    parent_model = Model.load(parent_checkpoint)
    parent_prediction = np.asarray(parent_model.predict(feature_x), dtype=np.float64)

    selection = None
    host_decision = (Path(run_dir) / "host-state" / ("round-%02d" % dataset_round)
                     / ("C-r%02d" % dataset_round) / "decision.json")
    if host_decision.exists():
        selection = (load_json(host_decision).get("r27") or {}).get("selection")

    result = {
        "dataset_round": dataset_round,
        "candidate_id": candidate_id,
        "checkpoint_sha256": sha(checkpoint),
        "aux_declaration": {key: declaration.get(key) for key in
                            ("family", "blend_weight", "target_transform", "attached",
                             "train_rows", "validation_rows")},
        "validation": {"rows": int(len(expected)),
                       "y_min": float(expected.min()), "y_max": float(expected.max()),
                       "y_mean": float(expected.mean())},
        "prediction_stats": {
            "main": {"min": float(main_predictions.min()), "mean": float(main_predictions.mean()),
                     "max": float(main_predictions.max())},
            "family_raw": {"min": float(raw_family.min()), "mean": float(raw_family.mean()),
                           "max": float(raw_family.max())},
            "old_aux_model": {"min": float(old_prediction.min()),
                              "mean": float(old_prediction.mean()),
                              "max": float(old_prediction.max())},
            "manual_fixed": {"min": float(manual_fixed.min()),
                             "mean": float(manual_fixed.mean()),
                             "max": float(manual_fixed.max())},
        },
        "scores": {
            "main_only_rmse": rmse(main_predictions, expected),
            "main_only_mae": mae(main_predictions, expected),
            "parent_only_rmse": rmse(parent_prediction, expected),
            "family_raw_only_rmse": rmse(raw_family, expected),
            "family_squared_only_rmse": rmse(np.square(np.maximum(raw_family, 0.0)), expected),
            "old_buggy_predict_rmse": rmse(old_prediction, expected),
            "old_buggy_predict_mae": mae(old_prediction, expected),
            "manual_old_formula_rmse": rmse(manual_old, expected),
            "manual_fixed_formula_rmse": rmse(manual_fixed, expected),
            "manual_fixed_formula_mae": mae(manual_fixed, expected),
        },
        "recorded": {
            "public_parent_rmse": (record["public"].get("parent") or {}).get("rmse"),
            "public_candidate_rmse": (record["public"].get("candidate") or {}).get("rmse"),
            "public_selected_rmse": (record["public"].get("selected") or {}).get("rmse"),
            "selection_main_rmse": ((selection or {}).get("main") or {}).get("rmse"),
            "selection_family_rmse": ((selection or {}).get("family") or {}).get("rmse"),
            "selection_selected_weight": (selection or {}).get("selected_weight"),
            "selection_selected_rmse": ((selection or {}).get("selected_metrics") or {}).get("rmse"),
        },
    }
    scores, recorded = result["scores"], result["recorded"]
    selection_metrics_trimmed = (selection is not None
                                 and selection.get("selected_metrics") is None)
    result["selection_metrics_trimmed_from_host_state"] = selection_metrics_trimmed
    result["checks"] = {
        "parent_rmse_matches_recorded": abs(scores["parent_only_rmse"]
                                            - (recorded["public_parent_rmse"] or -1)) < 1e-9,
        "old_buggy_predict_matches_recorded_candidate": abs(
            scores["old_buggy_predict_rmse"]
            - (recorded["public_candidate_rmse"] or -1)) < 1e-9,
        "manual_old_formula_matches_old_model": abs(
            scores["manual_old_formula_rmse"] - scores["old_buggy_predict_rmse"]) < 1e-9,
        "selection_main_matches_main_only": recorded["selection_main_rmse"] is not None and abs(
            scores["main_only_rmse"] - recorded["selection_main_rmse"]) < 1e-9,
        "selection_family_matches_squared_family": (
            recorded["selection_family_rmse"] is not None and abs(
                scores["family_squared_only_rmse"] - recorded["selection_family_rmse"]) < 1e-9),
        "selection_selected_matches_fixed_formula": (
            None if selection_metrics_trimmed else (
                recorded["selection_selected_rmse"] is not None and abs(
                    scores["manual_fixed_formula_rmse"]
                    - recorded["selection_selected_rmse"]) < 1e-9)),
    }
    return result


def main(args):
    run_dir = Path(args.r27_root) / args.arm
    work_root = Path(args.workdir)
    work_root.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(work_root / "projections", ignore_errors=True)
    aux_path = work_root / "r27_aux_9ca5235.py"
    old_aux = extract_r27_aux(aux_path)
    initial = run_dir / "initial" / "checkpoint.npz"
    rounds = [int(item) for item in args.rounds.split(",")]
    validation_paths = validation_rows_for_rounds(
        Path(args.protocol_dir), Path(args.baseline), Path(args.data),
        work_root / "projections", rounds)
    payload = {"schema": "zhixun.r28-erratum-c-sqrt/1", "arm": args.arm,
               "r27_run_dir": str(run_dir),
               "r27_aux_commit": R27_AUX_COMMIT,
               "r27_aux_sha256": old_aux.R27_RUN_SHA256,
               "rounds": []}
    for number in rounds:
        rows = read_rows(run_dir)
        record = rows[number - 1]
        candidate_id = record["decision"].get("candidate_artifact_id")
        if not candidate_id:
            payload["rounds"].append({"dataset_round": number, "issue": "no candidate id"})
            continue
        payload["rounds"].append(score_round(run_dir, number, validation_paths[number],
                                             candidate_id, initial, old_aux))
    shutil.rmtree(work_root / "projections", ignore_errors=True)
    output = Path(args.json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    for item in payload["rounds"]:
        if "issue" in item:
            print(item)
            continue
        scores, recorded = item["scores"], item["recorded"]
        print("R%d %s w=%.2f transform=%s"
              % (item["dataset_round"], item["aux_declaration"]["family"],
                 item["aux_declaration"]["blend_weight"],
                 item["aux_declaration"]["target_transform"]))
        print("   recorded candidate rmse=%.12f | old buggy predict rmse=%.12f | match=%s"
              % (recorded["public_candidate_rmse"] or float("nan"),
                 scores["old_buggy_predict_rmse"],
                 item["checks"]["old_buggy_predict_matches_recorded_candidate"]))
        print("   selection selected_metrics rmse=%s | fixed blend rmse=%.12f | match=%s"
              % (recorded["selection_selected_rmse"],
                 scores["manual_fixed_formula_rmse"],
                 item["checks"]["selection_selected_matches_fixed_formula"]))
        print("   main-only rmse=%.6f | parent rmse=%.6f (recorded parent %.6f)"
              % (scores["main_only_rmse"], scores["parent_only_rmse"],
                 recorded["public_parent_rmse"] or float("nan")))
        print("   family raw-only rmse=%.6f | family squared-only rmse=%.6f"
              % (scores["family_raw_only_rmse"], scores["family_squared_only_rmse"]))
        print("   prediction means: main=%.3f raw_family=%.3f old_mix=%.3f fixed_mix=%.3f"
              % (item["prediction_stats"]["main"]["mean"],
                 item["prediction_stats"]["family_raw"]["mean"],
                 item["prediction_stats"]["old_aux_model"]["mean"],
                 item["prediction_stats"]["manual_fixed"]["mean"]))
        failed = [name for name, value in item["checks"].items() if value is False]
        print("   checks failed:", failed if failed else "none",
          "| selected_metrics trimmed from host state:",
          item.get("selection_metrics_trimmed_from_host_state"))
    print("wrote", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r27-root", type=Path,
                        default=Path("outputs/experiments/r27-final-20261123"))
    parser.add_argument("--arm", default="E1f-C")
    parser.add_argument("--rounds", default="1,10")
    parser.add_argument("--protocol-dir", type=Path,
                        default=Path("configs/data_protocols/r20-frozen-v2"))
    parser.add_argument("--baseline", type=Path,
                        default=Path(r"D:\Users\1713810750\北京市“人工智能+”创新赛\baseline"))
    parser.add_argument("--data", type=Path,
                        default=Path(r"D:\Users\1713810750\北京市“人工智能+”创新赛\数据集"))
    parser.add_argument("--workdir", type=Path,
                        default=Path("outputs/experiments/r28-repro/_erratum-tmp"))
    parser.add_argument("--json", type=Path,
                        default=Path("outputs/experiments/r28-repro/erratum-c-sqrt.json"))
    main(parser.parse_args())
