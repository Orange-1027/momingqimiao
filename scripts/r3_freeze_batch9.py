"""Build R3 identities solely from explicit Batch3–8 evidence paths."""
from pathlib import Path
import numpy as np

from r3_batch9 import (ROOT, FREEZE, environment, models, read, sha, metrics,
                       json_value, write_once, Model)

OUT = ROOT / "outputs/experiments/r3-20261118"
RUNS = ROOT / "outputs/experiments/d5r13/gas-perf/runs"
REPLAY = ROOT / "outputs/experiments/r2b-20261118/replay"
EVENT = "gas-mlp-dev-06"


def load(p):
    return json_value(read(p))


def relative(p):
    return Path(p).relative_to(ROOT).as_posix()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FREEZE.parent.mkdir(parents=True, exist_ok=True)
    fair = load(REPLAY / "fair-arms-results.json")
    h1 = fair["arms"]["H1"]
    h2 = fair["arms"]["H2"]
    specs, provenance, parity = {}, {}, {}
    files = {ROOT / name for name in ("scripts/r3_batch9.py", "scripts/r3_freeze_batch9.py",
             "scripts/r3_batch9_custody.py", "src/zhixun_engine/tasks/gas/dataset.py",
             "platform_sdk/baselines/__init__.py", "platform_sdk/baselines/data.py",
             "platform_sdk/baselines/model.py", "configs/data_splits/gas_e0e2_mlp_full_r5.json")}
    files.add(REPLAY / "fair-arms-results.json")
    reference_fit = {}
    for arm, suffix in (("R6", "R6-boundary-hard"), ("A0", "A0-control-S1")):
        run = RUNS / f"r13-gas-{suffix}"
        result_path = run / "result.json"
        result = load(result_path)
        event = result["per_event"][-1]
        live = result["arms"]["E2"]
        candidate = live["meta"]["candidate_id"]
        checkpoint = Path(live["artifact_path"])
        digest = sha(read(checkpoint))
        assert digest == result["live_arm_sha256"]["E2"] == event["E2_model_sha256"] == live["sha256"]
        assert event["event_id"] == EVENT and event["decision"] == "KEEP" and not result["rollbacks"]
        assert result["promotions"][-1]["candidate_id"] == candidate
        assert result["promotions"][-1]["to_sha256"] == digest
        assert result["promotions"][-1]["effective_event_id"] <= EVENT
        seal_path = run / "seals/E2" / f"seal-{EVENT}-E2-{digest[:12]}.json"
        seal = load(seal_path)
        assert seal["model_sha256"] == digest
        calibration = {"format": "contest.prior-boost.v1", **live["meta"]["predict_calibration"]}
        assert Model.load(checkpoint).meta.get("predict_calibration") is None
        assert live["meta"]["predict_calibration"] == result["candidates"][candidate]["meta"]["predict_calibration"]
        specs[arm] = {"checkpoint": relative(checkpoint), "steps": live["digests"]["expected_steps_after"],
                      "calibration": calibration, "calibration_location": "external"}
        files.update((checkpoint, result_path, seal_path, Path(result["config_path"]),
                      run / "decisions" / f"{EVENT}.json"))
        provenance[arm] = {"candidate": candidate, "checkpoint_sha256": digest,
                           "effective_from": result["promotions"][-1]["effective_event_id"],
                           "budget": result["budget"],
                           "batch8_macro_f1": event["E2_primary"],
                           "rejected_candidates": [k for k, v in result["candidates"].items()
                                                   if v["gate_decision"] == "REJECT"]}
        fit_chain = []
        for v in result["candidates"].values():
            manifest_path = run / v["fit_manifest_path"]
            report_path = Path(v["artifact_path"]).with_name("worker_report.json")
            report = load(report_path)
            fit_chain.append({"fit_ids_sha256": load(manifest_path)["sample_ids_sha256"],
                              "fit_rows": v["fit_manifest_total_rows"],
                              "initial_steps": report["steps_before"],
                              "final_steps": report["steps_after"],
                              "epochs": report["epochs"], "learning_rate": report["learning_rate"],
                              "batch_size": report["batch_size"]})
            files.update((manifest_path, report_path))
        reference_fit[arm] = fit_chain
    hc = h1["candidates"][h1["final_incumbent"]]
    hp = Path(hc["checkpoint_path"])
    he = h1["per_event"][-1]
    hh = sha(read(hp))
    assert he["event_id"] == EVENT and he["incumbent_arm"] == h1["final_incumbent"] == "H1-cand1"
    assert hh == hc["checkpoint_sha256"] == he["incumbent_checkpoint_sha256"]
    assert Model.load(hp).meta.get("predict_calibration") is None
    assert h1["budget"]["epochs"] == 5 and h1["budget"]["learning_rate"] == .003
    for i, (c1, c2) in enumerate(zip(h1["candidates"].values(), h2["candidates"].values())):
        for field in ("epochs", "learning_rate", "initial_steps", "final_steps"):
            assert c1[field] == c2[field]
        prefix_free = lambda s: s.removeprefix("sha256:")
        assert prefix_free(c1["history_fit"]["merged_ids_sha256"]) == prefix_free(c2["history_fit"]["merged_ids_sha256"])
        for arm in ("R6", "A0"):
            ref = reference_fit[arm][i]
            assert (ref["epochs"], ref["learning_rate"], ref["batch_size"]) == (5, .003, 128)
            assert prefix_free(ref["fit_ids_sha256"]) == prefix_free(c1["history_fit"]["merged_ids_sha256"])
            assert (ref["initial_steps"], ref["final_steps"]) == (c1["initial_steps"], c1["final_steps"])
    files.update((hp, hp.with_name("training.json")))
    specs["H1"] = {"checkpoint": relative(hp), "steps": hc["final_steps"],
                   "calibration": None, "calibration_location": "none"}
    provenance["H1"] = {"candidate": h1["final_incumbent"], "checkpoint_sha256": hh,
                        "budget": h1["budget"], "effective_from": "gas-mlp-dev-03",
                        "rejected_candidates": ["H1-cand2", "H1-cand3"],
                        "batch8_macro_f1": he["macro_f1_fixed6"]}
    loaded = Model.load(hp)
    config = {
        "schema": "zhixun.r3.batch9.v1", "run_id": "R3-BATCH9-FROZEN-20261118",
        "data_release": "LOCKED", "excluded": ["Batch10"],
        "expected_rows": 470, "environment": environment(), "models": specs,
        "class_order": loaded.meta["classes"], "feature_paths": loaded.meta["paths"],
        "input_contract": {"encoding": "UTF-8 JSONL", "feature_keys": ["id", "features"],
                           "label_keys": ["id", "label"], "dense_dimension": 128,
                           "order": "original row order and source feature index 1..128",
                           "missing_feature": "reject", "label_mapping": "1-based in class_order",
                           "join": "one-to-one by opaque custodian sample ID"},
        "statistics": {"primary": "R6-H1 paired fixed6 Macro-F1", "secondary": "Accuracy",
                       "bootstrap": "paired row bootstrap stratified by true class",
                       "uncertainty_scope": "single-batch conditional row-level interval",
                       "ties": "first class in frozen order", "zero_f1_denominator": 0},
        "decision": {"min_total": 100, "min_true_support": [20, 10, 10, 20, 10, 20],
                     "min_r6_predicted_support": 10, "min_delta_h1": .005,
                     "max_accuracy_drop": .02, "max_recall_1_drop": .10,
                     "max_recall_4_drop": .05, "min_precision_4": .25, "min_precision_6": .25,
                     "max_precision_4_drop": .10, "max_precision_6_drop": .10,
                     "max_worst_f1_drop": .05, "bootstrap_seed": 20261118, "bootstrap_draws": 10000},
        "files": {relative(p): sha(read(p)) for p in sorted(files)},
    }
    for arm, model in models(config).items():
        source = RUNS / ("r13-gas-A0-control-S1" if arm == "A0" else "r13-gas-R6-boundary-hard")
        data = load(source / "work/released" / f"{EVENT}.json")
        x = np.asarray(data["features"], dtype=np.float64)
        y = np.asarray(data["labels"], dtype=np.int64)
        p = model.predict(x)
        pred = p.argmax(axis=1) + 1
        got = metrics(y, pred)
        assert abs(got["fixed6_macro_f1"] - provenance[arm]["batch8_macro_f1"]) < 1e-12
        parity[arm] = {"rows": len(x), "fixed6": got["fixed6_macro_f1"],
                       "accuracy": got["accuracy"], "repeated_prediction_equal": bool(np.array_equal(p, model.predict(x)))}
        assert parity[arm]["repeated_prediction_equal"]
        if arm != "H1":
            digest = provenance[arm]["checkpoint_sha256"]
            seal = load(source / "seals/E2" / f"seal-{EVENT}-E2-{digest[:12]}.json")
            delta = float(np.max(np.abs(p - seal["probabilities"])))
            assert np.array_equal(pred, seal["values"]) and delta < 1e-12
            parity[arm]["seal_argmax_exact"] = True
            parity[arm]["max_abs_probability_delta"] = delta
        else:
            assert abs(got["accuracy"] - he["accuracy"]) < 1e-12
    write_once(FREEZE, config)
    write_once(OUT / "batch9-model-identity.json", {
        "preregistration_sha256": sha(read(FREEZE)), "models": provenance,
        "candidate_fit_chain": reference_fit, "batch8_only_predictor_parity": parity,
        "data_access": "Batch9/10 locked", "training_executed": False,
    })
    print(sha(read(FREEZE)))


if __name__ == "__main__":
    main()
