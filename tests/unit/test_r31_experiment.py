import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from baselines import r31_experiment as pilot
import r27_aux
from round_decision import candidate_guard


def test_candidate_beating_main_cannot_displace_better_incumbent(tmp_path, monkeypatch):
    checkpoint = tmp_path / "checkpoint.npz"
    checkpoint.write_bytes(b"fixture")
    meta = {"task": "regression", "profile": "C", "paths": ['[["key","x"]]'], "steps": 9}
    main = SimpleNamespace(meta=meta, predict=lambda x: np.full(len(x), 15.0))
    backend = SimpleNamespace(predict=lambda model, x: np.full(len(x), 10.0))
    deployed = r27_aux.AuxBlendedModel(main, object(), 1.0, {"family": "test"}, backend)
    challenger = SimpleNamespace(meta=meta, predict=lambda x: np.full(len(x), 12.0))
    validation = {"x": np.ones((4, 1)), "y": np.full(4, 9.0), "sha256": "r31-paired"}
    monkeypatch.setattr(pilot.lineage, "optimizer_sha256", lambda _model: "optimizer")
    before = pilot.score_components(deployed, validation, checkpoint)
    after = pilot.score_components(challenger, validation, checkpoint)["deployed"]
    assert before["main"]["metrics"]["rmse"] == 6.0
    assert before["deployed"]["rmse"] == before["aux"]["metrics"]["rmse"] == 1.0
    assert after["rmse"] == 3.0
    assert candidate_guard("C", before["main"]["metrics"], after, after) == (True, None)
    assert candidate_guard("C", before["deployed"], after, after) == (False, "public_guard_rejected")


def spec(**changes):
    return dict({"family": "mlp", "features": pilot.FEATURES, "fit": "authorized_cumulative_fit",
                 "sampling": "boundary_quota", "epochs": 1, "learning_rate": 0.001,
                 "history_share": None, "expected_macro_f1_gain": 0.01,
                 "risk": "Watch supported class recall."}, **changes)


def plan(*candidates, work=1):
    return {"schema": pilot.SCHEMA, "diagnosis": "Low class recall.",
            "evidence_ids": ["incumbent"], "hypothesis": "A lower rate improves fixed-six F1.",
            "action": "TRAIN" if candidates else "WAIT", "candidate_count": len(candidates),
            "estimated_work_units": work, "candidates": list(candidates)}


def capabilities(tmp_path, groups):
    config_dir = Path(pilot.__file__).with_name("configs")
    classes = json.loads((config_dir / "A.json").read_bytes())["classes"]
    paths = [f'[["key","features"],["index",{i}]]' for i in range(128)]
    parent = SimpleNamespace(meta={"classes": classes, "paths": paths, "hidden": 32,
                                  "seed": 42, "batch_size": 128, "steps": 1, "profile": "A"})
    cp = tmp_path / "checkpoint.npz"
    cp.write_bytes(b"fixture")
    fit = {"ids": ["fit-a", "fit-b"], "paths": paths, "sha256": "FIT",
           "groups": groups, "meta": [{}, {}], "y": np.array([0, 1])}
    valid = dict(fit, ids=["eval-a", "eval-b"], sha256="VALID")
    rnd = SimpleNamespace(dataset_key="A", round_index=1, parent=SimpleNamespace(artifact_id="p"))
    return pilot.capability(rnd, fit, valid, parent, cp, inherited=True, history_pool=False)


def test_capability_blocks_missing_batches_and_validation_training(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot.lineage, "optimizer_sha256", lambda _model: "optimizer")
    cap = capabilities(tmp_path, [None, None])
    refs = {"incumbent"}
    assert "batch_replay" in cap["unavailable"]
    assert pilot.validate_plan(plan(spec()), cap, refs) is None
    assert pilot.validate_plan(plan(spec(sampling="batch_replay", history_share=0.5)), cap, refs) == "sampling_unavailable"
    assert pilot.validate_plan(plan(spec(fit="round_public_validation")), cap, refs) == "feature_or_data_scope"
    assert pilot.validate_plan(plan(spec(), spec(), work=2), cap, refs) == "duplicate_candidate"
    assert pilot.validate_plan(plan(spec(epochs=3), spec(epochs=4), work=7), cap, refs) == "resource_budget"
    assert pilot.validate_plan(plan(work=0), cap, refs) is None
    available = capabilities(tmp_path, ["2", "3"])
    assert pilot.validate_plan(plan(spec(sampling="batch_replay", history_share=0.43)), available, refs) is None


def test_schema_rejects_duplicate_and_nonfinite_json():
    assert pilot.parse_plan('{"a":1,"a":2}') == (None, "invalid_plan_json")
    assert pilot.parse_plan('{"a":NaN}') == (None, "invalid_plan_json")



def test_candidate_order_leaves_weights_optimizer_and_fit_unchanged(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from baselines.data import read_dataset

    classes = json.loads((Path(pilot.__file__).with_name("configs") / "A.json").read_bytes())["classes"]
    rng = np.random.default_rng(44)

    def write_data(name, offset):
        path = tmp_path / f"{name}.jsonl"
        rows = [{"id": f"{name}-{i}", "inputs": {"features": row.tolist()},
                 "answer": classes[(i + offset) % 6], "meta": {"source_batch": 1 + i % 2}}
                for i, row in enumerate(rng.normal(size=(132, 128)))]
        path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        return path, read_dataset(path, "classification", classes)

    fit_path, fit = write_data("fit", 0)
    valid_path, valid = write_data("valid", 1)
    model = pilot.Model("classification", fit["paths"], classes, fit["x"], fit["y"], hidden=32,
                        seed=42, learning_rate=0.003, batch_size=128)
    model.meta["profile"] = "A"
    model.fit(fit["x"], fit["y"], 1)
    checkpoint = tmp_path / "checkpoint.npz"
    model.save(checkpoint)
    rnd = SimpleNamespace(dataset_key="A", round_index=2, parent=SimpleNamespace(artifact_id="parent"),
                          data=SimpleNamespace(train_path=fit_path, validation_path=valid_path))
    cap = pilot.capability(rnd, fit, valid, model, checkpoint, inherited=True, history_pool=False)
    first, second = spec(), spec(sampling="batch_replay", history_share=0.43, learning_rate=0.0005)
    before = (fit["x"].copy(), fit["y"].copy(), list(fit["groups"]))
    observed = []
    for index, specs in enumerate(((first, second), (second, first))):
        root = tmp_path / f"order-{index}"
        root.mkdir()
        outcomes, _ = pilot.run_candidates(rnd, checkpoint, model, cap,
                                           plan(*specs, work=2), (fit, valid), root, nullcontext)
        assert all(item["status"] == "validated" for item in outcomes)
        observed.append({item["spec"]["sampling"]: (
            item["component"]["main"]["sha256"], item["component"]["main"]["optimizer_sha256"],
            item["parent_checkpoint_sha256"], item["parent_optimizer_sha256"])
            for item in outcomes})
        for slot in (1, 2):
            assert (root / f"training-{slot}" / "checkpoint.npz").is_file()
    assert observed[0] == observed[1]
    assert observed[0]["boundary_quota"] != observed[0]["batch_replay"]
    assert pilot.digest(checkpoint) == cap["checkpoint"]["sha256"]
    assert np.array_equal(fit["x"], before[0]) and np.array_equal(fit["y"], before[1])
    assert fit["groups"] == before[2]

