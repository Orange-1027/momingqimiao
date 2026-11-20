"""Score the immediate historical gas predecessor on batch 8 using released inputs."""

import numpy as np

from round9_gas import stats, probability_stats
from round9_harness import OUT, R8, sha, read_json, write_json, load_seal
from zhixun_engine.harness.live_stream import ArmModel
from zhixun_engine.tasks.gas.round6 import Round6GasDriver


def run():
    path = R8 / "runs/gas-control"
    frozen = read_json(path / "result.json")
    predecessor = frozen["candidates"]["cand-A-1-1"]
    next_candidate = frozen["candidates"]["cand-A-4-2"]
    assert next_candidate["digests"]["parent_sha256"] == predecessor["sha256"]
    model = ArmModel(arm_id=predecessor["candidate_id"], artifact_path=predecessor["artifact_path"],
                     sha256=predecessor["sha256"], digests=predecessor["digests"], meta=predecessor["meta"])
    event = "gas-mlp-dev-06"
    seal = load_seal(path, "E2", event)
    assert seal["model_sha256"] == next_candidate["sha256"]
    feedback = read_json(path / "work/released" / f"{event}.json")
    assert feedback["sample_ids"] == seal["sample_ids"]
    driver = Round6GasDriver(config=read_json(R8 / "preregistered/gas-control.json"))
    output = OUT / "gas/batch8-predecessor"
    output.mkdir(parents=True, exist_ok=False)
    forecast = driver.predict(model=model, features=feedback["features"],
                              sample_ids=feedback["sample_ids"], scratch_dir=output / "predict")
    h, live, y = map(np.asarray, (forecast.values, seal["values"], feedback["labels"]))
    matrix = np.asarray(forecast.probabilities)
    np.testing.assert_array_equal(matrix.argmax(axis=1) + 1, h)
    write_json(output / "result.json", {"scope": "A_SIMULATED / offline same-batch expert",
        "event": event, "historical_sha256": model.sha256, "historical": stats(h, y),
        "live": stats(live, y), "historical_calibration": probability_stats(matrix, y.astype(int)),
        "history_only_correct": int(np.sum((h == y) & (live != y))),
        "incumbent_only_correct": int(np.sum((h != y) & (live == y))),
        "target_rescued": int(np.sum((y == 4) & (h == 4) & (live != 4))),
        "sample_ids": feedback["sample_ids"], "values": forecast.values,
        "candidate_sha256": next_candidate["sha256"]})


if __name__ == "__main__":
    run()
