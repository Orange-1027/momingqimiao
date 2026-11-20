"""Regression checks for the R19 sampling and continuation budget."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "platform_sdk"))
from baselines.model import Model
from baselines.train import continuation_sample


def test_bearing_duplication_and_update_matched_controls():
    target = np.array([10., 299., 300., 301., 1000.])
    model = SimpleNamespace(meta={"seed": 42, "epochs": 3})
    duplicate, _ = continuation_sample("B", model, target, "duplicate")
    matched, _ = continuation_sample("B", model, target, "matched")
    uniform, _ = continuation_sample("B", model, target, "uniform")
    assert np.bincount(duplicate).tolist() == [1, 1, 1, 13, 13]
    assert len(matched) == len(target)
    assert len(uniform) == len(duplicate)
    assert np.ptp(np.bincount(uniform)) <= 1


def test_multiepoch_fit_preserves_optimizer_and_prediction():
    x = np.arange(64, dtype=float).reshape(32, 2) / 10
    y = np.linspace(0, 120, len(x))
    kwargs = {"hidden": 4, "seed": 42, "learning_rate": .0002, "batch_size": 8}
    loop = Model("regression", ["x", "y"], [], x, y, **kwargs)
    grouped = Model("regression", ["x", "y"], [], x, y, **kwargs)
    for _ in range(4):
        loop.fit(x, y, 1)
    grouped.fit(x, y, 4)
    assert grouped.meta == loop.meta
    for attr in ("params", "first", "second"):
        for key, value in getattr(grouped, attr).items():
            np.testing.assert_array_equal(value, getattr(loop, attr)[key])
    np.testing.assert_array_equal(grouped.predict(x), loop.predict(x))
