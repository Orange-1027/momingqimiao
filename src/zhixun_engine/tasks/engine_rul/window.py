"""发动机 30 周期因果滑窗（依据 ``configs/data_splits/rul.json`` windowing）。

设计要点（与 rul.json `windowing` 逐项对应）
-------------------------------------------
- ``width_cycles=30``、``stride=1``、``min_prefix=1``：对同一台发动机，预测 cycle t 的
  输入是 ``cycle t-29 .. t`` 中**已见**的周期（不足 30 时用已有前缀，不填充未来值）；
- ``causal_only``：任何窗口只包含 ``cycle <= end_cycle`` 的周期，绝不含未来周期；
- ``no_cross_unit``：窗口按整机分组构造，不跨发动机拼接（unit_key 唯一）；
- ``短序列 short_sequence_policy``：``valid_len < width`` 的窗口照常保留，统计只用有效行，
  每窗口记录 ``valid_len`` 与 ``is_short``，不静默截断、不填 0/未来值；
- ``跨批状态``：续批只保留每台发动机**最多 29 个已见周期尾部 + hash**（``tail_cycles=29``），
  不保留完整历史；状态可保存/加载并校验 hash，用于断点恢复；
- ``相关滑窗不得当作独立样本``：本模块只产出窗口事实，样本支持数仍按独立发动机数计。

本模块不训练、不预测；模型执行与残差诊断由入口脚本用官方 worker 完成。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# 与 configs/data_splits/rul.json windowing 冻结值一致
WIDTH_CYCLES = 30
STRIDE = 1
MIN_PREFIX = 1
STATE_TAIL_CYCLES = 29
STATE_FORMAT = "zxe-engine-window-state/1.0"
FEATURE_COUNT = 24
SUMMARY_STATS = ("mean", "std", "min", "max", "last", "slope", "delta_first_last")
SUMMARY_DIM = FEATURE_COUNT * len(SUMMARY_STATS) + 2  # + valid_len + is_short
SHORT_SUPPORT_NOTE = (
    "短前缀窗口（valid_len<30）照常保留并记录有效长度，不填充未来值；"
    "相关滑窗不得当作独立样本，支持数按独立发动机数计"
)


class WindowError(RuntimeError):
    """Raised when a window/state violates the frozen windowing contract."""


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_json(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def unit_key(subset: str, split: str, unit: int) -> str:
    """rul.json unit_id_format: ``rul.{subset}.{split}.unit{N}``。"""

    return "rul.{}.{}.unit{}".format(subset, split, int(unit))


@dataclass(frozen=True)
class EngineCycle:
    """One observed engine cycle in the official 24-feature order.

    ``features`` order is the official checkpoint order
    (sensors[0..20] then settings[0..2], i.e. ``baselines/data.flatten`` ordering).
    ``settings`` is kept separately only for operating-condition diagnostics.
    """

    cycle: int
    features: Tuple[float, ...]
    settings: Tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if type(self.cycle) is not int or self.cycle < 1:
            raise WindowError("cycle must be a positive integer")
        if len(self.features) != FEATURE_COUNT:
            raise WindowError(
                "expected {} features, got {}".format(FEATURE_COUNT, len(self.features))
            )
        if not all(isinstance(value, float) and np.isfinite(value) for value in self.features):
            raise WindowError("features must be finite floats")
        if self.settings and len(self.settings) != 3:
            raise WindowError("settings must have 3 values")

    def feature_list(self) -> List[float]:
        return list(self.features)


@dataclass(frozen=True)
class Window:
    """A causal sliding window ending at ``end_cycle`` (no future values)."""

    unit_key: str
    cycles: Tuple[int, ...]
    end_cycle: int
    matrix: np.ndarray  # (valid_len, FEATURE_COUNT)

    def __post_init__(self) -> None:
        if not self.cycles:
            raise WindowError("window is empty")
        if self.end_cycle != self.cycles[-1]:
            raise WindowError("window end_cycle must be its last cycle")
        if any(cycle > self.end_cycle for cycle in self.cycles):
            raise WindowError("window contains a future cycle")
        if self.matrix.shape != (len(self.cycles), FEATURE_COUNT):
            raise WindowError(
                "window matrix must be (valid_len, {}), got {}".format(
                    FEATURE_COUNT, self.matrix.shape
                )
            )

    @property
    def valid_len(self) -> int:
        return len(self.cycles)

    @property
    def is_short(self) -> bool:
        return self.valid_len < WIDTH_CYCLES

    @property
    def start_cycle(self) -> int:
        return self.cycles[0]

    def to_json(self) -> Dict[str, Any]:
        return {
            "unit_key": self.unit_key,
            "start_cycle": self.start_cycle,
            "end_cycle": self.end_cycle,
            "valid_len": self.valid_len,
            "is_short": self.is_short,
            "cycles": list(self.cycles),
            "matrix": [[float(value) for value in row] for row in self.matrix],
        }


def ols_slope(values: np.ndarray) -> float:
    """Least-squares slope against relative cycle index; 1 point -> 0.0 (undefined)."""

    count = len(values)
    if count < 2:
        return 0.0
    t = np.arange(count, dtype=np.float64)
    t_mean = float(t.mean())
    v_mean = float(values.mean())
    denominator = float(np.sum((t - t_mean) ** 2))
    if denominator <= 0.0:
        return 0.0
    return float(np.sum((t - t_mean) * (values - v_mean)) / denominator)


def window_summary(window: Window) -> Dict[str, Dict[str, float]]:
    """Per-feature statistics over the *valid* rows only (no fill for short windows)."""

    summary: Dict[str, Dict[str, float]] = {}
    matrix = window.matrix
    for feature_index in range(FEATURE_COUNT):
        column = matrix[:, feature_index]
        summary[str(feature_index)] = {
            "mean": float(column.mean()),
            "std": float(column.std()),
            "min": float(column.min()),
            "max": float(column.max()),
            "last": float(column[-1]),
            "slope": ols_slope(column),
            "delta_first_last": float(column[-1] - column[0]),
        }
    return summary


def summary_vector(window: Window) -> List[float]:
    """Fixed-length window summary for downstream models (T11 model comparison).

    Layout: for each of the 24 features in official order, 7 statistics in
    ``SUMMARY_STATS`` order, then ``valid_len`` and ``1.0 if is_short else 0.0``.
    """

    values: List[float] = []
    matrix = window.matrix
    for feature_index in range(FEATURE_COUNT):
        column = matrix[:, feature_index]
        values.extend(
            [
                float(column.mean()),
                float(column.std()),
                float(column.min()),
                float(column.max()),
                float(column[-1]),
                ols_slope(column),
                float(column[-1] - column[0]),
            ]
        )
    values.append(float(window.valid_len))
    values.append(1.0 if window.is_short else 0.0)
    if len(values) != SUMMARY_DIM:
        raise WindowError("summary vector dimension mismatch")
    return values


def single_cycle_vector(window: Window) -> List[float]:
    """The official single-cycle input (current cycle's 24 features)."""

    return [float(value) for value in window.matrix[-1]]


def _matrix(cycles: Sequence[EngineCycle]) -> np.ndarray:
    if not cycles:
        raise WindowError("cannot build a window from zero cycles")
    return np.asarray([cycle.features for cycle in cycles], dtype=np.float64)


def _window_from_cycles(key: str, cycles: Sequence[EngineCycle]) -> Window:
    array = _matrix(cycles)
    return Window(
        unit_key=key,
        cycles=tuple(int(cycle.cycle) for cycle in cycles),
        end_cycle=int(cycles[-1].cycle),
        matrix=array,
    )


def validate_cycle_sequence(cycles: Sequence[EngineCycle]) -> None:
    """Cycles must be one engine's consecutive 1..T trajectory (min_prefix=1)."""

    if not cycles:
        raise WindowError("empty cycle sequence")
    expected = cycles[0].cycle
    if expected != 1:
        raise WindowError(
            "an engine trajectory must start at cycle 1 (min_prefix=1), got {}".format(expected)
        )
    for position, cycle in enumerate(cycles):
        if cycle.cycle != position + 1:
            raise WindowError(
                "engine cycles must be consecutive 1..T; position {} has cycle {}".format(
                    position, cycle.cycle
                )
            )


def build_windows_full(
    unit_key_value: str,
    cycles: Sequence[EngineCycle],
    *,
    width: int = WIDTH_CYCLES,
    stride: int = STRIDE,
) -> List[Window]:
    """Build windows from a complete known history (reference implementation)."""

    if width < 1 or stride < 1:
        raise WindowError("width and stride must be positive")
    validate_cycle_sequence(cycles)
    windows: List[Window] = []
    for end_index in range(0, len(cycles), stride):
        if end_index + 1 < MIN_PREFIX:
            continue
        start_index = max(0, end_index - width + 1)
        windows.append(_window_from_cycles(unit_key_value, cycles[start_index:end_index + 1]))
    return windows


def windows_signature(windows: Iterable[Window]) -> str:
    """Deterministic hash of window identity/matrix/summary (float hex, exact)."""

    payload = []
    for window in windows:
        payload.append(
            [
                window.unit_key,
                window.end_cycle,
                window.valid_len,
                list(window.cycles),
                [value.hex() for row in window.matrix for value in row],
                [value.hex() for value in summary_vector(window)],
            ]
        )
    return sha256_json(payload)


@dataclass
class WindowState:
    """Cross-batch state for one engine: at most 29 seen cycles' tail + hash."""

    unit_key: str
    tail: List[EngineCycle]
    last_cycle: int

    def tail_json(self) -> List[List[Any]]:
        return [[cycle.cycle, list(cycle.features), list(cycle.settings)] for cycle in self.tail]


class WindowStateManager:
    """Streaming window builder that carries only a bounded tail per engine.

    ``append`` accepts newly arrived cycles for one engine and returns the windows
    ending at those cycles. The manager never keeps more than ``tail_cycles`` cycles
    per engine; ``state_hash`` covers the bounded tail only.
    """

    def __init__(self, *, width: int = WIDTH_CYCLES, tail_cycles: int = STATE_TAIL_CYCLES) -> None:
        if tail_cycles != (width - 1):
            raise WindowError(
                "tail_cycles must equal width-1 so the next cycle always completes a window"
            )
        self.width = width
        self.tail_cycles = tail_cycles
        self._states: Dict[str, WindowState] = {}

    # -- inspection ------------------------------------------------------
    @property
    def unit_keys(self) -> List[str]:
        return sorted(self._states)

    def tail_length(self, key: str) -> int:
        state = self._states.get(key)
        return len(state.tail) if state else 0

    def last_cycle(self, key: str) -> Optional[int]:
        state = self._states.get(key)
        return state.last_cycle if state else None

    def tail(self, key: str) -> List[EngineCycle]:
        state = self._states.get(key)
        return list(state.tail) if state else []

    # -- streaming -------------------------------------------------------
    def append(self, key: str, cycles: Sequence[EngineCycle]) -> List[Window]:
        if not cycles:
            return []
        state = self._states.get(key)
        if state is None:
            if cycles[0].cycle != 1:
                raise WindowError(
                    "first batch of {} must start at cycle 1, got {}".format(
                        key, cycles[0].cycle
                    )
                )
            previous: List[EngineCycle] = []
            expected_next = 1
        else:
            if cycles[0].cycle != state.last_cycle + 1:
                raise WindowError(
                    "{} next batch must start at cycle {}, got {}".format(
                        key, state.last_cycle + 1, cycles[0].cycle
                    )
                )
            previous = list(state.tail)
            expected_next = state.last_cycle + 1
        for cycle in cycles:
            if cycle.cycle != expected_next:
                raise WindowError(
                    "{} cycles must be consecutive: expected {}, got {}".format(
                        key, expected_next, cycle.cycle
                    )
                )
            expected_next += 1
        combined = previous + list(cycles)
        windows: List[Window] = []
        for position in range(len(previous), len(combined)):
            start = max(0, position - self.width + 1)
            windows.append(_window_from_cycles(key, combined[start:position + 1]))
        new_tail = combined[-self.tail_cycles:]
        self._states[key] = WindowState(
            unit_key=key, tail=new_tail, last_cycle=combined[-1].cycle
        )
        if len(new_tail) > self.tail_cycles:
            raise WindowError("state tail exceeded the frozen 29-cycle bound")
        return windows

    # -- state export / import ------------------------------------------
    def state_json(self) -> Dict[str, Any]:
        units: Dict[str, Any] = {}
        for key in sorted(self._states):
            state = self._states[key]
            units[key] = {
                "last_cycle": state.last_cycle,
                "tail": state.tail_json(),
            }
        payload = {
            "format": STATE_FORMAT,
            "width": self.width,
            "tail_cycles": self.tail_cycles,
            "units": units,
        }
        payload["state_hash"] = sha256_json(payload)
        return payload

    def state_hash(self) -> str:
        return str(self.state_json()["state_hash"])

    def save_state(self, path: Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.state_json()
        path.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        return str(payload["state_hash"])

    @classmethod
    def load_state(cls, path: Path) -> "WindowStateManager":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("format") != STATE_FORMAT:
            raise WindowError("unexpected window state format")
        expected_hash = payload.pop("state_hash", None)
        if expected_hash != sha256_json(payload):
            raise WindowError("window state hash mismatch")
        manager = cls(width=int(payload["width"]), tail_cycles=int(payload["tail_cycles"]))
        for key, unit in payload["units"].items():
            tail = [
                EngineCycle(int(cycle), tuple(float(v) for v in values),
                            tuple(float(v) for v in settings))
                for cycle, values, settings in unit["tail"]
            ]
            manager._states[key] = WindowState(
                unit_key=key, tail=tail, last_cycle=int(unit["last_cycle"])
            )
            if len(tail) > manager.tail_cycles:
                raise WindowError("loaded state tail exceeds bound")
            if tail and tail[-1].cycle != int(unit["last_cycle"]):
                raise WindowError("loaded state tail does not end at last_cycle")
        return manager


def windows_from_batches(
    batches: Sequence[Tuple[str, Sequence[EngineCycle]]],
    *,
    width: int = WIDTH_CYCLES,
) -> Tuple[List[Window], WindowStateManager]:
    """Stream batches through a fresh manager (delivery-order path)."""

    manager = WindowStateManager(width=width)
    windows: List[Window] = []
    for key, cycles in batches:
        windows.extend(manager.append(key, cycles))
    return windows, manager


def tail_hash_from_full_history(
    unit_key_value: str, cycles: Sequence[EngineCycle], *, tail_cycles: int = STATE_TAIL_CYCLES
) -> str:
    """Hash of the bounded tail computed straight from a complete history."""

    validate_cycle_sequence(cycles)
    tail = list(cycles[-tail_cycles:])
    payload = {
        "format": STATE_FORMAT,
        "width": WIDTH_CYCLES,
        "tail_cycles": tail_cycles,
        "units": {
            unit_key_value: {
                "last_cycle": int(cycles[-1].cycle),
                "tail": [[c.cycle, list(c.features), list(c.settings)] for c in tail],
            }
        },
    }
    return sha256_json(payload)


__all__ = [
    "WIDTH_CYCLES",
    "STRIDE",
    "MIN_PREFIX",
    "STATE_TAIL_CYCLES",
    "STATE_FORMAT",
    "FEATURE_COUNT",
    "SUMMARY_STATS",
    "SUMMARY_DIM",
    "SHORT_SUPPORT_NOTE",
    "WindowError",
    "EngineCycle",
    "Window",
    "WindowState",
    "WindowStateManager",
    "unit_key",
    "canonical_json",
    "sha256_json",
    "validate_cycle_sequence",
    "build_windows_full",
    "window_summary",
    "summary_vector",
    "ols_slope",
    "single_cycle_vector",
    "windows_signature",
    "windows_from_batches",
    "tail_hash_from_full_history",
]
