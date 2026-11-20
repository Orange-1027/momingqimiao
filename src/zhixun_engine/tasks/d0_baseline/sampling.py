"""Capped balanced-sampling helpers for D0-3 supplement experiments.

The formulas are pure Python so they can be unit-tested without NumPy. The
worker applies them to the packaged ``public/train.jsonl`` only; validation data
never influences the sampling weights.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence, Tuple


def group_counts(groups: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for group in groups:
        counts[group] = counts.get(group, 0) + 1
    return counts


def balanced_weights(counts: Dict[str, int], cap: float) -> Dict[str, float]:
    """Capped inverse-frequency weights: ``min(N / (K * n_g), cap)``.

    ``N`` is the number of packaged training rows and ``K`` the number of groups
    observed in that same train file. The cap bounds each group's per-sample
    weight, preventing a very rare group from dominating the draw.
    """

    if not counts:
        raise ValueError("counts must not be empty")
    if cap <= 0:
        raise ValueError("cap must be positive")
    total = sum(counts.values())
    groups = len(counts)
    return {
        name: min(total / (groups * count), float(cap))
        for name, count in counts.items()
    }


def sample_probabilities(
    groups: Sequence[str], weights: Dict[str, float]
) -> List[float]:
    """Per-row draw probabilities proportional to the capped group weight."""

    raw = [float(weights[group]) for group in groups]
    total = sum(raw)
    if total <= 0:
        raise ValueError("sampling weights must be positive")
    return [value / total for value in raw]


def expected_counts(
    counts: Dict[str, int], weights: Dict[str, float], draws: int
) -> Dict[str, float]:
    """Expected number of draws per group for the registered formula."""

    total_weight = sum(counts[name] * weight for name, weight in weights.items())
    return {
        name: draws * (counts[name] * weight) / total_weight
        for name, weight in weights.items()
    }


def expected_duplication(
    counts: Dict[str, int], weights: Dict[str, float], draws: int
) -> Dict[str, float]:
    """Expected sampled draws per unique row for each group."""

    expected = expected_counts(counts, weights, draws)
    return {
        name: expected[name] / counts[name] if counts[name] else 0.0
        for name in counts
    }


def summarize_sampling(
    *,
    strategy: str,
    seed: int,
    cap: float,
    draws: int,
    groups: Sequence[str],
    sampled_indices: Sequence[int],
    training_rows: int,
) -> Dict[str, Any]:
    """Summarize actual sampling behaviour from the drawn row indices."""

    counts = group_counts(groups)
    weights = balanced_weights(counts, cap)
    probabilities = sample_probabilities(groups, weights)
    expected = expected_counts(counts, weights, draws)
    duplication = expected_duplication(counts, weights, draws)
    sampled_counts: Dict[str, int] = {name: 0 for name in counts}
    for index in sampled_indices:
        sampled_counts[groups[index]] += 1
    unique_rows = len(set(int(index) for index in sampled_indices))
    group_table = {}
    for name in sorted(counts):
        expected_rows = expected[name]
        expected_unique = min(counts[name], expected_rows)
        group_table[name] = {
            "train_rows": counts[name],
            "train_share": counts[name] / training_rows,
            "raw_weight": training_rows / (len(counts) * counts[name]),
            "capped_weight": weights[name],
            "draw_probability": 0.0,  # filled below from the exact per-row probabilities
            "expected_draws": expected_rows,
            "expected_share": expected_rows / draws,
            "expected_duplication": duplication[name],
            "sampled_draws": sampled_counts[name],
            "sampled_share": sampled_counts[name] / draws,
            "sampled_unique_rows": len(
                {int(index) for index in sampled_indices if groups[index] == name}
            ),
            "sampled_duplication": sampled_counts[name] / counts[name],
            "expected_unique_rows": expected_unique,
        }
    # Exact per-group draw probability (sum of its rows' probabilities).
    group_probability = {}
    for index, group in enumerate(groups):
        group_probability[group] = group_probability.get(group, 0.0) + probabilities[index]
    for name, table in group_table.items():
        table["draw_probability"] = group_probability[name]
    return {
        "strategy": strategy,
        "seed": seed,
        "cap": cap,
        "draws": draws,
        "training_rows": training_rows,
        "groups": len(counts),
        "unique_rows_sampled": unique_rows,
        "sampled_rows": len(sampled_indices),
        "duplicate_draws": len(sampled_indices) - unique_rows,
        "coverage": unique_rows / training_rows,
        "effective_sample_size": 1.0 / sum(p * p for p in probabilities),
        "group_table": group_table,
    }
