"""Training horizon for a next-event gate and subsequent scored activation."""


def affected_events(*, current: int, scored_horizon: int) -> int:
    """Count scoring positions after the gate. Positions are one-based."""
    if not 1 <= current <= scored_horizon:
        raise ValueError("Current event is outside the registered scoring horizon")
    return max(0, scored_horizon - current - 1)
