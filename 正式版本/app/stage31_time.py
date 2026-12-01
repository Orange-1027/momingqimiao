"""Stage 3.1 C-only timing and exact-scope reuse."""
from contextlib import contextmanager
import hashlib
import json
import os
import sys
import time

import numpy as np


class RoundTiming:
    def __init__(self, rnd):
        self.rnd = rnd
        self.wall_start = time.monotonic_ns()
        self.cpu_start = time.process_time_ns()
        self.phases = {}
        self.rpc_calls = {}

    @contextmanager
    def phase(self, name):
        wall, cpu = time.monotonic_ns(), time.process_time_ns()
        try:
            yield
        finally:
            self._record(self.phases, name, wall, cpu)

    @staticmethod
    def _record(table, name, wall, cpu):
        span = table.setdefault(name, {"wall_ns": 0, "process_cpu_ns": 0, "count": 0})
        span["wall_ns"] += time.monotonic_ns() - wall
        span["process_cpu_ns"] += time.process_time_ns() - cpu
        span["count"] += 1

    def measure_rpc(self, rpc):
        def observed(request, *args, **kwargs):
            wall, cpu = time.monotonic_ns(), time.process_time_ns()
            try:
                return rpc(request, *args, **kwargs)
            finally:
                self._record(self.rpc_calls, request, wall, cpu)
        return observed

    def emit(self, status):
        wall = time.monotonic_ns() - self.wall_start
        cpu = time.process_time_ns() - self.cpu_start
        record = {
            "event": "stage31_round_timing", "round": self.rnd.round_index, "status": status,
            "wall_ns": wall, "process_cpu_ns": cpu, "exclusive_phases": self.phases,
            "residual_wall_ns": wall - sum(p["wall_ns"] for p in self.phases.values()),
            "residual_process_cpu_ns": cpu - sum(p["process_cpu_ns"] for p in self.phases.values()),
            "rpc_nested_do_not_sum": self.rpc_calls,
        }
        print(json.dumps(record, allow_nan=False), file=sys.stderr, flush=True)


class ValidationMemo:
    """Reuse one batch prediction only for the same in-memory validation matrix."""
    def __init__(self, model, validation):
        self.model = model
        self.validation = validation
        self.can_reuse = len(validation) > 1
        self.value = None
        self.hits = 0

    def __getattr__(self, key):
        return getattr(self.model, key)

    def predict(self, x):
        if x is not self.validation or not self.can_reuse:
            return self.model.predict(x)
        if self.value is None:
            self.value = np.array(self.model.predict(x), copy=True)
            self.value.flags.writeable = False
        else:
            self.hits += 1
        return self.value


def scope_digest(*items):
    if any(item is None for item in items):
        return None
    return hashlib.sha256(json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def agreed_stable_wait(advice):
    proposal = (advice or {}).get("proposal") or {}
    risk = str(proposal.get("risk_level") or "unknown").strip().lower()
    return bool((advice or {}).get("validation_ok") and proposal.get("action") == "WAIT"
                and risk in {"unknown", "low", "none"})


def stable_wait_snapshot(previous, scope, round_index, inheritance, aux_ok):
    if not scope or inheritance != "MATCH" or not aux_ok or not isinstance(previous, dict):
        return None
    if (previous.get("scope") != scope or previous.get("round") != round_index - 1
            or previous.get("action") != "WAIT" or not previous.get("stable")):
        return None
    return previous.get("diagnostics")


def proposal_signature(scope, slot, threads):
    overrides = {name: value for name, value in os.environ.items()
                 if name.startswith(("CONTEST_R27_", "CONTEST_STAGE3_"))}
    return scope_digest(scope, slot, threads, overrides)
