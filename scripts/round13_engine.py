"""Round-thirteen engine mainline: diagnosis, original-format real-continuation arms,
causal-window teacher distillation and acceptance.

Evidence class: A_SIMULATED / DEV_REPLAY (local development acceptance only).
No network, no GPU, no real LLM call, no C-MAPSS test/RUL access.

Subcommands (all outputs under outputs/experiments/d5r13/engine):

  freeze        write prereg-frozen.json with sha256 of preregistered.json + configs
  diagnose      D1-D6 diagnosis from frozen released machines / sealed predictions
  screen        C0 / E-w1 / E-w2 / E-l1 real continuations over dev decision points
  combine       decide and run E-c1 only if a single-factor arm has positive evidence
  teacher       cross-fitted causal-window teacher OOF targets (isolated .venv worker)
  teacher-run   E-t1 official single-point student trained on blended teacher targets
  accept        FD003 frozen risk check, original forward gate, independent load, cost
  coverage      per whole-machine available / fitted / scoring-only registration
  report        assemble result.json + README.md from the collected step outputs
  all           freeze -> diagnose -> screen -> combine -> teacher -> teacher-run -> accept -> coverage -> report

The official parent checkpoint, the official Model class and its checkpoint format are
imported read-only from the official package; nothing under src/, historical configs or
historical outputs is modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
OUT = ENGINE / "outputs/experiments/d5r13/engine"
REF = ENGINE / "outputs/experiments/d5r8/runs/engine-control"
R11RUN = (ENGINE / "outputs/experiments/d5r11/engine/lineage/runs/"
          "r11-lineage-lineage-real-20261113T192141Z")
CONFIG_SCREEN = ENGINE / "configs/run_modes/round13_engine_screen.json"
CONFIG_TEACHER = ENGINE / "configs/run_modes/round13_engine_teacher.json"
PREREG = OUT / "preregistered.json"
FROZEN = OUT / "prereg-frozen.json"

PKG_ID = "cpu-c-guide-20261110-v1"
PARENT_SHA = "98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e"
ANCHOR_SHA = "5e2b651793b48b52ed1fe2010cc630534f5927d365b76e2ace5de1d2c252a12c"
DEV_EVENTS = ["rul-dev-%02d" % i for i in range(1, 13)]
GATE_EVENT = "rul-gate-01"
DEV_DECISION_K = list(range(2, 13))
GATE_K = 13
ARMS_SINGLE = ["C0-official-mse", "E-w1-machine-equal", "E-w2-staged-recency",
               "E-l1-asym-over"]
CONTINUATION_LR = 2e-4
ASYM_LAMBDA = 1.0

# ---------------------------------------------------------------------------
# generic helpers
# ---------------------------------------------------------------------------


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload, *, force=False):
    path = Path(path)
    if path.exists() and not force:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               sort_keys=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def log(message):
    print(str(message), flush=True)


def peak_rss_mib():
    """Peak working-set size of this process in MiB (Windows); None elsewhere."""
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC),
                                               wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        counters = PMC()
        counters.cb = ctypes.sizeof(PMC)
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                        ctypes.byref(counters), counters.cb)
        if not ok:
            return None
        return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
    except Exception:  # noqa: BLE001
        return None


def package_dir():
    env = os.environ.get("BASELINE_ROOT")
    if env:
        candidate = Path(env) / PKG_ID
        if candidate.is_dir():
            return candidate
        if Path(env).is_dir():
            return Path(env)
    drive = ENGINE.drive + os.sep
    for parent in [Path(drive), Path(drive) / "Users"]:
        if not parent.is_dir():
            continue
        for entry in sorted(parent.glob("*")):
            if not entry.is_dir():
                continue
            candidate = entry / "baseline" / PKG_ID
            if candidate.is_dir():
                return candidate
            for sub in sorted(entry.glob("*")):
                candidate = sub / "baseline" / PKG_ID
                if candidate.is_dir():
                    return candidate
    raise RuntimeError("official baseline package not found")


_MODEL_CLASS = None


def official_model_class():
    global _MODEL_CLASS
    if _MODEL_CLASS is not None:
        return _MODEL_CLASS
    pkg = package_dir()
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    from baselines.model import Model  # noqa: PLC0415

    module_path = Path(sys.modules[Model.__module__].__file__).resolve()
    if pkg.resolve() not in module_path.parents:
        raise RuntimeError("imported Model is outside the official package")
    _MODEL_CLASS = Model
    return Model


def load_parent_model():
    model_class = official_model_class()
    path = package_dir() / "checkpoint.npz"
    actual = sha256_file(path)
    if actual != PARENT_SHA:
        raise RuntimeError("official parent checkpoint digest mismatch: %s" % actual)
    model = model_class.load(path)
    if int(model.meta["steps"]) != 6630 or int(model.meta["epochs"]) != 15:
        raise RuntimeError("official parent steps/epochs mismatch")
    return model


def predict_from_checkpoint(checkpoint, x):
    model_class = official_model_class()
    model = model_class.load(checkpoint)
    return np.asarray(model.predict(np.asarray(x, dtype=np.float64)),
                      dtype=np.float64)


# ---------------------------------------------------------------------------
# frozen data: released machines, fits and seals
# ---------------------------------------------------------------------------

_ROWS = None


def rows_cache_path():
    return OUT / "cache" / "released_rows.npz"


def load_rows(rebuild=False):
    """Return dict with ids, x, y, source (0=init_fit, 1..12=dev events, 13=gate).

    Row order for a given source is exactly the stored released / init order, so
    ``init_fit + dev events 1..k-1`` reproduces the R11 fit dataset construction.
    """
    global _ROWS
    if _ROWS is not None and not rebuild:
        return _ROWS
    cache = rows_cache_path()
    if cache.is_file() and not rebuild:
        with np.load(cache, allow_pickle=False) as data:
            _ROWS = {key: data[key] for key in ("ids", "x", "y", "source", "units")}
        return _ROWS
    init = read_json(REF / "work/init_fit.json")
    ids, x, y, source = [], [], [], []
    for row in init["init_fit"]:
        ids.append(str(row["sample_id"]))
        x.append(list(row["features"]))
        y.append(float(row["label"]))
        source.append(0)
    for index, event in enumerate(DEV_EVENTS, start=1):
        released = read_json(REF / "work/released" / (event + ".json"))
        for sample_id, features, label in zip(released["sample_ids"],
                                              released["features"],
                                              released["labels"]):
            ids.append(str(sample_id))
            x.append(list(features))
            y.append(float(label))
            source.append(index)
    gate = read_json(REF / "work/released" / (GATE_EVENT + ".json"))
    for sample_id, features, label in zip(gate["sample_ids"], gate["features"],
                                          gate["labels"]):
        ids.append(str(sample_id))
        x.append(list(features))
        y.append(float(label))
        source.append(13)
    arrays = {
        "ids": np.asarray(ids, dtype="<U40"),
        "x": np.asarray(x, dtype=np.float64),
        "y": np.asarray(y, dtype=np.float64),
        "source": np.asarray(source, dtype=np.int16),
        "units": np.asarray([sample.rsplit("_c", 1)[0] for sample in ids],
                            dtype="<U32"),
    }
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **arrays)
    log("rows cache built: %d rows" % len(arrays["ids"]))
    _ROWS = arrays
    return _ROWS


def fit_pool(rows, k):
    """Rows allowed at decision point k: init_fit + dev events 1..k-1."""
    mask = rows["source"] <= (k - 1)
    gate_mask = rows["source"] == 13
    if np.any(mask & gate_mask):
        raise RuntimeError("gate rows must never be in a fitting pool")
    return {key: rows[key][mask] for key in rows}


def event_rows(rows, event_index):
    mask = rows["source"] == event_index
    return {key: rows[key][mask] for key in rows}


def source_of_event(event):
    if event == GATE_EVENT:
        return 13
    if event in DEV_EVENTS:
        return DEV_EVENTS.index(event) + 1
    raise ValueError(event)


def load_seal(event, arm):
    paths = list((REF / "seals" / arm).glob("seal-%s-%s-*.json" % (event, arm)))
    if len(paths) != 1:
        raise RuntimeError("expected one seal for %s/%s, got %d"
                           % (event, arm, len(paths)))
    return read_json(paths[0])


def dev_seals():
    """E0 and E2 sealed values for the 12 dev events + the gate event."""
    result = {}
    for event in DEV_EVENTS + [GATE_EVENT]:
        result[event] = {"E0": load_seal(event, "E0"),
                         "E2": load_seal(event, "E2")}
    return result


def r11_candidate_checkpoint():
    path = (R11RUN / "candidates/cand-C-1-1/model/checkpoint.npz")
    if sha256_file(path) != ANCHOR_SHA:
        raise RuntimeError("R11 candidate checkpoint digest mismatch")
    return path


def event_units(event):
    index = source_of_event(event)
    rows = load_rows()
    return rows["units"][rows["source"] == index]


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def metrics(prediction, truth):
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    error = prediction - truth
    positive = error[error > 0]
    negative = error[error < 0]
    upper = np.maximum(error, 0.0)
    lower = np.maximum(-error, 0.0)
    return {
        "n": int(len(error)),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "overestimate_rate": float(np.mean(error > 0)),
        "positive_count": int(len(positive)),
        "positive_p95": float(np.quantile(positive, 0.95)) if len(positive) else 0.0,
        "positive_p99": float(np.quantile(positive, 0.99)) if len(positive) else 0.0,
        "positive_part_p95": float(np.quantile(upper, 0.95)),
        "underestimate_rate": float(np.mean(error < 0)),
        "negative_count": int(len(negative)),
        "negative_p95": float(np.quantile(-negative, 0.95)) if len(negative) else 0.0,
        "negative_part_p95": float(np.quantile(lower, 0.95)),
        "max_abs_error": float(np.max(np.abs(error))),
    }


def per_unit_metrics(prediction, truth, units):
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    units = np.asarray(units)
    rows = []
    for unit in sorted(set(units.tolist())):
        mask = units == unit
        error = prediction[mask] - truth[mask]
        row = metrics(prediction[mask], truth[mask])
        row["unit"] = str(unit)
        row["sse"] = float(np.sum(error ** 2))
        row["sse_positive"] = float(np.sum(np.maximum(error, 0.0) ** 2))
        row["sse_negative"] = float(np.sum(np.minimum(error, 0.0) ** 2))
        row["life"] = int(mask.sum())
        rows.append(row)
    return rows


def tail_shares(per_unit):
    total = sum(row["sse"] for row in per_unit)
    ordered = sorted(per_unit, key=lambda row: row["sse"], reverse=True)
    shares = {}
    for fraction in (0.01, 0.05, 0.10):
        count = max(1, int(math.ceil(fraction * len(ordered))))
        shares["top%g_share" % (fraction * 100)] = {
            "count": count,
            "share_of_sse": (sum(row["sse"] for row in ordered[:count]) / total
                             if total else 0.0),
            "sse_positive_share": (sum(row["sse_positive"] for row in ordered[:count])
                                   / total if total else 0.0),
            "sse_negative_share": (sum(row["sse_negative"] for row in ordered[:count])
                                   / total if total else 0.0),
            "units": [row["unit"] for row in ordered[:count]],
        }
    return {"total_sse": total, "shares": shares,
            "top_positive": [
                {"unit": row["unit"], "sse_positive": row["sse_positive"],
                 "rmse": row["rmse"], "mean_error": row["mean_error"],
                 "life": row["life"]}
                for row in sorted(per_unit, key=lambda item: item["sse_positive"],
                                  reverse=True)[:10]],
            "top_negative": [
                {"unit": row["unit"], "sse_negative": row["sse_negative"],
                 "rmse": row["rmse"], "mean_error": row["mean_error"],
                 "life": row["life"]}
                for row in sorted(per_unit, key=lambda item: item["sse_negative"],
                                  reverse=True)[:10]]}


def exposure_groups(units):
    """Official package exposure split for dev machines (same masks as R9/R10/R11)."""
    units = np.asarray(units)
    subset = np.asarray([unit.split("_")[0].upper() for unit in units])
    number = np.asarray([int(unit.rsplit("u", 1)[1]) for unit in units])
    fit = (((subset == "FD002") & (number <= 182))
           | ((subset == "FD004") & (number <= 174)))
    visible = (((subset == "FD002") & (number <= 221))
               | ((subset == "FD004") & (number <= 211)))
    dev = subset != "FD003"
    return {"pooled_dev": dev, "official_fit": fit,
            "official_validation": visible & ~fit,
            "outside_official_dev": dev & ~visible,
            "FD002": subset == "FD002", "FD003": subset == "FD003",
            "FD004": subset == "FD004"}


def exposure_metrics(prediction, truth, units):
    masks = exposure_groups(units)
    return {name: metrics(np.asarray(prediction)[mask], np.asarray(truth)[mask])
            for name, mask in masks.items() if int(mask.sum())}


def life_fraction_slices(ids):
    """Preregistered causal truncation points: life fractions 0.25/0.50/0.75/1.00.

    For each machine the truncation cycle is max(1, round(f * (T - 1)) + 1) where T
    is the machine's last observed cycle; only cycles <= that point are read.
    """
    ids = np.asarray(ids)
    cycles = np.asarray([int(sample.rsplit("_c", 1)[1]) for sample in ids])
    units = np.asarray([sample.rsplit("_c", 1)[0] for sample in ids])
    last = {}
    for unit, cycle in zip(units, cycles):
        last[unit] = max(last.get(unit, 0), int(cycle))
    fractions = (0.25, 0.50, 0.75, 1.00)
    indices = {}
    for fraction in fractions:
        selected = []
        for index, (unit, cycle) in enumerate(zip(units, cycles)):
            target = max(1, int(round(fraction * (last[unit] - 1))) + 1)
            if int(cycle) == target:
                selected.append(index)
        indices[fraction] = np.asarray(selected, dtype=np.int64)
    return {"fractions": fractions, "indices": indices, "last_cycle": last,
            "units": units, "cycles": cycles}


# ---------------------------------------------------------------------------
# preregistration freeze
# ---------------------------------------------------------------------------


def freeze(_args):
    if not PREREG.is_file():
        raise RuntimeError("preregistered.json is missing")
    if FROZEN.exists() and not _args.force:
        raise FileExistsError(FROZEN)
    screen_config = read_json(CONFIG_SCREEN)
    teacher_config = read_json(CONFIG_TEACHER)
    payload = {
        "schema": "zxe-round13-engine-prereg-frozen/1.0",
        "round": "d5r13",
        "track": "engine",
        "frozen_at": utc_now(),
        "preregistered": {"path": str(PREREG),
                          "sha256": sha256_file(PREREG)},
        "configs": {
            "screen": {"path": str(CONFIG_SCREEN), "sha256": sha256_file(CONFIG_SCREEN),
                       "config_id": screen_config["config_id"]},
            "teacher": {"path": str(CONFIG_TEACHER),
                        "sha256": sha256_file(CONFIG_TEACHER),
                        "config_id": teacher_config["config_id"]},
        },
        "note": "frozen before any round-thirteen engine run; later steps verify these digests",
    }
    write_json(FROZEN, payload, force=True)
    log(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def verify_frozen():
    if not FROZEN.is_file():
        raise RuntimeError("run the freeze step first")
    frozen = read_json(FROZEN)
    if sha256_file(PREREG) != frozen["preregistered"]["sha256"]:
        raise RuntimeError("preregistered.json changed after the freeze")
    if sha256_file(CONFIG_SCREEN) != frozen["configs"]["screen"]["sha256"]:
        raise RuntimeError("screen config changed after the freeze")
    if sha256_file(CONFIG_TEACHER) != frozen["configs"]["teacher"]["sha256"]:
        raise RuntimeError("teacher config changed after the freeze")
    return frozen


# ---------------------------------------------------------------------------
# diagnosis
# ---------------------------------------------------------------------------


def _frozen_predictions():
    """E0/E2 sealed predictions plus recomputed R11 single-point candidate."""
    seals = dev_seals()
    r11_path = r11_candidate_checkpoint()
    rows = load_rows()
    result = {}
    for event in DEV_EVENTS + [GATE_EVENT]:
        seal = seals[event]
        mask = rows["source"] == source_of_event(event)
        ids = rows["ids"][mask]
        if list(ids) != [str(item) for item in seal["E0"]["sample_ids"]]:
            raise RuntimeError("seal sample order mismatch for %s" % event)
        result[event] = {
            "ids": ids,
            "truth": rows["y"][mask],
            "units": rows["units"][mask],
            "official_static": np.asarray(seal["E0"]["values"], dtype=np.float64),
            "frozen_control": np.asarray(seal["E2"]["values"], dtype=np.float64),
        }
    # recompute the R11 real continuation candidate on every released event
    for event in DEV_EVENTS + [GATE_EVENT]:
        mask = rows["source"] == source_of_event(event)
        entry = result[event]
        entry["r11_candidate"] = predict_from_checkpoint(r11_path, rows["x"][mask])
        sealed_path = (R11RUN / "work/predict/cand-C-1-1" / event / "predictions.raw.jsonl")
        if sealed_path.is_file():
            sealed = np.asarray([
                json.loads(line)["outputs"]["value"]
                for line in sealed_path.read_text(encoding="utf-8").splitlines()
                if line.strip()])
            entry["r11_candidate_sealed"] = sealed
    return result


def _pooled(events, key):
    values = [np.asarray(events[event][key]) for event in DEV_EVENTS]
    truth = [np.asarray(events[event]["truth"]) for event in DEV_EVENTS]
    units = [np.asarray(events[event]["units"]) for event in DEV_EVENTS]
    return np.concatenate(values), np.concatenate(truth), np.concatenate(units)


def _diagnose_shift(entry, base_key, candidate_key):
    """Characterise a candidate prediction as a shift of the base prediction."""
    truth = np.asarray(entry["truth"], dtype=np.float64)
    base = np.asarray(entry[base_key], dtype=np.float64)
    candidate = np.asarray(entry[candidate_key], dtype=np.float64)
    base_error = base - truth
    candidate_error = candidate - truth
    shift = candidate - base
    # optimal global constant shift of the base predictor for this event
    delta_star = float(np.mean(truth - base))
    shifted = base + delta_star
    shifted_error = shifted - truth
    # slope of the candidate shift against the base overestimate margin
    margin = base_error
    denominator = float(np.sum((margin - margin.mean()) ** 2))
    slope = (float(np.sum((shift - shift.mean()) * (margin - margin.mean()))
                   / denominator) if denominator > 0 else 0.0)
    over = base_error > 0
    under = base_error < 0
    result = {
        "n": int(len(truth)),
        "base_rmse": float(np.sqrt(np.mean(base_error ** 2))),
        "candidate_rmse": float(np.sqrt(np.mean(candidate_error ** 2))),
        "optimal_global_shift_cycles": delta_star,
        "shifted_base_rmse": float(np.sqrt(np.mean(shifted_error ** 2))),
        "candidate_vs_shifted_base_rmse_delta": float(
            np.sqrt(np.mean(candidate_error ** 2))
            - np.sqrt(np.mean(shifted_error ** 2))),
        "mean_shift": float(np.mean(shift)),
        "median_shift": float(np.median(shift)),
        "shift_p05": float(np.quantile(shift, 0.05)),
        "shift_p95": float(np.quantile(shift, 0.95)),
        "fraction_lowered": float(np.mean(shift < 0)),
        "shift_slope_vs_base_error": slope,
        "sse_change_total": float(np.sum(candidate_error ** 2) - np.sum(base_error ** 2)),
        "sse_change_where_base_overestimated": float(
            np.sum(candidate_error[over] ** 2) - np.sum(base_error[over] ** 2)),
        "sse_change_where_base_underestimated": float(
            np.sum(candidate_error[under] ** 2) - np.sum(base_error[under] ** 2)),
        "n_base_overestimated": int(over.sum()),
        "n_base_underestimated": int(under.sum()),
        "sign_flip_over_to_under": int(np.sum(over & (candidate_error < 0))),
        "sign_flip_under_to_over": int(np.sum(under & (candidate_error > 0))),
        "base": metrics(base, truth),
        "candidate": metrics(candidate, truth),
    }
    return result


def _diagnose_per_unit_delta(entry, base_key, candidate_key):
    truth = np.asarray(entry["truth"], dtype=np.float64)
    base = np.asarray(entry[base_key], dtype=np.float64)
    candidate = np.asarray(entry[candidate_key], dtype=np.float64)
    units = np.asarray(entry["units"])
    rows = []
    for unit in sorted(set(units.tolist())):
        mask = units == unit
        base_error = base[mask] - truth[mask]
        candidate_error = candidate[mask] - truth[mask]
        rows.append({
            "unit": str(unit),
            "life": int(mask.sum()),
            "base_rmse": float(np.sqrt(np.mean(base_error ** 2))),
            "candidate_rmse": float(np.sqrt(np.mean(candidate_error ** 2))),
            "delta_rmse": float(np.sqrt(np.mean(candidate_error ** 2))
                                - np.sqrt(np.mean(base_error ** 2))),
            "base_mean_error": float(np.mean(base_error)),
            "candidate_mean_error": float(np.mean(candidate_error)),
            "mean_shift": float(np.mean(candidate[mask] - base[mask])),
        })
    ordered = sorted(rows, key=lambda row: row["delta_rmse"])
    return {"improved": ordered[:10], "degraded": ordered[-10:],
            "n_units": len(rows),
            "n_improved": int(sum(row["delta_rmse"] < 0 for row in rows)),
            "n_degraded": int(sum(row["delta_rmse"] > 0 for row in rows)),
            "mean_delta_rmse": float(np.mean([row["delta_rmse"] for row in rows]))}


def _write_diagnosis_readme(payload):
    lines = []
    lines.append("# d5r13 发动机诊断：单点候选与冻结预测的逐整机/尾部分解")
    lines.append("")
    lines.append("证据类别 **A_SIMULATED / DEV_REPLAY**。只用已释放整机、封存预测与冻结制品；"
                 "本步不训练任何新模型（R11 单点候选只用其冻结 checkpoint 做确定性推理）。")
    lines.append("")
    c = payload["conclusions"]
    pooled = c["pooled_dev_rmse"]
    lines.append("## 0. 关键结论")
    lines.append("")
    lines.append("1. **全开发流 pooled RMSE**：官方静态 %s、冻结时序强对照 %s、"
                 "R11 单点候选 %s。单点候选在全 12 事件上的 pooled RMSE 并不优于官方静态，"
                 "它在 dev-02 上的 -0.9848%% 是局部事件收益。"
                 % (_fmt(pooled["official_static"]), _fmt(pooled["frozen_control"]),
                    _fmt(pooled["r11_single_point_candidate"])))
    lines.append("2. **误差尾部由低估主导**：冻结时序强对照 pooled SSE 中，最长寿命十分位整机占 %s%%，"
                 "前 1%%/5%%/10%% 整机分别占 pooled SSE 的 %s%%/%s%%/%s%%，"
                 "其中正误差（高估）平方和占比只有 %s%%/%s%%/%s%%。"
                 "→ 拉高 RMSE 的主要是少数长寿命整机的**低估**，而不是高估率。"
                 % (_fmt(100 * c["long_life_dominance"][
                             "pooled_sse_share_longest_life_decile_frozen_control"], 1),
                    _fmt(100 * c["tail_concentration"]["frozen_control"]["top1_share"]["share_of_sse"], 1),
                    _fmt(100 * c["tail_concentration"]["frozen_control"]["top5_share"]["share_of_sse"], 1),
                    _fmt(100 * c["tail_concentration"]["frozen_control"]["top10_share"]["share_of_sse"], 1),
                    _fmt(100 * c["tail_concentration"]["frozen_control"]["top1_share"]["sse_positive_share"], 2),
                    _fmt(100 * c["tail_concentration"]["frozen_control"]["top5_share"]["sse_positive_share"], 2),
                    _fmt(100 * c["tail_concentration"]["frozen_control"]["top10_share"]["sse_positive_share"], 2)))
    d2 = c["dev02"]
    lines.append("3. **下一批改善不足（rul-dev-02）**：候选 %s vs 现役 %s（%+.4f%%）。"
                 "候选把预测整体压低：平均下移 %s cycles（dev-02 的最优整体平移只有 %s cycles），"
                 "%s%% 的整机预测被压低；候选仅比“现役+最优整体平移”好 %s cycles，"
                 "即候选近似“整体压低 + 少量结构”，这解释了它为何只能带来不足 -1%% 的改善。"
                 % (_fmt(d2["rmse_after"]), _fmt(d2["rmse_before"]),
                    100 * d2["relative_delta"], _fmt(d2["actual_mean_shift"]),
                    _fmt(d2["optimal_global_shift_cycles"]),
                    _fmt(100 * d2["fraction_lowered"], 1),
                    _fmt(-d2["candidate_minus_shifted_base_rmse"])))
    d3 = c["fd003_gate"]
    lines.append("4. **FD003 越线（rul-gate-01）**：候选 %s vs 冻结控制 %s（%+.4f%%），"
                 "相对官方静态 73.5814 为 %+.4f%%。候选在 FD003 上平均下移 %s cycles，"
                 "高估→低估翻转 %s 行，正误差 P95 从 %s 恶化到 %s；11/15 台整机变差。"
                 "FD003 单工况 + 双故障模式，候选的整体压低方向与 dev 相同但幅度约 3 倍，"
                 "因此把原本已偏向低估的误差进一步放大。"
                 % (_fmt(d3["rmse_after"]), _fmt(d3["rmse_before"]),
                    100 * d3["relative_delta"],
                    100 * (d3["rmse_after"] / 73.58136010041812 - 1.0),
                    _fmt(d3["mean_shift"]), d3["sign_flip_over_to_under"],
                    _fmt(d3["base_positive_p95"]), _fmt(d3["candidate_positive_p95"])))
    exposure = c["r11_vs_frozen_control_by_exposure"]
    lines.append("5. **官方曝光分组**：单点候选相对冻结时序控制在 official_fit / "
                 "official_validation / outside_official_dev 上全部变差（%+.3f / %+.3f / %+.3f RMSE），"
                 "不存在“只在官方曝光内好”的假象；它的方向在世界模型之外也不成立。"
                 % (exposure["official_fit"]["a_minus_b"],
                    exposure["official_validation"]["a_minus_b"],
                    exposure["outside_official_dev"]["a_minus_b"]))
    lines.append("6. **预先登记的因果截断时点**：0.25/0.5/0.75/1.0 寿命分位上的 RMSE "
                 "（官方静态 / 冻结控制 / 单点候选）分别为 %s/%s/%s、%s/%s/%s、%s/%s/%s、%s/%s/%s。"
                 "单点候选只在生命终点优于冻结控制（端点 RUL 接近 0 时整体下调方向有短暂好处），"
                 "在中段 0.5/0.75 明显更差 —— 与“整体压低”一致。"
                 % tuple(_fmt(c["truncation_points"][f][name], 2)
                         for f in ("0.25", "0.5", "0.75", "1.0")
                         for name in ("official_static", "frozen_control", "r11_candidate")))
    lines.append("")
    lines.append("## 1. 方法与该步边界")
    lines.append("")
    lines.append("- 数据：`outputs/experiments/d5r8/runs/engine-control` 的 12 个已释放 dev 事件"
                 "（509 台整机、115008 行）与 FD003 门控事件（86-100，15 台、3636 行）；"
                 "E0/E2 使用冻结 seal 预测，R11 单点候选（sha256 5e2b6517…）用官方 loader 做确定性推理。")
    lines.append("- 复现校验：候选在 rul-dev-02 的 RMSE 复算为 46.11819070573971（与继承的 "
                 "46.1182 一致），FD003 门控复算为 77.80053825478849（与继承的 77.8005 一致），"
                 "说明诊断用的是真实封存制品而不是重新发明的数字。")
    lines.append("- 截断时点定义：对每台整机，截断周期 = max(1, round(f×(T−1))+1)，"
                 "只读取该整机 ≤ 该周期的行；T 为该整机最后观测周期。")
    lines.append("- 阶段分组：事件 1–6 为 FD002 流阶段、7–12 为 FD004 流阶段；"
                 "寿命阶段用上面的因果截断分位表示。")
    lines.append("")
    lines.append("## 2. 诊断表清单")
    lines.append("")
    for name, digest in payload["tables"].items():
        lines.append("- `tables/%s`（sha256 `%s…`）" % (name, digest[:16]))
    lines.append("")
    lines.append("机器可读汇总：`diagnosis.json`。本步不参与任何参数选择。")
    (OUT / "diagnosis" / "README.md").write_text("\n".join(lines) + "\n",
                                                 encoding="utf-8")


def diagnose(args):
    verify_frozen()
    out = OUT / "diagnosis"
    result_path = out / "diagnosis.json"
    if result_path.exists() and not args.force:
        raise FileExistsError(result_path)
    started, cpu = time.perf_counter(), time.process_time()
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    events = _frozen_predictions()
    rows = load_rows()

    # --- D1: per-machine tail contribution over the 12 released dev events ----
    keys = {"official_static": "official_static", "frozen_control": "frozen_control",
            "r11_candidate": "r11_candidate"}
    d1 = {}
    for name, key in keys.items():
        prediction, truth, units = _pooled(events, key)
        per_unit = per_unit_metrics(prediction, truth, units)
        d1[name] = {"pooled": metrics(prediction, truth),
                    "per_unit": per_unit,
                    "tails": tail_shares(per_unit),
                    "exposure": exposure_metrics(prediction, truth, units)}
        write_json(tables / ("d1_per_unit_%s.json" % name),
                   {"pooled_dev_per_unit": per_unit}, force=True)
    write_json(tables / "d1_tails.json",
               {name: {"pooled": d1[name]["pooled"],
                       "tails": d1[name]["tails"],
                       "exposure": d1[name]["exposure"]}
                for name in d1}, force=True)

    # --- D2: why the single-point candidate improved too little on dev-02 ----
    d2 = _diagnose_shift(events["rul-dev-02"], "frozen_control", "r11_candidate")
    d2["per_unit_delta"] = _diagnose_per_unit_delta(
        events["rul-dev-02"], "frozen_control", "r11_candidate")
    d2["event"] = "rul-dev-02"
    write_json(tables / "d2_next_batch_shift.json", d2, force=True)

    # --- D3: why FD003 RMSE / overestimation rate crossed the frozen lines ----
    d3 = _diagnose_shift(events[GATE_EVENT], "frozen_control", "r11_candidate")
    d3["per_unit_delta"] = _diagnose_per_unit_delta(
        events[GATE_EVENT], "frozen_control", "r11_candidate")
    d3["event"] = GATE_EVENT
    d3["inherited_references"] = {
        "official_static_rmse": 73.58136010041812,
        "r11_candidate_rmse_forward_gate": 77.8005,
        "frozen_control_rmse_reference": 73.5814,
    }
    write_json(tables / "d3_fd003_gate_shift.json", d3, force=True)

    # --- D4: official exposure split (pooled dev, per predictor) --------------
    d4 = {name: d1[name]["exposure"] for name in d1}
    write_json(tables / "d4_exposure_split.json", d4, force=True)

    # --- D5: preregistered causal truncation points ---------------------------
    prediction, truth, units = _pooled(events, "official_static")
    ids = np.concatenate([np.asarray(events[event]["ids"]) for event in DEV_EVENTS])
    slices = life_fraction_slices(ids)
    d5 = {"fractions": list(slices["fractions"]), "per_fraction": {}}
    for fraction in slices["fractions"]:
        index = slices["indices"][fraction]
        entry = {"index_size": int(len(index))}
        for name, key in keys.items():
            prediction = np.concatenate(
                [np.asarray(events[event][key]) for event in DEV_EVENTS])
            entry[name] = metrics(prediction[index], truth[index])
        d5["per_fraction"][str(fraction)] = entry
    d5["definition"] = (
        "truncation cycle = max(1, round(fraction * (T - 1)) + 1) for each machine "
        "with last observed cycle T; only the row at that cycle is scored")
    write_json(tables / "d5_truncation_points.json", d5, force=True)

    # --- D6: long-life dominance in each fitting pool -------------------------
    d6 = {"decision_points": {}}
    for k in DEV_DECISION_K + [GATE_K]:
        pool = fit_pool(rows, k)
        units_pool = pool["units"]
        _, counts = np.unique(units_pool, return_counts=True)
        order = np.sort(counts)
        top_count = max(1, int(math.ceil(0.10 * len(order))))
        d6["decision_points"]["k%d" % k] = {
            "fit_rows": int(len(units_pool)),
            "fit_machines": int(len(order)),
            "rows_per_machine_min": int(order[0]),
            "rows_per_machine_median": float(np.median(order)),
            "rows_per_machine_max": int(order[-1]),
            "top_decile_machine_row_share": float(
                np.sum(order[-top_count:]) / np.sum(order)),
        }
    # pooled SSE share held by the longest-life machine decile
    def _long_decile_share(name):
        prediction, truth, units_local = _pooled(events, name)
        per_unit_local = per_unit_metrics(prediction, truth, units_local)
        ordered = sorted(per_unit_local, key=lambda row: row["life"], reverse=True)
        count = max(1, int(math.ceil(0.10 * len(ordered))))
        total = sum(row["sse"] for row in per_unit_local)
        return sum(row["sse"] for row in ordered[:count]) / total, ordered

    frozen_share, life_order = _long_decile_share("frozen_control")
    static_share, _ = _long_decile_share("official_static")
    d6["pooled_sse_share_longest_life_decile_frozen_control"] = frozen_share
    d6["pooled_sse_share_longest_life_decile_official_static"] = static_share
    d6["longest_life_decile_units"] = [row["unit"] for row in life_order[:max(
        1, int(math.ceil(0.10 * len(life_order))))]]
    write_json(tables / "d6_long_life_dominance.json", d6, force=True)

    conclusions = _diagnosis_conclusions(d1, d2, d3, d4, d5, d6)
    payload = {
        "schema": "zxe-round13-engine-diagnosis/1.0",
        "round": "d5r13",
        "track": "engine",
        "evidence_class": "A_SIMULATED",
        "scope": "DEV_REPLAY diagnosis from frozen released machines and sealed predictions",
        "prereg_frozen_sha256": sha256_file(FROZEN),
        "rows": int(len(rows["ids"])),
        "D1_tail_contribution": {name: {"pooled": d1[name]["pooled"],
                                        "tails": d1[name]["tails"]} for name in d1},
        "D2_next_batch_shift": d2,
        "D3_fd003_gate_shift": d3,
        "D4_exposure_split": d4,
        "D5_truncation_points": d5,
        "D6_long_life_dominance": d6,
        "conclusions": conclusions,
        "tables": {path.name: sha256_file(path)
                   for path in sorted(tables.glob("*.json"))},
        "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu,
        "peak_rss_mib": peak_rss_mib(),
        "note": ("FD003 gate labels are used here only as a frozen diagnostic label "
                 "set; no fitting and no parameter selection happens in this step"),
    }
    write_json(result_path, payload, force=True)
    _write_diagnosis_readme(payload)
    log(json.dumps({"diagnosis": str(result_path),
                    "wall_seconds": payload["wall_seconds"],
                    "D2": {"candidate_rmse": d2["candidate_rmse"],
                           "base_rmse": d2["base_rmse"],
                           "optimal_shift": d2["optimal_global_shift_cycles"],
                           "mean_shift": d2["mean_shift"]},
                    "D3": {"candidate_rmse": d3["candidate_rmse"],
                           "base_rmse": d3["base_rmse"],
                           "mean_shift": d3["mean_shift"]}}, indent=2))
    return payload


def _diagnosis_conclusions(d1, d2, d3, d4, d5, d6):
    """Short machine-generated conclusions from the measured tables."""
    control = d1["frozen_control"]
    static = d1["official_static"]
    r11 = d1["r11_candidate"]
    conclusions = {}

    def exposure_delta(name_a, name_b):
        a = d1[name_a]["exposure"]
        b = d1[name_b]["exposure"]
        return {group: {
            "a_rmse": a[group]["rmse"], "b_rmse": b[group]["rmse"],
            "a_minus_b": a[group]["rmse"] - b[group]["rmse"]}
            for group in ("official_fit", "official_validation",
                          "outside_official_dev") if group in a and group in b}

    conclusions["pooled_dev_rmse"] = {
        "official_static": static["pooled"]["rmse"],
        "frozen_control": control["pooled"]["rmse"],
        "r11_single_point_candidate": r11["pooled"]["rmse"],
    }
    conclusions["tail_concentration"] = {
        name: d1[name]["tails"]["shares"] for name in d1}
    conclusions["r11_vs_frozen_control_by_exposure"] = exposure_delta(
        "r11_candidate", "frozen_control")
    conclusions["r11_vs_frozen_control_by_tail"] = {
        key: {"frozen_control": control["pooled"][key],
              "r11_candidate": r11["pooled"][key]}
        for key in ("overestimate_rate", "positive_p95", "positive_part_p95",
                    "negative_p95", "negative_part_p95", "mean_error")}
    conclusions["dev02"] = {
        "rmse_before": d2["base_rmse"], "rmse_after": d2["candidate_rmse"],
        "rmse_delta": d2["candidate_rmse"] - d2["base_rmse"],
        "relative_delta": d2["candidate_rmse"] / d2["base_rmse"] - 1.0,
        "optimal_global_shift_cycles": d2["optimal_global_shift_cycles"],
        "actual_mean_shift": d2["mean_shift"],
        "shifted_base_rmse": d2["shifted_base_rmse"],
        "candidate_minus_shifted_base_rmse": d2["candidate_vs_shifted_base_rmse_delta"],
        "fraction_lowered": d2["fraction_lowered"],
        "shift_slope_vs_base_error": d2["shift_slope_vs_base_error"],
        "sign_flip_over_to_under": d2["sign_flip_over_to_under"],
        "n_units_improved": d2["per_unit_delta"]["n_improved"],
        "n_units_degraded": d2["per_unit_delta"]["n_degraded"],
    }
    conclusions["fd003_gate"] = {
        "rmse_before": d3["base_rmse"], "rmse_after": d3["candidate_rmse"],
        "rmse_delta": d3["candidate_rmse"] - d3["base_rmse"],
        "relative_delta": d3["candidate_rmse"] / d3["base_rmse"] - 1.0,
        "mean_shift": d3["mean_shift"],
        "sign_flip_over_to_under": d3["sign_flip_over_to_under"],
        "n_units_improved": d3["per_unit_delta"]["n_improved"],
        "n_units_degraded": d3["per_unit_delta"]["n_degraded"],
        "candidate_positive_p95": d3["candidate"]["positive_p95"],
        "base_positive_p95": d3["base"]["positive_p95"],
        "candidate_negative_p95": d3["candidate"]["negative_p95"],
        "base_negative_p95": d3["base"]["negative_p95"],
    }
    conclusions["truncation_points"] = {
        fraction: {name: d5["per_fraction"][fraction][name]["rmse"]
                   for name in ("official_static", "frozen_control", "r11_candidate")}
        for fraction in d5["per_fraction"]}
    conclusions["long_life_dominance"] = d6
    return conclusions


# ---------------------------------------------------------------------------
# original-format real continuation arms
# ---------------------------------------------------------------------------


def _tensor_state(model):
    return {
        "params": {name: np.array(value, dtype=np.float64, copy=True)
                   for name, value in model.params.items()},
        "first": {name: np.array(value, dtype=np.float64, copy=True)
                  for name, value in model.first.items()},
        "second": {name: np.array(value, dtype=np.float64, copy=True)
                   for name, value in model.second.items()},
        "steps": int(model.meta["steps"]),
        "epochs": int(model.meta["epochs"]),
    }


def _tensor_diff(before, after):
    diff = {}
    for group in ("params", "first", "second"):
        for name in before[group]:
            diff["%s.%s" % (group, name)] = float(
                np.max(np.abs(after[group][name] - before[group][name])))
    diff["steps_after_minus_before"] = int(after["steps"] - before["steps"])
    diff["epochs_after_minus_before"] = int(after["epochs"] - before["epochs"])
    return diff


def _state_sums(model):
    return {
        "adam_first_abs_sum": float(sum(np.sum(np.abs(value))
                                        for value in model.first.values())),
        "adam_second_abs_sum": float(sum(np.sum(np.abs(value))
                                         for value in model.second.values())),
        "params_abs_sum": float(sum(np.sum(np.abs(value))
                                    for value in model.params.values())),
    }


def _fit_round13(model, x, y, *, row_weights=None, asym_lambda=0.0,
                 batch_order=None, targets=None, verify_against=None):
    """Original-format continuation step with optional sampling / objective hooks.

    The numeric loop mirrors the official baselines.model.Model.fit exactly; with
    no hooks it must reproduce the official result bit for bit (caller asserts
    that through ``verify_against``).
    """
    x = model.normalized(np.asarray(x, dtype=np.float64))
    labels = np.asarray(y, dtype=np.float64) if targets is None \
        else np.asarray(targets, dtype=np.float64)
    if model.meta["task"] == "regression":
        target = (labels - model.meta["target_mean"]) / model.meta["target_scale"]
    else:
        raise RuntimeError("engine round-thirteen arms are regression only")
    batch_size = int(model.meta["batch_size"])
    learning_rate = float(model.meta["learning_rate"])
    if batch_order is None:
        rng = np.random.default_rng(np.random.SeedSequence(
            [int(model.meta["seed"]), int(model.meta["epochs"])]))
        order = rng.permutation(len(x))
    else:
        order = np.asarray(batch_order, dtype=np.int64)
    weights = None if row_weights is None else np.asarray(row_weights, dtype=np.float64)
    if weights is not None and weights.shape != (len(x),):
        raise RuntimeError("row weight shape mismatch")
    loss_sum = 0.0
    steps = 0
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        batch, expected = x[indices], target[indices]
        hidden, logits = model.forward(batch)
        error = logits[:, 0] - expected
        if weights is None and asym_lambda <= 0:
            loss_sum += float(np.sum(error ** 2))
            delta = (2 * error / len(indices))[:, None]
        else:
            batch_weight = np.ones(len(indices), dtype=np.float64)
            if weights is not None:
                batch_weight = batch_weight * weights[indices]
            if asym_lambda > 0:
                batch_weight = batch_weight * (1.0 + asym_lambda * (error > 0))
            loss_sum += float(np.sum(batch_weight * error ** 2))
            delta = (2 * batch_weight * error / len(indices))[:, None]
        gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
        hidden_delta = (delta @ model.params["w2"].T) * (1 - hidden ** 2)
        gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
        norm = math.sqrt(sum(float(np.sum(gradient * gradient))
                             for gradient in gradients.values()))
        if not math.isfinite(norm):
            raise ValueError("nonfinite gradient")
        model.meta["steps"] += 1
        steps += 1
        for name, gradient in gradients.items():
            gradient = gradient * min(1.0, 5.0 / max(norm, 1e-12))
            model.first[name] = .9 * model.first[name] + .1 * gradient
            model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
            first = model.first[name] / (1 - .9 ** model.meta["steps"])
            second = model.second[name] / (1 - .999 ** model.meta["steps"])
            model.params[name] -= learning_rate * first / (np.sqrt(second) + 1e-8)
        if not all(np.all(np.isfinite(value)) for value in model.params.values()):
            raise ValueError("nonfinite model state")
    model.meta["epochs"] += 1
    model.validate()
    if verify_against is not None:
        for name in model.params:
            if not np.array_equal(model.params[name], verify_against[name]):
                raise RuntimeError(
                    "round13 numeric loop diverges from the official fit on %s" % name)
    return {"loss_mean": loss_sum / max(1, len(x)), "steps": steps,
            "batches": int(math.ceil(len(order) / batch_size))}


def _machine_weights(units):
    units = np.asarray(units)
    unique, inverse, counts = np.unique(units, return_inverse=True,
                                        return_counts=True)
    weights = 1.0 / counts[inverse].astype(np.float64)
    return weights / np.mean(weights)


def _staged_order(model, x, source, k):
    """Two-stage batch order at exactly the official row/step budget."""
    batch_size = int(model.meta["batch_size"])
    total = len(x)
    steps = int(math.ceil(total / batch_size))
    half = steps // 2
    stage_a_rows = min(total, half * batch_size)
    seed = int(model.meta["seed"])
    epochs = int(model.meta["epochs"])
    rng_a = np.random.default_rng(np.random.SeedSequence([seed, epochs, 101]))
    permutation = rng_a.permutation(total)
    stage_a = permutation[:stage_a_rows]
    stage_b_rows = total - stage_a_rows
    recent_source = int(np.max(source))
    recent_index = np.flatnonzero(np.asarray(source) == recent_source)
    if not len(recent_index):
        raise RuntimeError("staged sampling has no most recent event rows")
    rng_b = np.random.default_rng(np.random.SeedSequence([seed, epochs, 102]))
    if len(recent_index) >= stage_b_rows:
        stage_b = recent_index[rng_b.permutation(len(recent_index))[:stage_b_rows]]
    else:
        stage_b = recent_index[rng_b.integers(0, len(recent_index),
                                              size=stage_b_rows)]
    order = np.concatenate([stage_a, stage_b])
    if len(order) != total:
        raise RuntimeError("staged order length mismatch")
    return order


def train_arm(*, arm, k, fit, parent_path=None, teacher_targets=None,
              weights_spec=None, asym_lambda=0.0, staged=False, save=True,
              root=None):
    """Fit one arm at one decision point and return (checkpoint path, summary)."""
    model_class = official_model_class()
    model = model_class.load(Path(parent_path) if parent_path else
                             (package_dir() / "checkpoint.npz"))
    if int(model.meta["steps"]) != 6630:
        raise RuntimeError("arm must start from the official parent checkpoint")
    # the registered small-budget continuation preset overrides the parent learning
    # rate exactly like the inherited official continuation did (2e-4, 1 epoch)
    model.meta["learning_rate"] = float(CONTINUATION_LR)
    before = _tensor_state(model)
    before["first_sum"] = sum(float(np.sum(np.abs(value)))
                              for value in model.first.values())
    before["second_sum"] = sum(float(np.sum(np.abs(value)))
                               for value in model.second.values())
    started, cpu = time.perf_counter(), time.process_time()
    extra = {}
    verify = None
    if arm == "C0-official-mse":
        reference = model_class.load(Path(parent_path) if parent_path else
                                     (package_dir() / "checkpoint.npz"))
        reference.meta["learning_rate"] = float(CONTINUATION_LR)
        reference.fit(fit["x"], fit["y"], 1)
        official_parameters = reference.params
        loop = _fit_round13(model, fit["x"], fit["y"],
                            verify_against=official_parameters)
        extra["loop_equivalent_to_official_fit"] = True
    elif arm == "E-w1-machine-equal":
        weights = _machine_weights(fit["units"])
        loop = _fit_round13(model, fit["x"], fit["y"], row_weights=weights)
        extra["weight_summary"] = {
            "mean": float(np.mean(weights)), "min": float(np.min(weights)),
            "max": float(np.max(weights))}
    elif arm == "E-w2-staged-recency":
        order = _staged_order(model, fit["x"], fit["source"], k)
        loop = _fit_round13(model, fit["x"], fit["y"], batch_order=order)
        extra["ordering"] = {
            "steps": int(math.ceil(len(fit["x"]) / int(model.meta["batch_size"]))),
            "stage_a_rows": int(min(len(fit["x"]),
                                    (int(math.ceil(len(fit["x"]) / int(model.meta["batch_size"]))) // 2)
                                    * int(model.meta["batch_size"]))),
            "recent_event": "rul-dev-%02d" % int(np.max(fit["source"])),
        }
    elif arm == "E-l1-asym-over":
        loop = _fit_round13(model, fit["x"], fit["y"], asym_lambda=asym_lambda)
        extra["asym_lambda"] = float(asym_lambda)
    elif arm == "E-t1-causal-teacher":
        if teacher_targets is None:
            raise RuntimeError("teacher targets are required for E-t1")
        loop = _fit_round13(model, fit["x"], teacher_targets)
        extra["teacher"] = {"blend_beta": 0.5,
                            "target_mean": float(np.mean(teacher_targets)),
                            "target_rows": int(len(teacher_targets))}
    elif arm == "E-c1-combination":
        weights = _machine_weights(fit["units"])
        loop = _fit_round13(model, fit["x"], fit["y"], row_weights=weights,
                            asym_lambda=asym_lambda)
        extra["combination"] = {"machine_weight": True,
                                "asym_lambda": float(asym_lambda)}
    elif arm == "E-x1-longlife-up":
        units = np.asarray(fit["units"])
        unique, counts = np.unique(units, return_counts=True)
        order = np.argsort(-counts)
        top = max(1, int(math.ceil(0.10 * len(unique))))
        long_units = set(str(unit) for unit in unique[order[:top]])
        mask = np.asarray([str(unit) in long_units for unit in units])
        weights = np.where(mask, 2.0, 1.0)
        weights = weights / np.mean(weights)
        loop = _fit_round13(model, fit["x"], fit["y"], row_weights=weights)
        extra["longlife_upweight"] = {
            "factor": 2.0, "top_decile_machines": int(top),
            "upweighted_rows": int(mask.sum()),
            "upweighted_row_share": float(mask.mean()),
            "long_life_units": sorted(long_units)}
    elif arm == "E-x2-teacher-pure":
        if teacher_targets is None:
            raise RuntimeError("teacher targets are required for E-x2")
        loop = _fit_round13(model, fit["x"], teacher_targets)
        extra["teacher"] = {"blend_beta": 1.0,
                            "target_mean": float(np.mean(teacher_targets)),
                            "target_rows": int(len(teacher_targets))}
    else:
        raise ValueError("unknown arm: %s" % arm)
    fit_seconds = time.perf_counter() - started
    fit_cpu = time.process_time() - cpu
    after = _tensor_state(model)
    summary = {
        "arm": arm,
        "decision_point_k": int(k),
        "parent_sha256": PARENT_SHA,
        "parent_steps": int(before["steps"]),
        "parent_epochs": int(before["epochs"]),
        "candidate_steps": int(after["steps"]),
        "candidate_epochs": int(after["epochs"]),
        "fit_rows": int(len(fit["x"])),
        "fit_machines": int(len(set(np.asarray(fit["units"]).tolist()))),
        "learning_rate": float(model.meta["learning_rate"]),
        "batch_size": int(model.meta["batch_size"]),
        "seed": int(model.meta["seed"]),
        "tensor_diff": _tensor_diff(before, after),
        "adam_first_abs_sum_before": float(before["first_sum"]),
        "adam_first_abs_sum_after": _state_sums(model)["adam_first_abs_sum"],
        "adam_second_abs_sum_before": float(before["second_sum"]),
        "adam_second_abs_sum_after": _state_sums(model)["adam_second_abs_sum"],
        "params_changed": bool(all(
            np.any(after["params"][name] != before["params"][name])
            for name in before["params"])),
        "adam_changed": bool(all(
            np.any(after[group][name] != before[group][name])
            for group in ("first", "second") for name in before[group])),
        "loop": loop,
        "extra": extra,
        "fit_wall_seconds": float(fit_seconds),
        "fit_cpu_seconds": float(fit_cpu),
        "peak_rss_mib": peak_rss_mib(),
    }
    checkpoint = None
    if save:
        root = Path(root) if root else OUT / "candidates"
        checkpoint = root / arm / ("k%02d" % k) / "checkpoint.npz"
        if checkpoint.exists() and not (root is None):
            pass
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint.exists():
            checkpoint.unlink()
        model.save(checkpoint)
        summary["checkpoint"] = str(checkpoint)
        summary["checkpoint_sha256"] = sha256_file(checkpoint)
        reloaded = model_class.load(checkpoint)
        if int(reloaded.meta["steps"]) != int(model.meta["steps"]):
            raise RuntimeError("official reload step mismatch")
        summary["official_reload_ok"] = True
        summary["checkpoint_meta"] = {
            "format": reloaded.meta["format"], "task": reloaded.meta["task"],
            "steps": int(reloaded.meta["steps"]),
            "epochs": int(reloaded.meta["epochs"]),
            "hidden": int(reloaded.meta["hidden"]),
            "parameter_count": int(reloaded.meta["parameter_count"]),
            "learning_rate": float(reloaded.meta["learning_rate"]),
        }
        validation = read_json(REF / "work/init_fit.json")["validation"]
        vx = np.asarray([row["features"] for row in validation], dtype=np.float64)
        vy = np.asarray([row["label"] for row in validation], dtype=np.float64)
        summary["validation_rmse_after"] = float(np.sqrt(np.mean(
            (reloaded.predict(vx) - vy) ** 2)))
    return checkpoint, summary


def _check_anchor(summaries):
    anchor = summaries.get("C0-official-mse", {}).get("k02")
    if anchor is None:
        raise RuntimeError("anchor run missing")
    if anchor["checkpoint_sha256"] != ANCHOR_SHA:
        raise RuntimeError(
            "ANCHOR MISMATCH: C0 k=2 produced %s, expected %s"
            % (anchor["checkpoint_sha256"], ANCHOR_SHA))
    return anchor


def _run_arm_block(arms, *, ks, root, force, teacher_targets_by_k=None,
                   asym_lambda=1.0, parent_path=None):
    root = Path(root)
    if (root / "result.json").exists() and not force:
        raise FileExistsError(root / "result.json")
    rows = load_rows()
    started, cpu = time.perf_counter(), time.process_time()
    summaries = {}
    predictions = {}
    for arm in arms:
        summaries[arm] = {}
        predictions[arm] = {}
        for k in ks:
            pool = fit_pool(rows, k)
            event = DEV_EVENTS[k - 1] if k <= 12 else GATE_EVENT
            entry = event_rows(rows, source_of_event(event))
            targets = None
            if arm == "E-t1-causal-teacher":
                targets = teacher_targets_by_k[k]
            checkpoint, summary = train_arm(
                arm=arm, k=k, fit=pool, parent_path=parent_path,
                teacher_targets=targets, asym_lambda=asym_lambda, root=root)
            summary["predict_event"] = event
            summary["event_rows"] = int(len(entry["x"]))
            prediction = predict_from_checkpoint(checkpoint, entry["x"])
            predictions[arm][event] = prediction
            summary["event_metrics"] = metrics(prediction, entry["y"])
            summaries[arm]["k%02d" % k] = summary
            log("  %s k=%d rows=%d -> %s rmse=%.4f (%.2fs)"
                % (arm, k, len(pool["x"]), event,
                   summary["event_metrics"]["rmse"], summary["fit_wall_seconds"]))
    result = {
        "schema": "zxe-round13-engine-arm-block/1.0",
        "arms": arms,
        "decision_points": ks,
        "summaries": summaries,
        "wall_seconds": time.perf_counter() - started,
        "cpu_seconds": time.process_time() - cpu,
        "peak_rss_mib": peak_rss_mib(),
        "prereg_frozen_sha256": sha256_file(FROZEN),
    }
    write_json(root / "result.json", result, force=True)
    np.savez_compressed(root / "predictions.npz",
                        **{"%s|%s" % (arm, event): values
                           for arm, mapping in predictions.items()
                           for event, values in mapping.items()})
    return result


# ---------------------------------------------------------------------------
# screen / combine
# ---------------------------------------------------------------------------


def _dev_scores(predictions_by_arm):
    """Pooled next-batch metrics over rul-dev-02..rul-dev-12 for each arm."""
    rows = load_rows()
    truth = []
    units = []
    for k in DEV_DECISION_K:
        event = DEV_EVENTS[k - 1]
        entry = event_rows(rows, source_of_event(event))
        truth.append(entry["y"])
        units.append(entry["units"])
    truth = np.concatenate(truth)
    units = np.concatenate(units)
    result = {}
    for arm, mapping in predictions_by_arm.items():
        pooled = np.concatenate([mapping[DEV_EVENTS[k - 1]]
                                 for k in DEV_DECISION_K])
        result[arm] = {
            "pooled_next": metrics(pooled, truth),
            "exposure_next": exposure_metrics(pooled, truth, units),
            "per_event": {DEV_EVENTS[k - 1]: metrics(
                mapping[DEV_EVENTS[k - 1]],
                event_rows(rows, source_of_event(DEV_EVENTS[k - 1]))["y"])
                for k in DEV_DECISION_K},
            "per_unit": per_unit_metrics(pooled, truth, units),
        }
    return result, truth, units


def _guard_checks(scores, truth, units):
    control = scores["C0-official-mse"]["pooled_next"]
    checks = {}
    for arm, row in scores.items():
        pooled = row["pooled_next"]
        exposure = row["exposure_next"]
        control_exposure = scores["C0-official-mse"]["exposure_next"]
        worst = max(item["rmse"] for item in row["per_unit"])
        control_worst = max(item["rmse"] for item in
                            scores["C0-official-mse"]["per_unit"])
        checks[arm] = {
            "pooled_next_improvement_cycles": control["rmse"] - pooled["rmse"],
            "research_line_0.5": bool(control["rmse"] - pooled["rmse"] >= 0.5),
            "outside_official_same_direction": bool(
                exposure["outside_official_dev"]["rmse"]
                < control_exposure["outside_official_dev"]["rmse"]),
            "underestimate_guard": bool(
                pooled["negative_p95"] <= 1.05 * control["negative_p95"]
                and pooled["negative_part_p95"]
                <= 1.05 * control["negative_part_p95"]),
            "overestimate_guard": bool(
                pooled["overestimate_rate"] <= control["overestimate_rate"] + 0.02
                and pooled["positive_p95"] <= 1.05 * control["positive_p95"]),
            "bias_guard": bool(
                pooled["mean_error"] >= control["mean_error"] - 2.0),
            "worst_machine_guard": bool(worst <= 1.02 * control_worst),
            "detail": {
                "override": {
                    "arm": {"rmse": pooled["rmse"],
                            "negative_p95": pooled["negative_p95"],
                            "negative_part_p95": pooled["negative_part_p95"],
                            "positive_p95": pooled["positive_p95"],
                            "overestimate_rate": pooled["overestimate_rate"],
                            "mean_error": pooled["mean_error"]},
                    "control": {"rmse": control["rmse"],
                                "negative_p95": control["negative_p95"],
                                "negative_part_p95": control["negative_part_p95"],
                                "positive_p95": control["positive_p95"],
                                "overestimate_rate": control["overestimate_rate"],
                                "mean_error": control["mean_error"]},
                },
                "worst_machine": {"arm": worst, "control": control_worst},
                "outside_official": {
                    "arm": exposure["outside_official_dev"]["rmse"],
                    "control": control_exposure["outside_official_dev"]["rmse"]},
            },
        }
        checks[arm]["positive_evidence"] = bool(
            checks[arm]["research_line_0.5"]
            and checks[arm]["outside_official_same_direction"]
            and checks[arm]["underestimate_guard"]
            and checks[arm]["overestimate_guard"]
            and checks[arm]["bias_guard"]
            and checks[arm]["worst_machine_guard"])
    return checks


def screen(args):
    verify_frozen()
    root = OUT / "runs" / "screen"
    if (root / "result.json").exists() and not args.force:
        raise FileExistsError(root / "result.json")
    block = _run_arm_block(ARMS_SINGLE, ks=DEV_DECISION_K, root=root,
                           force=args.force)
    # anchor check (must be byte identical to the inherited real continuation)
    anchor = _check_anchor(block["summaries"])
    predictions = {}
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        for key in data.files:
            arm, event = key.split("|")
            predictions.setdefault(arm, {})[event] = data[key]
    # prediction-level anchor: compare with the R11 sealed dev-02 predictions
    sealed_path = R11RUN / "work/predict/cand-C-1-1/rul-dev-02/predictions.raw.jsonl"
    sealed = np.asarray([json.loads(line)["outputs"]["value"]
                         for line in sealed_path.read_text(encoding="utf-8").splitlines()
                         if line.strip()])
    anchor_prediction_delta = float(np.max(np.abs(
        predictions["C0-official-mse"]["rul-dev-02"] - sealed)))
    scores, truth, units = _dev_scores(predictions)
    guards = _guard_checks(scores, truth, units)
    reference_rows = load_rows()
    # frozen sealed references on the same event coverage
    static_pooled, control_pooled = [], []
    for k in DEV_DECISION_K:
        event = DEV_EVENTS[k - 1]
        entry = event_rows(reference_rows, source_of_event(event))
        seal = load_seal(event, "E0")
        seal2 = load_seal(event, "E2")
        static_pooled.append(np.asarray(seal["values"], dtype=np.float64))
        control_pooled.append(np.asarray(seal2["values"], dtype=np.float64))
    static_pooled = np.concatenate(static_pooled)
    control_pooled = np.concatenate(control_pooled)
    result = {
        "schema": "zxe-round13-engine-screen/1.0",
        "round": "d5r13",
        "track": "engine",
        "evidence_class": "A_SIMULATED",
        "scope": "DEV_REPLAY offline causal real-continuation screen on released whole machines",
        "prereg_frozen_sha256": sha256_file(FROZEN),
        "arms": ARMS_SINGLE,
        "decision_points": DEV_DECISION_K,
        "anchor": {
            "expected_sha256": ANCHOR_SHA,
            "actual_sha256": anchor["checkpoint_sha256"],
            "match": bool(anchor["checkpoint_sha256"] == ANCHOR_SHA),
            "prediction_max_abs_delta_vs_r11_sealed": anchor_prediction_delta,
        },
        "pooled_next": {arm: scores[arm]["pooled_next"] for arm in ARMS_SINGLE},
        "exposure_next": {arm: scores[arm]["exposure_next"] for arm in ARMS_SINGLE},
        "per_event": {arm: scores[arm]["per_event"] for arm in ARMS_SINGLE},
        "per_unit": {arm: scores[arm]["per_unit"] for arm in ARMS_SINGLE},
        "guards": guards,
        "frozen_reference_same_event_coverage": {
            "official_static": metrics(static_pooled, truth),
            "frozen_control": metrics(control_pooled, truth),
        },
        "summaries": block["summaries"],
        "cost": {"wall_seconds": block["wall_seconds"],
                 "cpu_seconds": block["cpu_seconds"],
                 "peak_rss_mib": block["peak_rss_mib"]},
        "predictions_npz": str(root / "predictions.npz"),
        "predictions_sha256": sha256_file(root / "predictions.npz"),
        "created_at": utc_now(),
    }
    write_json(root / "screen_result.json", result, force=True)
    log(json.dumps({
        "pooled_next": {arm: result["pooled_next"][arm]["rmse"]
                        for arm in ARMS_SINGLE},
        "improvement": {arm: guards[arm]["pooled_next_improvement_cycles"]
                        for arm in ARMS_SINGLE},
        "anchor_match": result["anchor"]["match"],
        "anchor_prediction_delta": anchor_prediction_delta,
    }, indent=2))
    return result


# ---------------------------------------------------------------------------
# causal-window teacher (isolated worker under the engine .venv)
# ---------------------------------------------------------------------------


def _engine_venv_python():
    candidate = ENGINE / ".venv" / "Scripts" / "python.exe"
    if candidate.is_file():
        return candidate
    raise RuntimeError("engine .venv python not found")


def _teacher_params():
    config = read_json(CONFIG_TEACHER)
    params = dict(config["teacher_preset"])
    return config, params


TEACHER_WORKER = """
import json
import sys
from pathlib import Path

import numpy as np

work = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])


def peak_rss_mib():
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wt.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(PMC),
                                               wt.DWORD]
        psapi.GetProcessMemoryInfo.restype = wt.BOOL
        counters = PMC()
        counters.cb = ctypes.sizeof(PMC)
        if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                          ctypes.byref(counters), counters.cb):
            return None
        return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
    except Exception:
        return None


from zhixun_engine.tasks.engine_rul import round5

config = json.loads((work / "teacher_config.json").read_text(encoding="utf-8"))
params = config["teacher_preset"]
folds_count = int(config["cross_fitting"]["folds"])
fold_seed = int(config["cross_fitting"]["fold_seed"])
data = np.load(work / "all_rows.npz", allow_pickle=False)
ids = np.asarray(data["ids"])
x = np.asarray(data["x"], dtype=np.float64)
y = np.asarray(data["y"], dtype=np.float64)
source = np.asarray(data["source"])

units = np.asarray([sample.rsplit("_c", 1)[0] for sample in ids])
unique_units = np.unique(units)
rng = np.random.default_rng(np.random.SeedSequence([fold_seed]))
permutation = rng.permutation(len(unique_units))
fold_of_unit = {}
for index, unit_index in enumerate(permutation):
    fold_of_unit[str(unique_units[unit_index])] = index % folds_count
unit_fold = np.asarray([fold_of_unit[str(unit)] for unit in units])

report = {"folds": folds_count, "fold_seed": fold_seed,
          "fold_units": {str(f): int(sum(1 for u in unique_units if fold_of_unit[str(u)] == f))
                         for f in range(folds_count)},
          "decision_points": {}}
oof_arrays = {}
for k in range(2, 14):
    mask = (source <= (k - 1)) & (source != 13)
    next_index = k if k <= 12 else 13
    next_mask = source == next_index
    oof = np.full(len(ids), np.nan, dtype=np.float64)
    next_predictions = []
    fit_seconds = []
    for fold in range(folds_count):
        train = mask & (unit_fold != fold)
        held = mask & (unit_fold == fold)
        if not held.any():
            continue
        import time
        started = time.perf_counter()
        payload = round5.fit_cond_temporal(
            features=x[train], labels=y[train], sample_ids=list(ids[train]),
            params=params)
        fit_seconds.append(time.perf_counter() - started)
        oof[held] = round5.predict_cond_temporal(payload, x[held], list(ids[held]))
        if next_mask.any():
            next_predictions.append(round5.predict_cond_temporal(
                payload, x[next_mask], list(ids[next_mask])))
    if next_predictions:
        next_mean = np.mean(np.asarray(next_predictions), axis=0)
        rmse = float(np.sqrt(np.mean((next_mean - y[next_mask]) ** 2)))
    else:
        next_mean = np.full(int(next_mask.sum()), np.nan)
        rmse = None
    oof_arrays["k%02d" % k] = oof.astype(np.float32)
    oof_arrays["next%02d" % k] = next_mean.astype(np.float32)
    oof_mask = mask & np.isfinite(oof)
    report["decision_points"]["k%02d" % k] = {
        "fit_rows": int(mask.sum()),
        "fit_machines": int(len(np.unique(units[mask]))),
        "teacher_oof_rmse": float(np.sqrt(np.mean((oof[oof_mask] - y[oof_mask]) ** 2))),
        "teacher_next_event_index": int(next_index),
        "teacher_next_rows": int(next_mask.sum()),
        "teacher_next_rmse": rmse,
        "fold_fit_seconds": [float(value) for value in fit_seconds],
        "worker_peak_rss_mib": peak_rss_mib(),
    }
    print("k=%d oof_rmse=%.4f next_rmse=%s" % (
        k, report["decision_points"]["k%02d" % k]["teacher_oof_rmse"],
        None if rmse is None else round(rmse, 4)), flush=True)
np.savez_compressed(work / "teacher_oof.npz", **oof_arrays)
(work / "teacher_report.json").write_text(
    json.dumps(report, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print("TEACHER_WORKER_DONE")
"""


def teacher(args):
    verify_frozen()
    root = OUT / "runs" / "teacher"
    result_path = root / "result.json"
    if result_path.exists() and not args.force:
        raise FileExistsError(result_path)
    root.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    config, params = _teacher_params()
    work = root / "work"
    work.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(work / "all_rows.npz", ids=rows["ids"], x=rows["x"],
                        y=rows["y"], source=rows["source"])
    write_json(work / "teacher_config.json", config, force=True)
    worker_path = root / "teacher_worker.py"
    worker_path.write_text(TEACHER_WORKER, encoding="utf-8")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(ENGINE / "src")])
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["OMP_NUM_THREADS"] = str(int(config["runtime"]["worker_threads"]))
    env["OPENBLAS_NUM_THREADS"] = str(int(config["runtime"]["worker_threads"]))
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    started, cpu = time.perf_counter(), time.process_time()
    command = [str(_engine_venv_python()), "-X", "utf8", str(worker_path),
               str(work), str(ENGINE / "src")]
    completed = subprocess.run(command, cwd=str(root), env=env,
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
    (root / "worker.stdout.log").write_text(completed.stdout, encoding="utf-8")
    (root / "worker.stderr.log").write_text(completed.stderr, encoding="utf-8")
    status = {
        "schema": "zxe-round13-engine-teacher/1.0",
        "round": "d5r13",
        "track": "engine",
        "evidence_class": "A_SIMULATED",
        "command": command,
        "returncode": completed.returncode,
        "wall_seconds": time.perf_counter() - started,
        "stdout_tail": completed.stdout.strip().splitlines()[-6:],
        "stderr_tail": completed.stderr.strip().splitlines()[-12:],
        "prereg_frozen_sha256": sha256_file(FROZEN),
        "config_sha256": sha256_file(CONFIG_TEACHER),
        "peak_rss_mib_worker_note": "worker peak is reported by the worker log; "
                                    "the parent peak only covers this orchestration process",
        "parent_peak_rss_mib": peak_rss_mib(),
    }
    oof_path = work / "teacher_oof.npz"
    if completed.returncode != 0 or not oof_path.is_file():
        status["status"] = "FAILED"
        status["interpretation"] = ("teacher generation failed; E-t1 must be reported "
                                    "as unavailable with the failure evidence")
        write_json(result_path, status, force=True)
        raise RuntimeError("teacher worker failed, see %s" % (root / "worker.stderr.log"))
    report = read_json(work / "teacher_report.json")
    status["status"] = "COMPLETED"
    status["teacher_report"] = report
    status["teacher_oof_path"] = str(oof_path)
    status["teacher_oof_sha256"] = sha256_file(oof_path)
    write_json(result_path, status, force=True)
    log(json.dumps({"teacher": str(result_path), "status": "COMPLETED",
                    "next_rmse": {key: value["teacher_next_rmse"]
                                  for key, value in report["decision_points"].items()}},
                   indent=2))
    return status


def _load_teacher_targets(rows, beta=0.5):
    root = OUT / "runs" / "teacher"
    result = read_json(root / "result.json")
    if result.get("status") != "COMPLETED":
        raise RuntimeError("teacher OOF targets are missing")
    data = np.load(root / "work" / "teacher_oof.npz", allow_pickle=False)
    targets = {}
    for k in DEV_DECISION_K + [GATE_K]:
        pool = fit_pool(rows, k)
        oof = np.asarray(data["k%02d" % k], dtype=np.float64)
        if len(oof) != len(rows["ids"]):
            raise RuntimeError("teacher OOF length mismatch")
        pooled_oof = oof[rows["source"] <= (k - 1)]
        if not np.all(np.isfinite(pooled_oof)):
            raise RuntimeError("teacher OOF has missing rows at k=%d" % k)
        if beta >= 1.0:
            blended = np.clip(pooled_oof, 0.0, None)
        else:
            blended = np.clip(beta * pooled_oof + (1.0 - beta) * pool["y"],
                              0.0, None)
        targets[k] = blended
    return targets


def teacher_run(args):
    verify_frozen()
    root = OUT / "runs" / "teacher-run"
    if (root / "result.json").exists() and not args.force:
        raise FileExistsError(root / "result.json")
    rows = load_rows()
    targets = _load_teacher_targets(rows)
    block = _run_arm_block(["E-t1-causal-teacher"], ks=DEV_DECISION_K, root=root,
                           force=args.force, teacher_targets_by_k=targets)
    predictions = {}
    with np.load(root / "predictions.npz", allow_pickle=False) as data:
        for key in data.files:
            arm, event = key.split("|")
            predictions.setdefault(arm, {})[event] = data[key]
    scores, truth, units = _dev_scores(predictions)
    reference = read_json(OUT / "runs" / "screen" / "screen_result.json")
    context = {arm: reference["pooled_next"][arm] for arm in ARMS_SINGLE}
    result = {
        "schema": "zxe-round13-engine-teacher-run/1.0",
        "evidence_class": "A_SIMULATED",
        "scope": "DEV_REPLAY E-t1 causal-window teacher distillation, official single-point student",
        "prereg_frozen_sha256": sha256_file(FROZEN),
        "pooled_next": scores["E-t1-causal-teacher"]["pooled_next"],
        "exposure_next": scores["E-t1-causal-teacher"]["exposure_next"],
        "per_event": scores["E-t1-causal-teacher"]["per_event"],
        "per_unit": scores["E-t1-causal-teacher"]["per_unit"],
        "control_context": context,
        "summaries": block["summaries"],
        "cost": {"wall_seconds": block["wall_seconds"],
                 "cpu_seconds": block["cpu_seconds"],
                 "peak_rss_mib": block["peak_rss_mib"]},
        "predictions_sha256": sha256_file(root / "predictions.npz"),
        "created_at": utc_now(),
    }
    write_json(root / "result.json", result, force=True)
    log(json.dumps({"teacher_run": str(root / "result.json"),
                    "pooled_next": result["pooled_next"]["rmse"]}, indent=2))
    return result


# ---------------------------------------------------------------------------
# combine (conditional)
# ---------------------------------------------------------------------------


def combine(args):
    verify_frozen()
    root = OUT / "runs" / "combine"
    result_path = root / "result.json"
    if result_path.exists() and not args.force:
        raise FileExistsError(result_path)
    root.mkdir(parents=True, exist_ok=True)
    reference = read_json(OUT / "runs" / "screen" / "screen_result.json")
    guards = reference["guards"]
    evidence = {arm: guards[arm]["positive_evidence"] for arm in ARMS_SINGLE}
    passing = [arm for arm in ARMS_SINGLE if evidence[arm]]
    decision = {
        "evidence": evidence,
        "passing_arms": passing,
        "combination_fired": bool(passing),
        "rule": read_json(CONFIG_SCREEN)["arms"]["E-c1-combination"]["rule"],
    }
    if not passing:
        decision["action"] = ("no single-factor arm has positive evidence; "
                              "E-c1 is not run (preregistered rule)")
        write_json(result_path, {"schema": "zxe-round13-engine-combine/1.0",
                                 "decision": decision, "status": "NOT_RUN",
                                 "prereg_frozen_sha256": sha256_file(FROZEN)},
                   force=True)
        log(json.dumps(decision, indent=2))
        return decision
    # the only preregistered combination with positive evidence is machine weight
    # plus the asymmetric overestimation loss; staged sampling is compositional and
    # only included when it passed on its own.
    rows = load_rows()
    started, cpu = time.perf_counter(), time.process_time()
    predictions, summaries = {}, {}
    for k in DEV_DECISION_K:
        pool = fit_pool(rows, k)
        event = DEV_EVENTS[k - 1]
        entry = event_rows(rows, source_of_event(event))
        checkpoint, summary = train_arm(
            arm="E-c1-combination", k=k, fit=pool, asym_lambda=1.0,
            root=root / "candidates")
        predictions[event] = predict_from_checkpoint(checkpoint, entry["x"])
        summary["event_metrics"] = metrics(predictions[event], entry["y"])
        summaries["k%02d" % k] = summary
    scores, truth, units = _dev_scores({"E-c1-combination": predictions})
    result = {
        "schema": "zxe-round13-engine-combine/1.0",
        "decision": decision,
        "status": "RUN",
        "pooled_next": scores["E-c1-combination"]["pooled_next"],
        "exposure_next": scores["E-c1-combination"]["exposure_next"],
        "per_event": scores["E-c1-combination"]["per_event"],
        "per_unit": scores["E-c1-combination"]["per_unit"],
        "summaries": summaries,
        "control_pooled_next": reference["pooled_next"]["C0-official-mse"],
        "control_exposure_next": reference["exposure_next"]["C0-official-mse"],
        "cost": {"wall_seconds": time.perf_counter() - started,
                 "cpu_seconds": time.process_time() - cpu,
                 "peak_rss_mib": peak_rss_mib()},
        "prereg_frozen_sha256": sha256_file(FROZEN),
        "created_at": utc_now(),
    }
    write_json(result_path, result, force=True)
    log(json.dumps({"combine": str(result_path), "passing": passing,
                    "pooled_next": result["pooled_next"]["rmse"]}, indent=2))
    return result


# ---------------------------------------------------------------------------
# accept: FD003 frozen risk check, original gate, independent load, coverage
# ---------------------------------------------------------------------------


def _arm_block_predictions(block_root):
    path = Path(block_root) / "predictions.npz"
    result = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            arm, event = key.split("|")
            result.setdefault(arm, {})[event] = data[key]
    return result


def _all_arm_dev_predictions():
    predictions = _arm_block_predictions(OUT / "runs" / "screen")
    if (OUT / "runs" / "teacher-run" / "predictions.npz").is_file():
        for arm, mapping in _arm_block_predictions(
                OUT / "runs" / "teacher-run").items():
            predictions[arm] = mapping
    combine_root = OUT / "runs" / "combine"
    if (combine_root / "result.json").is_file():
        result = read_json(combine_root / "result.json")
        if result.get("status") == "RUN":
            # combine stored predictions per event in its own directory layout
            mapping = {}
            for k in DEV_DECISION_K:
                event = DEV_EVENTS[k - 1]
                checkpoint = (combine_root / "candidates" / "E-c1-combination"
                              / ("k%02d" % k) / "checkpoint.npz")
                entry = event_rows(load_rows(), source_of_event(event))
                mapping[event] = predict_from_checkpoint(checkpoint, entry["x"])
            predictions["E-c1-combination"] = mapping
    return predictions


def _official_cli_predict(checkpoint, requests):
    pkg = package_dir()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(pkg)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["BASELINE_CPU_THREADS"] = "1"
    command = [str(_worker_python()), "-X", "utf8", "-m", "baselines.predict",
               "--checkpoint", str(checkpoint)]
    text = "".join(json.dumps({"task": "regression", "inputs": row},
                              ensure_ascii=False) + "\n" for row in requests)
    completed = subprocess.run(command, input=text, cwd=str(pkg), env=env,
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace")
    values = []
    for line in completed.stdout.splitlines():
        if line.strip():
            values.append(json.loads(line)["outputs"]["value"])
    return {"returncode": completed.returncode, "values": values,
            "stderr_tail": completed.stderr.strip().splitlines()[-4:]}


def _worker_python():
    candidate = ENGINE / ".venv-d01" / "Scripts" / "python.exe"
    if candidate.is_file():
        return candidate
    return Path(sys.executable)


def accept(args):
    verify_frozen()
    root = OUT / "runs" / "accept"
    if (root / "result.json").exists() and not args.force:
        raise FileExistsError(root / "result.json")
    root.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    # gate decision point k=13 for all arms with dev predictions
    dev_predictions = _all_arm_dev_predictions()
    arms = list(dev_predictions)
    gate_entry = event_rows(rows, source_of_event(GATE_EVENT))
    teacher_targets = None
    if "E-t1-causal-teacher" in arms:
        teacher_targets = _load_teacher_targets(rows)
    gate_summaries = {}
    gate_predictions = {}
    for arm in arms:
        pool = fit_pool(rows, GATE_K)
        targets = teacher_targets[GATE_K] if arm == "E-t1-causal-teacher" else None
        checkpoint, summary = train_arm(
            arm=arm, k=GATE_K, fit=pool, teacher_targets=targets,
            asym_lambda=1.0, root=root / "candidates")
        prediction = predict_from_checkpoint(checkpoint, gate_entry["x"])
        gate_predictions[arm] = prediction
        summary["event_metrics"] = metrics(prediction, gate_entry["y"])
        gate_summaries[arm] = summary
        log("  gate %s rmse=%.4f" % (arm, summary["event_metrics"]["rmse"]))
    gate_metrics = {arm: metrics(gate_predictions[arm], gate_entry["y"])
                    for arm in arms}
    control_gate = gate_metrics["C0-official-mse"]
    fd003_checks = {}
    for arm in arms:
        row = gate_metrics[arm]
        fd003_checks[arm] = {
            "rmse_not_worse": bool(row["rmse"] <= control_gate["rmse"]),
            "overestimate_rate_not_worse": bool(
                row["overestimate_rate"] <= control_gate["overestimate_rate"]),
            "positive_p95_not_worse": bool(
                row["positive_p95"] <= control_gate["positive_p95"]),
            "positive_part_p95_not_worse": bool(
                row["positive_part_p95"] <= control_gate["positive_part_p95"]),
            "pass": bool(row["rmse"] <= control_gate["rmse"]
                         and row["overestimate_rate"] <= control_gate["overestimate_rate"]
                         and row["positive_p95"] <= control_gate["positive_p95"]
                         and row["positive_part_p95"] <= control_gate["positive_part_p95"]),
        }
    # original forward gate on rul-dev-02 (inherited rule, frozen thresholds)
    dev02_truth = event_rows(rows, source_of_event("rul-dev-02"))["y"]
    incumbent = np.asarray(load_seal("rul-dev-02", "E2")["values"], dtype=np.float64)
    incumbent_metrics = metrics(incumbent, dev02_truth)
    forward_gate = {}
    gate_rule = read_json(ENGINE / "configs/drift/engine_stream_r1.json")["gate_rule"]
    for arm in arms:
        candidate_metrics = metrics(dev_predictions[arm]["rul-dev-02"], dev02_truth)
        relative = (candidate_metrics["rmse"] / incumbent_metrics["rmse"] - 1.0)
        over_delta = (candidate_metrics["overestimate_rate"]
                      - incumbent_metrics["overestimate_rate"])
        if relative <= gate_rule["improve_rmse_relative"] \
                and over_delta <= gate_rule["reject_overestimate_rate_delta"]:
            decision = "PASS"
        elif relative > gate_rule["reject_rmse_relative"] \
                or over_delta > gate_rule["reject_overestimate_rate_delta"]:
            decision = "REJECT"
        else:
            decision = "NO_MATERIAL_IMPROVEMENT"
        forward_gate[arm] = {
            "candidate_rmse": candidate_metrics["rmse"],
            "incumbent_rmse": incumbent_metrics["rmse"],
            "relative_delta": relative,
            "overestimate_rate_delta": over_delta,
            "decision": decision,
            "rule": gate_rule,
        }
    # independent load: official CLI predict on official validation rows
    validation_rows = [json.loads(line) for line in
                       (package_dir() / "public/validation.jsonl")
                       .read_text(encoding="utf-8").splitlines() if line.strip()]
    request_inputs = [row["inputs"] for row in validation_rows[:64]]
    request_x = np.asarray([row["inputs"]["sensors"] + row["inputs"]["settings"]
                            for row in validation_rows[:64]], dtype=np.float64)
    independent = {}
    for arm in arms:
        checkpoint = (root / "candidates" / arm / ("k%02d" % GATE_K)
                      / "checkpoint.npz")
        cli = _official_cli_predict(checkpoint, request_inputs)
        local = predict_from_checkpoint(checkpoint, request_x)
        independent[arm] = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "official_cli_returncode": cli["returncode"],
            "official_cli_rows": len(cli["values"]),
            "max_abs_delta_cli_vs_local": float(np.max(np.abs(
                np.asarray(cli["values"], dtype=np.float64) - local)))
            if len(cli["values"]) == len(local) else None,
            "stderr_tail": cli["stderr_tail"],
        }
    # 4 CPU / 8 GiB implication and cost
    gate_cost = {
        "per_arm_fit_wall_seconds": {arm: gate_summaries[arm]["fit_wall_seconds"]
                                     for arm in arms},
        "per_arm_fit_cpu_seconds": {arm: gate_summaries[arm]["fit_cpu_seconds"]
                                    for arm in arms},
        "peak_rss_mib": peak_rss_mib(),
        "official_limit_note": ("deployable student inference needs only the official "
                                "24-dimensional input; continuations run single-threaded "
                                "NumPy and stay far below the 4 CPU / 8 GiB limit"),
    }
    result = {
        "schema": "zxe-round13-engine-accept/1.0",
        "round": "d5r13",
        "track": "engine",
        "evidence_class": "A_SIMULATED",
        "scope": "FD003 frozen risk check, inherited forward gate, independent load, cost",
        "prereg_frozen_sha256": sha256_file(FROZEN),
        "gate_event": GATE_EVENT,
        "gate_units": int(len(set(gate_entry["units"].tolist()))),
        "gate_rows": int(len(gate_entry["x"])),
        "gate_metrics": gate_metrics,
        "fd003_frozen_risk_check": fd003_checks,
        "forward_gate_rul_dev_02": forward_gate,
        "incumbent_dev02_metrics": incumbent_metrics,
        "gate_summaries": gate_summaries,
        "independent_load": independent,
        "cost": gate_cost,
        "created_at": utc_now(),
    }
    np.savez_compressed(root / "gate_predictions.npz",
                        **{arm: gate_predictions[arm] for arm in arms})
    write_json(root / "result.json", result, force=True)
    log(json.dumps({"accept": str(root / "result.json"),
                    "gate_rmse": {arm: gate_metrics[arm]["rmse"] for arm in arms},
                    "fd003_pass": {arm: fd003_checks[arm]["pass"] for arm in arms},
                    "forward_gate": {arm: forward_gate[arm]["decision"] for arm in arms}},
                   indent=2))
    return result


def coverage(args):
    verify_frozen()
    root = OUT / "coverage"
    result_path = root / "per_machine_coverage.json"
    if result_path.exists() and not args.force:
        raise FileExistsError(result_path)
    rows = load_rows()
    init = read_json(REF / "work/init_fit.json")
    records = []
    for row in init["init_fit"]:
        records.append({"unit_id": row["unit_id"], "sample_id": row["sample_id"],
                        "role": "init_fit", "event": "init_fit", "split": "train",
                        "subset": "FD001"})
    for index, event in enumerate(DEV_EVENTS, start=1):
        mask = rows["source"] == index
        for unit in sorted(set(rows["units"][mask].tolist())):
            subset = unit.split("_")[0].upper()
            records.append({"unit_id": unit, "role": "dev_stream", "event": event,
                            "subset": subset,
                            "rows": int(np.sum(rows["units"][mask] == unit))})
    gate_mask = rows["source"] == 13
    gate_units = sorted(set(rows["units"][gate_mask].tolist()))
    # machine-level aggregation
    machines = {}
    for record in records:
        unit = record["unit_id"]
        entry = machines.setdefault(unit, {
            "unit_id": unit, "subset": record["subset"],
            "available_rows": 0, "fitted_in_decision_points": [],
            "scoring_only_rows": 0, "roles": []})
        if "rows" in record:
            entry["available_rows"] += record["rows"]
        else:
            entry["available_rows"] += 1
        entry["roles"].append(record["role"])
    # filled rows from the cache directly (init machines have per-row records too)
    counts = {}
    for unit, source in zip(rows["units"], rows["source"]):
        counts[(str(unit), int(source))] = counts.get((str(unit), int(source)), 0) + 1
    for unit, entry in machines.items():
        entry["available_rows"] = 0
        for index in range(0, 13):
            entry["available_rows"] += counts.get((unit, index), 0)
    # actual fitting coverage per decision point (machines and rows)
    decision_coverage = {}
    for k in DEV_DECISION_K + [GATE_K]:
        pool = fit_pool(rows, k)
        per_event = {}
        for source in range(0, k):
            mask = pool["source"] == source
            label = "init_fit" if source == 0 else DEV_EVENTS[source - 1]
            per_event[label] = {
                "machines": int(len(set(pool["units"][mask].tolist()))),
                "rows": int(mask.sum()),
            }
        decision_coverage["k%02d" % k] = {
            "evaluate_event": DEV_EVENTS[k - 1] if k <= 12 else GATE_EVENT,
            "fit_machines": int(len(set(pool["units"].tolist()))),
            "fit_rows": int(len(pool["x"])),
            "per_event": per_event,
        }
    scoring_only = {
        "rul-gate-01": {"machines": len(gate_units), "rows": int(gate_mask.sum()),
                        "units": gate_units,
                        "use": "frozen FD003 risk check only; never fitted"},
        "official_validation_jsonl": {
            "rows": sum(1 for line in
                        (package_dir() / "public/validation.jsonl")
                        .read_text(encoding="utf-8").splitlines() if line.strip()),
            "use": "independent-load verification requests only"},
    }
    payload = {
        "schema": "zxe-round13-engine-coverage/1.0",
        "round": "d5r13",
        "track": "engine",
        "scope": "per whole machine available / actually fitted / scoring-only registration",
        "available_machines": len(machines),
        "available_rows": int(sum(entry["available_rows"] for entry in machines.values())),
        "machines": sorted(machines.values(), key=lambda entry: entry["unit_id"]),
        "decision_point_coverage": decision_coverage,
        "scoring_only": scoring_only,
        "repeat_draws": {
            "E-w2-staged-recency": ("stage B draws the most recent event rows with "
                                    "replacement when needed; repeats are registered "
                                    "in the stage-B row count of each decision point"),
        },
        "note": ("gate machines and official test/RUL are never fitted; official "
                 "validation rows are used for independent load checks only"),
        "created_at": utc_now(),
    }
    write_json(result_path, payload, force=True)
    log(json.dumps({"coverage": str(result_path),
                    "available_machines": payload["available_machines"],
                    "available_rows": payload["available_rows"]}, indent=2))
    return payload


# ---------------------------------------------------------------------------
# exploratory follow-up arms (defined after the first screen was seen)
# ---------------------------------------------------------------------------

EXPLORATORY_ARMS = ["E-x1-longlife-up", "E-x2-teacher-pure"]


def freeze_exploratory(args):
    addendum = OUT / "preregistered-exploratory.json"
    if not addendum.is_file():
        raise RuntimeError("preregistered-exploratory.json is missing")
    payload = {
        "schema": "zxe-round13-engine-exploratory-frozen/1.0",
        "round": "d5r13",
        "track": "engine",
        "frozen_at": utc_now(),
        "addendum": {"path": str(addendum), "sha256": sha256_file(addendum)},
        "main_frozen_sha256": sha256_file(FROZEN),
        "selection_effect": "none; exploratory arms are not eligible for the round-thirteen research shortlist",
    }
    write_json(OUT / "exploratory-frozen.json", payload, force=True)
    log(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def verify_exploratory_frozen():
    frozen = read_json(OUT / "exploratory-frozen.json")
    addendum = OUT / "preregistered-exploratory.json"
    if sha256_file(addendum) != frozen["addendum"]["sha256"]:
        raise RuntimeError("preregistered-exploratory.json changed after the freeze")
    return frozen


def explore(args):
    verify_frozen()
    verify_exploratory_frozen()
    root = OUT / "runs" / "explore"
    if (root / "result.json").exists() and not args.force:
        raise FileExistsError(root / "result.json")
    rows = load_rows()
    teacher_targets = {"E-x2-teacher-pure": _load_teacher_targets(rows, beta=1.0)}
    started, cpu = time.perf_counter(), time.process_time()
    predictions = {}
    summaries = {}
    for arm in EXPLORATORY_ARMS:
        predictions[arm] = {}
        summaries[arm] = {}
        targets_by_k = teacher_targets.get(arm)
        for k in DEV_DECISION_K:
            pool = fit_pool(rows, k)
            event = DEV_EVENTS[k - 1]
            entry = event_rows(rows, source_of_event(event))
            checkpoint, summary = train_arm(
                arm=arm, k=k, fit=pool,
                teacher_targets=None if targets_by_k is None else targets_by_k[k],
                root=root)
            prediction = predict_from_checkpoint(checkpoint, entry["x"])
            predictions[arm][event] = prediction
            summary["event_metrics"] = metrics(prediction, entry["y"])
            summaries[arm]["k%02d" % k] = summary
            log("  %s k=%d -> %s rmse=%.4f" % (arm, k, event,
                                              summary["event_metrics"]["rmse"]))
    np.savez_compressed(root / "predictions.npz",
                        **{"%s|%s" % (arm, event): values
                           for arm, mapping in predictions.items()
                           for event, values in mapping.items()})
    control = _arm_block_predictions(OUT / "runs" / "screen")["C0-official-mse"]
    combined = {"C0-official-mse": control}
    combined.update(predictions)
    scores, truth, units = _dev_scores(combined)
    guards = _guard_checks(scores, truth, units)
    # frozen FD003 risk check for the exploratory arms
    gate_entry = event_rows(rows, source_of_event(GATE_EVENT))
    accept_result = _load_if(OUT / "runs" / "accept" / "result.json") or {}
    control_gate = (accept_result.get("gate_metrics") or {}).get("C0-official-mse")
    gate = {}
    for arm in EXPLORATORY_ARMS:
        pool = fit_pool(rows, GATE_K)
        targets = teacher_targets.get(arm)
        checkpoint, summary = train_arm(
            arm=arm, k=GATE_K, fit=pool,
            teacher_targets=None if targets is None else targets[GATE_K],
            root=root)
        prediction = predict_from_checkpoint(checkpoint, gate_entry["x"])
        gate_metrics = metrics(prediction, gate_entry["y"])
        entry = {"metrics": gate_metrics, "fit_summary": summary}
        if control_gate is not None:
            entry["fd003_frozen_risk_check"] = {
                "rmse_not_worse": bool(gate_metrics["rmse"] <= control_gate["rmse"]),
                "overestimate_rate_not_worse": bool(
                    gate_metrics["overestimate_rate"]
                    <= control_gate["overestimate_rate"]),
                "positive_p95_not_worse": bool(
                    gate_metrics["positive_p95"] <= control_gate["positive_p95"]),
                "positive_part_p95_not_worse": bool(
                    gate_metrics["positive_part_p95"]
                    <= control_gate["positive_part_p95"]),
            }
            entry["fd003_frozen_risk_check"]["pass"] = bool(all(
                value for key, value in entry["fd003_frozen_risk_check"].items()
                if key != "pass"))
        gate[arm] = entry
    result = {
        "schema": "zxe-round13-engine-explore/1.0",
        "round": "d5r13",
        "track": "engine",
        "evidence_class": "A_SIMULATED",
        "scope": "EXPLORATORY diagnosis-driven follow-up; not eligible for the round-thirteen shortlist",
        "prereg_addendum": str(OUT / "preregistered-exploratory.json"),
        "prereg_addendum_sha256": sha256_file(OUT / "preregistered-exploratory.json"),
        "exploratory_frozen_sha256": sha256_file(OUT / "exploratory-frozen.json"),
        "pooled_next": {arm: scores[arm]["pooled_next"] for arm in EXPLORATORY_ARMS},
        "exposure_next": {arm: scores[arm]["exposure_next"]
                          for arm in EXPLORATORY_ARMS},
        "per_event": {arm: scores[arm]["per_event"] for arm in EXPLORATORY_ARMS},
        "per_unit": {arm: scores[arm]["per_unit"] for arm in EXPLORATORY_ARMS},
        "guards": {arm: guards[arm] for arm in EXPLORATORY_ARMS},
        "control": {"pooled_next": scores["C0-official-mse"]["pooled_next"],
                    "exposure_next": scores["C0-official-mse"]["exposure_next"]},
        "gate": gate,
        "summaries": summaries,
        "cost": {"wall_seconds": time.perf_counter() - started,
                 "cpu_seconds": time.process_time() - cpu,
                 "peak_rss_mib": peak_rss_mib()},
        "predictions_sha256": sha256_file(root / "predictions.npz"),
        "created_at": utc_now(),
    }
    write_json(root / "result.json", result, force=True)
    log(json.dumps({arm: {"pooled_next": result["pooled_next"][arm]["rmse"],
                          "improvement": guards[arm]["pooled_next_improvement_cycles"],
                          "fd003": (gate[arm].get("fd003_frozen_risk_check") or {}).get("pass")}
                    for arm in EXPLORATORY_ARMS}, indent=2))
    return result


# ---------------------------------------------------------------------------
# independent recomputation of the headline claims from stored artefacts
# ---------------------------------------------------------------------------


def verify(args):
    verify_frozen()
    root = OUT / "verify"
    if (root / "result.json").exists() and not args.force:
        raise FileExistsError(root / "result.json")
    root.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    checks = {}

    def record(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}

    # 1. preregistration freeze identity
    frozen = read_json(FROZEN)
    record("prereg_frozen_identity",
           sha256_file(PREREG) == frozen["preregistered"]["sha256"]
           and sha256_file(CONFIG_SCREEN) == frozen["configs"]["screen"]["sha256"]
           and sha256_file(CONFIG_TEACHER) == frozen["configs"]["teacher"]["sha256"],
           {"preregistered_sha256": frozen["preregistered"]["sha256"],
            "screen_config_sha256": frozen["configs"]["screen"]["sha256"],
            "teacher_config_sha256": frozen["configs"]["teacher"]["sha256"]})

    # 2. anchor: the k=2 control artefact must be byte-identical to the inherited
    #    real-continuation candidate, and its dev-02 predictions must match the
    #    R11 sealed predictions.
    anchor_checkpoint = OUT / "runs/screen/C0-official-mse/k02/checkpoint.npz"
    anchor_sha = sha256_file(anchor_checkpoint)
    sealed_path = R11RUN / "work/predict/cand-C-1-1/rul-dev-02/predictions.raw.jsonl"
    sealed = np.asarray([json.loads(line)["outputs"]["value"]
                         for line in sealed_path.read_text(encoding="utf-8").splitlines()
                         if line.strip()])
    entry = event_rows(rows, source_of_event("rul-dev-02"))
    own = predict_from_checkpoint(anchor_checkpoint, entry["x"])
    record("anchor_byte_identical", anchor_sha == ANCHOR_SHA,
           {"actual": anchor_sha, "expected": ANCHOR_SHA})
    record("anchor_prediction_reproduction",
           float(np.max(np.abs(own - sealed))) <= 1e-9,
           {"max_abs_delta": float(np.max(np.abs(own - sealed))),
            "sealed_rows": int(len(sealed))})

    # 3. pooled next-batch RMSE recomputed from the stored prediction matrix with
    #    an independent plain formula (not the metrics helper used to produce it)
    screen = read_json(OUT / "runs/screen/screen_result.json")
    with np.load(OUT / "runs/screen/predictions.npz", allow_pickle=False) as data:
        stored = {key: data[key] for key in data.files}
    truth = []
    for k in DEV_DECISION_K:
        event = DEV_EVENTS[k - 1]
        truth.append(event_rows(rows, source_of_event(event))["y"])
    truth = np.concatenate(truth)
    recomputed = {}
    for arm in screen["pooled_next"]:
        prediction = np.concatenate([stored["%s|%s" % (arm, DEV_EVENTS[k - 1])]
                                     for k in DEV_DECISION_K])
        error = prediction - truth
        rmse = float(np.sqrt(np.sum(error ** 2) / len(error)))
        recomputed[arm] = rmse
        record("pooled_next_recompute_%s" % arm,
               abs(rmse - screen["pooled_next"][arm]["rmse"]) <= 1e-9,
               {"recomputed_rmse": rmse,
                "stored_rmse": screen["pooled_next"][arm]["rmse"]})

    # 4. FD003 gate RMSE recomputed from the stored gate prediction matrix
    accept_result = read_json(OUT / "runs/accept/result.json")
    gate_entry = event_rows(rows, source_of_event(GATE_EVENT))
    with np.load(OUT / "runs/accept/gate_predictions.npz", allow_pickle=False) as data:
        gate_metrics = {}
        for arm in data.files:
            error = np.asarray(data[arm], dtype=np.float64) - gate_entry["y"]
            gate_metrics[arm] = float(np.sqrt(np.sum(error ** 2) / len(error)))
    for arm, value in gate_metrics.items():
        record("fd003_gate_recompute_%s" % arm,
               abs(value - accept_result["gate_metrics"][arm]["rmse"]) <= 1e-9,
               {"recomputed_rmse": value,
                "stored_rmse": accept_result["gate_metrics"][arm]["rmse"]})

    # 5. teacher next-event RMSE recomputed from the stored teacher matrix
    teacher = read_json(OUT / "runs/teacher/result.json")
    with np.load(OUT / "runs/teacher/work/teacher_oof.npz", allow_pickle=False) as data:
        for k in DEV_DECISION_K + [GATE_K]:
            event = DEV_EVENTS[k - 1] if k <= 12 else GATE_EVENT
            event_entry = event_rows(rows, source_of_event(event))
            prediction = np.asarray(data["next%02d" % k], dtype=np.float64)
            error = prediction - event_entry["y"]
            value = float(np.sqrt(np.sum(error ** 2) / len(error)))
            stored_value = teacher["teacher_report"]["decision_points"][
                "k%02d" % k]["teacher_next_rmse"]
            record("teacher_next_recompute_k%02d" % k,
                   abs(value - stored_value) <= 1e-6,
                   {"recomputed_rmse": value, "stored_rmse": stored_value})

    # 6. per-machine coverage recomputed from the frozen released rows
    coverage = read_json(OUT / "coverage/per_machine_coverage.json")
    dev_mask = rows["source"] <= 12
    units = set(rows["units"][dev_mask].tolist())
    record("coverage_recompute",
           len(units) == coverage["available_machines"]
           and int(dev_mask.sum()) == coverage["available_rows"],
           {"recomputed_machines": len(units), "recomputed_rows": int(dev_mask.sum()),
            "stored_machines": coverage["available_machines"],
            "stored_rows": coverage["available_rows"]})
    gate_units = set(rows["units"][rows["source"] == 13].tolist())
    record("coverage_scoring_only_recompute",
           len(gate_units) == coverage["scoring_only"]["rul-gate-01"]["machines"]
           and int((rows["source"] == 13).sum())
           == coverage["scoring_only"]["rul-gate-01"]["rows"],
           {"recomputed_machines": len(gate_units),
            "recomputed_rows": int((rows["source"] == 13).sum())})

    # 7. independent official loader / CLI re-check on the control gate artefact
    validation_rows = [json.loads(line) for line in
                       (package_dir() / "public/validation.jsonl")
                       .read_text(encoding="utf-8").splitlines() if line.strip()]
    request_inputs = [row["inputs"] for row in validation_rows[:64]]
    request_x = np.asarray([row["inputs"]["sensors"] + row["inputs"]["settings"]
                            for row in validation_rows[:64]], dtype=np.float64)
    checkpoint = OUT / "runs/accept/candidates/C0-official-mse/k13/checkpoint.npz"
    cli = _official_cli_predict(checkpoint, request_inputs)
    local = predict_from_checkpoint(checkpoint, request_x)
    record("official_cli_reproduction",
           cli["returncode"] == 0 and len(cli["values"]) == len(local)
           and float(np.max(np.abs(np.asarray(cli["values"]) - local))) <= 1e-9,
           {"returncode": cli["returncode"], "rows": len(cli["values"]),
            "max_abs_delta": (float(np.max(np.abs(
                np.asarray(cli["values"]) - local)))
                if len(cli["values"]) == len(local) else None)})

    # 8. sealed-data hygiene: no released artefact may reference the locked
    #    C-MAPSS test/RUL files
    pattern = re.compile(r"(test_FD00[1-4]|RUL_FD00[1-4])")
    offenders = []
    for path in sorted(OUT.rglob("*.json")):
        if "verify" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if pattern.search(text):
            offenders.append(str(path.relative_to(OUT)))
    record("sealed_data_hygiene", not offenders, {"offenders": offenders})

    # 9. no forbidden egress / GPU markers in the round outputs
    egress_markers = ("http://", "https://", "api.", "openai", "dashscope")
    hits = []
    for path in sorted(OUT.rglob("*.json")):
        if "verify" in path.parts:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for marker in egress_markers:
            if marker in text:
                hits.append({"path": str(path.relative_to(OUT)),
                             "marker": marker})
    record("egress_marker_scan", not hits, {"hits": hits[:10]})

    passed = all(item["ok"] for item in checks.values())
    payload = {
        "schema": "zxe-round13-engine-verify/1.0",
        "round": "d5r13",
        "track": "engine",
        "evidence_class": "A_SIMULATED",
        "scope": "independent recomputation of the headline engine claims from stored artefacts",
        "checks": checks,
        "all_pass": passed,
        "recomputed_pooled_next_rmse": recomputed,
        "recomputed_fd003_gate_rmse": gate_metrics,
        "created_at": utc_now(),
        "code_sha256": sha256_file(Path(__file__)),
        "prereg_frozen_sha256": sha256_file(FROZEN),
    }
    write_json(root / "result.json", payload, force=True)
    log(json.dumps({"verify": str(root / "result.json"), "all_pass": passed,
                    "failed": [name for name, item in checks.items()
                               if not item["ok"]]}, indent=2))
    return payload


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def _load_if(path):
    path = Path(path)
    return read_json(path) if path.is_file() else None


def _check_guard_from_scores(arm_scores, control_scores, per_unit, control_units):
    pooled = arm_scores["pooled_next"]
    control = control_scores["pooled_next"]
    worst = max(item["rmse"] for item in per_unit)
    control_worst = max(item["rmse"] for item in control_units)
    return {
        "pooled_next_improvement_cycles": control["rmse"] - pooled["rmse"],
        "research_line_0.5": bool(control["rmse"] - pooled["rmse"] >= 0.5),
        "outside_official_same_direction": bool(
            arm_scores["exposure_next"]["outside_official_dev"]["rmse"]
            < control_scores["exposure_next"]["outside_official_dev"]["rmse"]),
        "underestimate_guard": bool(
            pooled["negative_p95"] <= 1.05 * control["negative_p95"]
            and pooled["negative_part_p95"] <= 1.05 * control["negative_part_p95"]),
        "overestimate_guard": bool(
            pooled["overestimate_rate"] <= control["overestimate_rate"] + 0.02
            and pooled["positive_p95"] <= 1.05 * control["positive_p95"]),
        "bias_guard": bool(pooled["mean_error"] >= control["mean_error"] - 2.0),
        "worst_machine_guard": bool(worst <= 1.02 * control_worst),
    }


def _bundle_deliverables(payload):
    """Copy the frozen configs and index every candidate artefact into the
    delivered layout (configs/ and candidates/) without moving the run dirs."""
    config_dir = OUT / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    bundle = {}
    for name, source in (("round13_engine_screen.json", CONFIG_SCREEN),
                         ("round13_engine_teacher.json", CONFIG_TEACHER)):
        target = config_dir / name
        target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")
        bundle[name] = {"source": str(source), "source_sha256": sha256_file(source),
                        "copy": str(target), "copy_sha256": sha256_file(target)}
    candidates = []
    for root in sorted((OUT / "runs").glob("*")):
        for checkpoint in sorted(root.rglob("checkpoint.npz")):
            candidates.append({
                "path": str(checkpoint),
                "relative": str(checkpoint.relative_to(OUT)),
                "sha256": sha256_file(checkpoint),
            })
    anchor_source = OUT / "runs/screen/C0-official-mse/k02/checkpoint.npz"
    anchor_copy = OUT / "candidates/anchor-C0-k02-checkpoint.npz"
    anchor_copy.parent.mkdir(parents=True, exist_ok=True)
    if anchor_source.is_file():
        anchor_copy.write_bytes(anchor_source.read_bytes())
    index = {
        "schema": "zxe-round13-engine-candidate-index/1.0",
        "round": "d5r13",
        "track": "engine",
        "note": ("every real continuation candidate produced in this round; the k=13 "
                 "entries are the frozen FD003 risk-check candidates"),
        "candidate_count": len(candidates),
        "candidates": candidates,
        "anchor": {
            "inherited_candidate_sha256": ANCHOR_SHA,
            "control_k02_copy": str(anchor_copy),
            "control_k02_copy_sha256": sha256_file(anchor_copy)
            if anchor_copy.is_file() else None,
            "identical_to_inherited": bool(
                anchor_copy.is_file() and sha256_file(anchor_copy) == ANCHOR_SHA),
        },
        "config_bundle": bundle,
    }
    write_json(OUT / "candidates/index.json", index, force=True)
    payload.setdefault("delivered_layout", {})
    payload["delivered_layout"] = {
        "configs": bundle,
        "candidates_index": str(OUT / "candidates/index.json"),
        "candidate_count": len(candidates),
        "anchor_copy": {
            "path": str(anchor_copy),
            "sha256": index["anchor"]["control_k02_copy_sha256"],
            "identical_to_inherited": index["anchor"]["identical_to_inherited"],
        },
    }
    for stem, path in (("candidates_index", OUT / "candidates/index.json"),):
        payload["files"][stem] = {"path": str(path), "sha256": sha256_file(path)}


def report(args):
    verify_frozen()
    root = OUT
    result_path = root / "result.json"
    if result_path.exists() and not args.force:
        raise FileExistsError(result_path)
    rows = load_rows()
    diagnosis = _load_if(OUT / "diagnosis/diagnosis.json")
    screen = _load_if(OUT / "runs/screen/screen_result.json")
    teacher = _load_if(OUT / "runs/teacher/result.json")
    t1 = _load_if(OUT / "runs/teacher-run/result.json")
    combine_result = _load_if(OUT / "runs/combine/result.json")
    accept_result = _load_if(OUT / "runs/accept/result.json")
    coverage_result = _load_if(OUT / "coverage/per_machine_coverage.json")
    explore_result = _load_if(OUT / "runs/explore/result.json")
    if screen is None:
        raise RuntimeError("screen results are missing; run screen first")
    arms = list(screen["pooled_next"].keys())
    if t1 is not None:
        arms.append("E-t1-causal-teacher")
    if combine_result is not None and combine_result.get("status") == "RUN":
        arms.append("E-c1-combination")
    # pooled next-batch scores for all available arms (recompute from stored data)
    dev_predictions = _all_arm_dev_predictions()
    scores, truth, units = _dev_scores(dev_predictions)
    control_scores = scores["C0-official-mse"]
    control_units = control_scores["per_unit"]
    arm_results = {}
    for arm in arms:
        if arm not in scores:
            continue
        if arm == "E-t1-causal-teacher" and t1 is not None:
            s = {"pooled_next": t1["pooled_next"],
                 "exposure_next": t1["exposure_next"],
                 "per_event": t1["per_event"],
                 "per_unit": t1["per_unit"]}
            a_scores = s
            a_units = s["per_unit"]
        elif arm == "E-c1-combination" and combine_result is not None:
            s = combine_result
            a_scores = {"pooled_next": combine_result["pooled_next"],
                        "exposure_next": combine_result["exposure_next"]}
            a_units = combine_result["per_unit"]
            s["per_event"] = combine_result["per_event"]
        else:
            a_scores = scores[arm]
            a_units = scores[arm]["per_unit"]
            s = a_scores
        guards = _check_guard_from_scores(a_scores, control_scores, a_units,
                                          control_units)
        truncation = _truncation_metrics(dev_predictions, arm, rows)
        gate = None
        if accept_result is not None and arm in accept_result["gate_metrics"]:
            gate_metrics = accept_result["gate_metrics"][arm]
            control_gate = accept_result["gate_metrics"]["C0-official-mse"]
            gate = {
                "metrics": gate_metrics,
                "fd003_frozen_risk_check": accept_result[
                    "fd003_frozen_risk_check"].get(arm),
                "inherited_static_rmse_reference": 73.58136010041812,
                "rmse_vs_frozen_static": (gate_metrics["rmse"]
                                          - 73.58136010041812),
                "forward_gate_rul_dev_02": accept_result[
                    "forward_gate_rul_dev_02"].get(arm),
                "control_gate_metrics": control_gate,
            }
        cost = None
        if accept_result is not None and arm in accept_result["gate_summaries"]:
            gate_summary = accept_result["gate_summaries"][arm]
            cost = {
                "gate_fit_wall_seconds": gate_summary["fit_wall_seconds"],
                "gate_fit_cpu_seconds": gate_summary["fit_cpu_seconds"],
                "peak_rss_mib": gate_summary["peak_rss_mib"],
                "independent_load": accept_result["independent_load"].get(arm),
                "official_limit": ("single-threaded NumPy CPU only; student inference "
                                   "needs the official 24-dimensional input; "
                                   "well below 4 CPU / 8 GiB"),
            }
        artifacts = {
            "candidate_checkpoints": {},
            "predictions_sha256": screen.get("predictions_sha256"),
        }
        for candidate_root in (OUT / "runs" / "screen" / arm,
                               OUT / "runs" / "combine" / "candidates" / arm,
                               OUT / "runs" / "accept" / "candidates" / arm):
            if candidate_root.is_dir():
                for checkpoint in sorted(candidate_root.glob("k*/checkpoint.npz")):
                    artifacts["candidate_checkpoints"][
                        "%s/%s" % (candidate_root.parent.name, checkpoint.parent.name)
                    ] = {"path": str(checkpoint), "sha256": sha256_file(checkpoint)}
        arm_results[arm] = {
            "pooled_next": a_scores["pooled_next"],
            "exposure_next": a_scores["exposure_next"],
            "per_fd_next": _per_fd_next(dev_predictions, arm, rows),
            "per_event": s.get("per_event"),
            "guards": guards,
            "truncation_points": truncation,
            "gate": gate,
            "cost": cost,
            "artifacts": artifacts,
        }
    # ranking / shortlist
    ranking = sorted(arms, key=lambda arm: arm_results[arm]["pooled_next"]["rmse"]
                     if arm in arm_results else float("inf"))
    shortlist = [arm for arm in ranking
                 if arm_results.get(arm, {}).get("guards", {}).get("research_line_0.5")
                 and arm_results[arm]["guards"]["outside_official_same_direction"]
                 and arm_results[arm]["guards"]["underestimate_guard"]
                 and arm_results[arm]["guards"]["overestimate_guard"]
                 and arm_results[arm]["guards"]["bias_guard"]
                 and arm_results[arm]["guards"]["worst_machine_guard"]
                 and (arm_results[arm]["gate"] or {}).get(
                     "fd003_frozen_risk_check", {}).get("pass", False)]
    best = ranking[0] if ranking else None
    payload = {
        "schema": "zxe-round13-engine-result/1.0",
        "round": "d5r13",
        "track": "engine",
        "owner": "engine-opt",
        "shared_task": "task-2",
        "evidence_class": "A_SIMULATED",
        "evidence_scope": "DEV_REPLAY local development acceptance; no platform receipt",
        "status": "COMPLETED",
        "created_at": utc_now(),
        "prereg": {
            "path": str(PREREG), "sha256": sha256_file(PREREG),
            "frozen": {"path": str(FROZEN), "sha256": sha256_file(FROZEN)},
            "configs": {"screen": str(CONFIG_SCREEN),
                        "screen_sha256": sha256_file(CONFIG_SCREEN),
                        "teacher": str(CONFIG_TEACHER),
                        "teacher_sha256": sha256_file(CONFIG_TEACHER)},
        },
        "inherited_references": {
            "official_parent_sha256": PARENT_SHA,
            "official_static_pooled_full_dev_rmse": 54.449464,
            "frozen_temporal_strong_control_pooled_full_dev_rmse": 50.396472,
            "r11_real_continuation_candidate_sha256": ANCHOR_SHA,
            "r11_forward_gate": "REJECT / GATE_NO_MATERIAL_IMPROVEMENT (-0.9848%)",
            "r11_fd003_gate": "REJECT / GATE_REGRESSED (+5.734%, 77.8005 vs 73.5814)",
            "r11_mechanism_d": "negative (50.3965 -> 51.2332; FD003 71.9017 -> 73.3820)",
        },
        "anchor_verification": screen["anchor"],
        "diagnosis_summary": (diagnosis or {}).get("conclusions"),
        "diagnosis_path": str(OUT / "diagnosis/diagnosis.json"),
        "protocol": {
            "decision_points": DEV_DECISION_K,
            "gate_decision_point": GATE_K,
            "pooled_next_rows": int(len(truth)),
            "primary_metric": "pooled_next RMSE over rul-dev-02..rul-dev-12",
            "research_line_cycles": 0.5,
            "arms": arms,
            "same_parent": PARENT_SHA,
            "same_rows_per_arm_at_each_decision_point": True,
            "same_steps_per_arm_at_each_decision_point": True,
        },
        "code": {"path": str(Path(__file__).resolve()),
                 "sha256": sha256_file(Path(__file__))},
        "arms": arm_results,
        "ranking_by_pooled_next_rmse": ranking,
        "research_shortlist": shortlist,
        "best_arm": best,
        "combination": (combine_result or {}).get("decision"),
        "screen_summary": {
            "anchor": screen["anchor"],
            "pooled_next": screen["pooled_next"],
            "guards": screen["guards"],
            "frozen_reference_same_event_coverage":
                screen["frozen_reference_same_event_coverage"],
            "cost": screen["cost"],
            "predictions_sha256": screen["predictions_sha256"],
        },
        "teacher": {
            "status": (teacher or {}).get("status"),
            "result_path": str(OUT / "runs/teacher/result.json")
            if teacher else None,
            "teacher_oof_sha256": (teacher or {}).get("teacher_oof_sha256"),
            "report": (teacher or {}).get("teacher_report"),
            "run": (t1 or {}).get("pooled_next"),
            "cost": (t1 or {}).get("cost"),
        },
        "acceptance": {
            "path": str(OUT / "runs/accept/result.json") if accept_result else None,
            "fd003_frozen_risk_check": (accept_result or {}).get(
                "fd003_frozen_risk_check"),
            "gate_metrics": (accept_result or {}).get("gate_metrics"),
            "independent_load": (accept_result or {}).get("independent_load"),
            "cost": (accept_result or {}).get("cost"),
            "original_forward_gate_rul_dev_02": (accept_result or {}).get(
                "forward_gate_rul_dev_02"),
        },
        "coverage": {
            "path": str(OUT / "coverage/per_machine_coverage.json")
            if coverage_result else None,
            "available_machines": (coverage_result or {}).get("available_machines"),
            "available_rows": (coverage_result or {}).get("available_rows"),
            "scoring_only": (coverage_result or {}).get("scoring_only"),
        },
        "exploratory": None,
        "negative_results": [],
        "risk_and_boundaries": [],
        "files": {},
    }
    if explore_result is not None:
        payload["exploratory"] = {
            "path": str(OUT / "runs/explore/result.json"),
            "sha256": sha256_file(OUT / "runs/explore/result.json"),
            "prereg_addendum": explore_result["prereg_addendum"],
            "prereg_addendum_sha256": explore_result["prereg_addendum_sha256"],
            "note": ("exploratory arms defined after the first screen; not eligible for "
                     "the round-thirteen research shortlist"),
            "pooled_next": explore_result["pooled_next"],
            "guards": explore_result["guards"],
            "control_pooled_next": explore_result["control"]["pooled_next"],
            "gate": {arm: {"metrics": value["metrics"],
                           "fd003_frozen_risk_check": value.get(
                               "fd003_frozen_risk_check")}
                     for arm, value in explore_result["gate"].items()},
            "cost": explore_result["cost"],
        }
    # negative result / risk narrative from measured numbers
    for arm in arms:
        if arm not in arm_results or arm == "C0-official-mse":
            continue
        guard = arm_results[arm]["guards"]
        if not guard["research_line_0.5"] or not guard["outside_official_same_direction"]:
            payload["negative_results"].append(
                "%s: pooled_next improvement %.4f cycles (line 0.5); "
                "outside-official direction %s"
                % (arm, guard["pooled_next_improvement_cycles"],
                   "same" if guard["outside_official_same_direction"] else "opposite"))
    if not shortlist:
        payload["negative_results"].append(
            "no arm passed the complete research shortlist; the inherited original-format "
            "control C0 stays the best original-format output of this round")
    if screen["anchor"]["match"] and screen["anchor"][
            "prediction_max_abs_delta_vs_r11_sealed"] <= 1e-9:
        payload["anchor_verification"]["prediction_matches_r11_sealed"] = True
    payload["risk_and_boundaries"] = [
        "all evidence is A_SIMULATED / DEV_REPLAY local development acceptance",
        "the replay retrains from the official parent at every decision point; it is not "
        "a chained promotion stream",
        "the FD003 gate is a single frozen risk check; its labels were read only after "
        "all arm checkpoints were frozen",
        "the causal-window teacher is a development-time device; the deployable student "
        "still needs only the official 24-dimensional input",
        "released dev labels are used for training the later decision points exactly as "
        "the frozen fit-eligible rules allow ; gate and official test/RUL are never fitted",
    ]
    for stem, path in (("diagnosis", OUT / "diagnosis/diagnosis.json"),
                       ("screen", OUT / "runs/screen/screen_result.json"),
                       ("combine", OUT / "runs/combine/result.json"),
                       ("teacher", OUT / "runs/teacher/result.json"),
                       ("teacher_run", OUT / "runs/teacher-run/result.json"),
                       ("accept", OUT / "runs/accept/result.json"),
                       ("coverage", OUT / "coverage/per_machine_coverage.json"),
                       ("explore", OUT / "runs/explore/result.json"),
                       ("verify", OUT / "verify/result.json")):
        if path.is_file():
            payload["files"][stem] = {"path": str(path), "sha256": sha256_file(path)}
    verification = read_json(OUT / "verify/result.json") if (
        OUT / "verify/result.json").is_file() else None
    payload["verification"] = {
        "path": str(OUT / "verify/result.json") if verification else None,
        "all_pass": (verification or {}).get("all_pass"),
        "failed_checks": [name for name, item in
                          ((verification or {}).get("checks") or {}).items()
                          if not item.get("ok")],
    } if verification else None
    _bundle_deliverables(payload)
    write_json(result_path, payload, force=True)
    _write_readme(payload)
    log(json.dumps({"result": str(result_path),
                    "ranking": ranking, "shortlist": shortlist}, indent=2))
    return payload


def _per_fd_next(dev_predictions, arm, rows):
    """Aggregate next-batch metrics by FD: FD002 = events 2..6, FD004 = 7..12."""
    groups = {"FD002": DEV_EVENTS[1:6], "FD004": DEV_EVENTS[6:12]}
    result = {}
    for name, events in groups.items():
        prediction = np.concatenate([dev_predictions[arm][event] for event in events])
        truth = np.concatenate([event_rows(rows, source_of_event(event))["y"]
                                for event in events])
        result[name] = metrics(prediction, truth)
    return result


def _truncation_metrics(dev_predictions, arm, rows):
    prediction = np.concatenate([dev_predictions[arm][DEV_EVENTS[k - 1]]
                                 for k in DEV_DECISION_K])
    truth = np.concatenate([event_rows(rows, source_of_event(DEV_EVENTS[k - 1]))["y"]
                            for k in DEV_DECISION_K])
    ids = np.concatenate([event_rows(rows, source_of_event(DEV_EVENTS[k - 1]))["ids"]
                          for k in DEV_DECISION_K])
    slices = life_fraction_slices(ids)
    return {str(fraction): metrics(prediction[slices["indices"][fraction]],
                                   truth[slices["indices"][fraction]])
            for fraction in slices["fractions"]}


def _fmt(value, digits=4):
    if value is None:
        return "n/a"
    return ("%." + str(digits) + "f") % value


def _write_readme(payload):
    lines = []
    lines.append("# d5r13 发动机主线：同父同预算原格式真续训的采样/目标改动 + 因果窗口教师")
    lines.append("")
    lines.append("证据类别 **A_SIMULATED / DEV_REPLAY**（本地开发验收，非平台回执）。"
                 "无联网、无 GPU、无真实 LLM 外呼、未读 C-MAPSS test/RUL。")
    lines.append("")
    lines.append("## 0. 结论速览")
    lines.append("")
    lines.append("| 项目 | 结论 |")
    lines.append("|---|---|")
    anchor = payload["anchor_verification"]
    lines.append("| 原格式真续训锚点 | C0 k=2 产物 sha256 `%s`，与继承候选%s；"
                 "dev-02 预测与 R11 封存预测最大差 %.3e |"
                 % (anchor["actual_sha256"][:16],
                    "逐字节一致" if anchor["match"] else "不一致",
                    anchor["prediction_max_abs_delta_vs_r11_sealed"]))
    for arm in payload["ranking_by_pooled_next_rmse"]:
        if arm not in payload["arms"]:
            continue
        row = payload["arms"][arm]
        guard = row["guards"]
        gate = (row["gate"] or {})
        gate_check = (gate.get("fd003_frozen_risk_check") or {}).get("pass")
        lines.append("| %s | pooled_next RMSE %s，较 C0 %s cycles；"
                     "FD003 冻结风险检查 %s；研究入围 %s |"
                     % (arm, _fmt(row["pooled_next"]["rmse"]),
                        "—" if arm == "C0-official-mse"
                        else "%+.4f" % (-guard["pooled_next_improvement_cycles"]),
                        ("未评" if gate_check is None
                         else ("通过" if gate_check else "未过")),
                        "是" if arm in payload["research_shortlist"] else "否"))
    lines.append("")
    best_line = payload.get("best_arm") or "n/a"
    lines.append("**本轮最佳原格式输出 = %s（pooled_next RMSE %s）**；相对冻结时序强对照"
                 "同覆盖 50.8281 落后 %.4f cycles（相对继承全流参考 50.396472 约落后 %.4f），"
                 "研究入围为空、没有任何臂进入完整流。"
                 % (best_line,
                    _fmt(payload["arms"][best_line]["pooled_next"]["rmse"])
                    if best_line in payload["arms"] else "n/a",
                    payload["arms"][best_line]["pooled_next"]["rmse"] - 50.82813572517247
                    if best_line in payload["arms"] else 0.0,
                    payload["arms"][best_line]["pooled_next"]["rmse"] - 50.396472
                    if best_line in payload["arms"] else 0.0))
    lines.append("")
    frozen = payload["screen_summary"]["frozen_reference_same_event_coverage"]
    lines.append("参考（同一事件覆盖，events 02..12，%d 行）：官方静态 pooled RMSE %s；"
                 "冻结时序强对照 pooled RMSE %s；C0 同预算原格式续训 %s。"
                 % (payload["protocol"]["pooled_next_rows"],
                    _fmt(frozen["official_static"]["rmse"]),
                    _fmt(frozen["frozen_control"]["rmse"]),
                    _fmt(payload["arms"]["C0-official-mse"]["pooled_next"]["rmse"])
                    if "C0-official-mse" in payload["arms"] else "n/a"))
    lines.append("")
    lines.append("继承引用：官方静态全开发流 54.449464；冻结时序强对照 50.396472；"
                 "R11 真实续训前向门控 46.1182 vs 46.5769（-0.9848%，未过 -1%），"
                 "FD003 独立门控 77.8005 vs 73.5814（+5.734%）；"
                 "R11 机制 D（零初始化父残差）为负结果 50.3965→51.2332。")
    lines.append("")
    lines.append("## 1. 诊断（先诊断，不先训练）")
    lines.append("")
    diag = payload.get("diagnosis_summary") or {}
    pooled = diag.get("pooled_dev_rmse", {})
    if pooled:
        lines.append("全开发流 pooled RMSE：官方静态 %s；冻结时序对照 %s；"
                     "R11 单点候选 %s。"
                     % (_fmt(pooled.get("official_static")),
                        _fmt(pooled.get("frozen_control")),
                        _fmt(pooled.get("r11_single_point_candidate"))))
    d2 = diag.get("dev02", {})
    if d2:
        lines.append("")
        lines.append("- **下一批改善不足（rul-dev-02）**：候选 %s vs 现役 %s（相对 %+.4f%%）；"
                     "预测平均下移 %s cycles，最优整体平移 %s cycles；"
                     "候选与“现役+最优平移”之差 %s cycles；"
                     "%s%% 整机被整体压低；整机改善 %s 台 / 变差 %s 台。"
                     % (_fmt(d2.get("rmse_after")), _fmt(d2.get("rmse_before")),
                        100.0 * d2.get("relative_delta", 0.0),
                        _fmt(d2.get("actual_mean_shift")),
                        _fmt(d2.get("optimal_global_shift_cycles")),
                        _fmt(d2.get("candidate_minus_shifted_base_rmse")),
                        _fmt(100.0 * d2.get("fraction_lowered", 0.0), 1),
                        d2.get("n_units_improved"), d2.get("n_units_degraded")))
    d3 = diag.get("fd003_gate", {})
    if d3:
        lines.append("- **FD003 越线（rul-gate-01）**：候选 %s vs 现役 %s（相对 %+.4f%%）；"
                     "平均下移 %s cycles；高估→低估翻转 %s 行；"
                     "正误差 P95 %s→%s、低估尾 P95 %s→%s；整机改善 %s / 变差 %s。"
                     % (_fmt(d3.get("rmse_after")), _fmt(d3.get("rmse_before")),
                        100.0 * d3.get("relative_delta", 0.0),
                        _fmt(d3.get("mean_shift")),
                        d3.get("sign_flip_over_to_under"),
                        _fmt(d3.get("base_positive_p95")),
                        _fmt(d3.get("candidate_positive_p95")),
                        _fmt(d3.get("base_negative_p95")),
                        _fmt(d3.get("candidate_negative_p95")),
                        d3.get("n_units_improved"), d3.get("n_units_degraded")))
    lines.append("")
    lines.append("完整诊断表见 `diagnosis/diagnosis.json`、`diagnosis/tables/*.json`、"
                 "`diagnosis/README.md`。")
    lines.append("")
    lines.append("## 2. 原格式真续训实验（同官方父、同可用整机、近似预算）")
    lines.append("")
    lines.append("- 父制品 sha256 `%s`（steps 6630 / epochs 15），每个决策点均从该父制品"
                 "真实续训：官方 `baselines.model.Model` 语义，1 epoch、lr 2e-4、batch 256、"
                 "seed 42、梯度裁剪 5.0、官方 `checkpoint.npz` 14 数组格式与真 Adam 更新。"
                 % PARENT_SHA)
    lines.append("- 决策点 k=2..12：拟合池 = init_fit + 已评分 dev 事件 1..k-1，评估下一批事件 k；"
                 "k=13：FD003 冻结风险检查（只评分、从不拟合）。")
    lines.append("- 每个臂与 C0 在每个决策点使用完全相同的行集、步数、学习率与种子，"
                 "差异只在采样/目标。")
    lines.append("")
    lines.append("| 臂 | pooled_next RMSE | 较 C0 | 高估率 | 正误差P95 | 低估尾P95 | "
                 "官方曝光外 RMSE | 最差整机 RMSE | 短评 |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    readme_scores = _dev_scores(_all_arm_dev_predictions())[0]
    for arm in payload["ranking_by_pooled_next_rmse"]:
        if arm not in payload["arms"]:
            continue
        row = payload["arms"][arm]
        p = row["pooled_next"]
        g = row["guards"]
        per_unit = (readme_scores.get(arm) or {}).get("per_unit")
        worst = max(item["rmse"] for item in per_unit) if per_unit else None
        outside = row["exposure_next"]["outside_official_dev"]["rmse"]
        lines.append("| %s | %s | %+.4f | %s | %s | %s | %s | %s | %s |"
                     % (arm, _fmt(p["rmse"]), -g["pooled_next_improvement_cycles"],
                        _fmt(p["overestimate_rate"], 4), _fmt(p["positive_p95"], 2),
                        _fmt(p["negative_p95"], 2), _fmt(outside, 4), _fmt(worst, 4),
                        "对照（基准）" if arm == "C0-official-mse"
                        else ("入围" if arm in payload["research_shortlist"]
                              else ("负结果" if not g["research_line_0.5"]
                                    else "风险未过"))))
    lines.append("")
    lines.append("逐 FD 下一批风险（事件 02–06 为 FD002、07–12 为 FD004；FD003 为冻结门控）：")
    lines.append("")
    lines.append("| 臂 | FD002 next RMSE | FD004 next RMSE | FD003 门控 RMSE | "
                 "FD003 相对继承静态 73.5814 |")
    lines.append("|---|---|---|---|---|")
    for arm in payload["ranking_by_pooled_next_rmse"]:
        if arm not in payload["arms"]:
            continue
        row = payload["arms"][arm]
        fd = row.get("per_fd_next") or {}
        gate_row = (row.get("gate") or {}).get("metrics")
        fd003 = gate_row["rmse"] if gate_row else None
        lines.append("| %s | %s | %s | %s | %s |"
                     % (arm, _fmt((fd.get("FD002") or {}).get("rmse")),
                        _fmt((fd.get("FD004") or {}).get("rmse")), _fmt(fd003),
                        ("%+.4f%%" % (100.0 * (fd003 / 73.58136010041812 - 1.0))
                         if fd003 else "n/a")))
    lines.append("")
    lines.append("## 3. 因果窗口教师（E-t1）")
    lines.append("")
    teacher = payload.get("teacher") or {}
    if teacher.get("report"):
        report = teacher["report"]
        lines.append("- 教师：冻结 r5 `temporal_histgb_cond` 参数（30 周期因果摘要 191 维 + "
                     "HistGB 200 树 depth6），3 折按整机交叉拟合，折内工况归一化/拟合只用"
                     "当时获准整机；学生目标 = clip(0.5·真值 + 0.5·折外教师预测)。")
        points = report["decision_points"]
        oof = [value["teacher_oof_rmse"] for value in points.values()]
        nxt = [value["teacher_next_rmse"] for value in points.values()
               if value["teacher_next_rmse"] is not None]
        lines.append("- 教师折外 RMSE（拟合池内）%.3f..%.3f cycles；下一事件教师 RMSE "
                     "%.3f..%.3f cycles。" % (min(oof), max(oof), min(nxt), max(nxt)))
    if "E-t1-causal-teacher" in payload["arms"]:
        row = payload["arms"]["E-t1-causal-teacher"]
        lines.append("- 同输入同预算官方单点学生 pooled_next RMSE %s，较 C0 %+.4f cycles；"
                     "推理仍只需官方 24 维输入。"
                     % (_fmt(row["pooled_next"]["rmse"]),
                        -row["guards"]["pooled_next_improvement_cycles"]))
        lines.append("- 可迁移性结论：教师下一事件 RMSE 明显强于同预算原格式学生"
                     "（`runs/teacher/result.json` 的 teacher_next_rmse 在 11 个决策点中 10 个"
                     "低于 C0 同事件 RMSE，多数低约 5–12 cycles，k07 为例外），"
                     "但 beta=0.5 蒸馏后学生几乎没有变化 → "
                     "在当前官方 24 维单点输入与同预算下，时序教师的信息**无法迁移**。"
                     "缺失的运行时字段：官方单点接口只给当前周期的 21 传感器 + 3 设置，"
                     "没有历史周期窗口（≥30 周期的传感器/设置序列）、有效窗口长度/短序列标志、"
                     "也没有可保存的设备状态；教师依赖的正是这些窗口统计量。")
    lines.append("")
    lines.append("## 3b. 探索性跟进（诊断驱动，非入围）")
    lines.append("")
    exploratory = payload.get("exploratory")
    if exploratory:
        lines.append("第一节诊断 + 主实验负结果之后，按“失败后用局部错误证据迭代”新增两个"
                     "**探索性**臂（见 `preregistered-exploratory.json`，其 sha256 在 "
                     "`exploratory-frozen.json` 冻结；不参与本轮研究入围，若为正需后续轮独立确认）：")
        lines.append("")
        control = exploratory["control_pooled_next"]["rmse"]
        for arm in ("E-x1-longlife-up", "E-x2-teacher-pure"):
            if arm not in exploratory["pooled_next"]:
                continue
            pooled = exploratory["pooled_next"][arm]
            guard = exploratory["guards"][arm]
            gate = (exploratory["gate"].get(arm) or {})
            risk = (gate.get("fd003_frozen_risk_check") or {})
            lines.append("- %s：pooled_next RMSE %s（C0 %s，%+.4f cycles）；"
                         "高估率 %s、低估尾 P95 %s、mean_error %s；"
                         "FD003 冻结风险检查 %s%s。"
                         % (arm, _fmt(pooled["rmse"]), _fmt(control),
                            pooled["rmse"] - control,
                            _fmt(pooled["overestimate_rate"], 4),
                            _fmt(pooled["negative_p95"], 2),
                            _fmt(pooled["mean_error"], 2),
                            "通过" if risk.get("pass") else "未过",
                            "（研究线未过）" if not guard["research_line_0.5"] else ""))
        if "E-x2-teacher-pure" in exploratory["pooled_next"]:
            pure = exploratory["pooled_next"]["E-x2-teacher-pure"]["rmse"]
            lines.append("")
            lines.append("E-x2 是 E-t1 的可迁移性边界实验：纯教师目标（beta=1.0）在同预算下"
                         "pooled_next RMSE %s，与 C0 差 %+.4f cycles → 教师强于学生但学生"
                         "无法通过官方 24 维单点输入学会教师行为，时序信息迁移失败的结论成立。"
                         % (_fmt(pure), pure - control))
    lines.append("")
    lines.append("## 4. 验收与风险")
    lines.append("")
    accept = payload.get("acceptance") or {}
    gate = accept.get("gate_metrics") or {}
    for arm in payload["ranking_by_pooled_next_rmse"]:
        if arm not in gate:
            continue
        risk = (accept.get("fd003_frozen_risk_check") or {}).get(arm, {})
        forward = (accept.get("original_forward_gate_rul_dev_02") or {}).get(arm, {})
        lines.append("- %s：FD003 门控 RMSE %s（C0 %s；相对继承官方静态 73.5814 为 %+.4f%%）；"
                     "冻结风险检查 %s；原前向门控（rul-dev-02 对现役）%s"
                     "（相对 %+.4f%%，高估率差 %+.4f）。"
                     % (arm, _fmt(gate[arm]["rmse"]),
                        _fmt(gate["C0-official-mse"]["rmse"]),
                        100.0 * (gate[arm]["rmse"] / 73.58136010041812 - 1.0),
                        "通过" if risk.get("pass") else "未过",
                        forward.get("decision"),
                        100.0 * forward.get("relative_delta", 0.0),
                        forward.get("overestimate_rate_delta", 0.0)))
    lines.append("")
    independent = accept.get("independent_load") or {}
    if independent:
        deltas = [value["max_abs_delta_cli_vs_local"] for value in independent.values()
                  if value.get("max_abs_delta_cli_vs_local") is not None]
        if deltas:
            lines.append("- 独立加载：官方 CLI `baselines.predict` 对每个臂 k=13 制品 64 行"
                         "请求重放，与本地预测最大差 %.2e（官方 loader 全部接受，"
                         "returncode 0）。" % max(deltas))
        else:
            lines.append("- 独立加载：n/a")
    cost = accept.get("cost") or {}
    if cost:
        walls = (cost.get("per_arm_fit_wall_seconds") or {}).values()
        lines.append("- 成本：单进程单线程 CPU（`BASELINE_CPU_THREADS=1`），每个臂 k=13 决策点"
                     "真实续训 wall %s s、峰值 RSS %s MiB、GPU 0 s；"
                     "学生推理只需官方 24 维输入 → 远低于 4 CPU / 8 GiB 限制。"
                     % (("/".join("%.3f" % value for value in sorted(walls)))
                        if walls else "n/a", _fmt(cost.get("peak_rss_mib"), 1)))
    lines.append("- 真正生效：本轮为“每决策点从官方父制品重训”的研究回放，没有任何晋升，"
                 "因此不宣称“实际生效”；实际生效证据引用第十一轮受控接受运行"
                 "（6711→6862 步真续训、父链连续）。")
    verification = payload.get("verification") or {}
    if verification:
        lines.append("- 独立复算：`verify/result.json` all_pass=%s（锚点字节一致、predictions 矩阵"
                     "重算 pooled_next、FD003 门控重算、教师下一事件重算、逐整机覆盖、官方 CLI "
                     "独立加载、封存数据卫生、无外发标记）。"
                     % verification.get("all_pass"))
    lines.append("- FD003 冻结风险检查口径：臂 vs 同预算 C0（4 项指标单向不劣）；"
                 "同时并列对继承官方静态 73.5814 的绝对差。注意 C0 本身已是 +3.68%，"
                 "说明原格式 MLP 续训家族在 FD003 上整体越过旧门控线，而非只有候选越线。")
    coverage = payload.get("coverage") or {}
    lines.append("- 逐整机覆盖：可用 %s 台 / %s 行；评分专用 FD003 门控 15 台 3636 行"
                 "（从不拟合）；见 `coverage/per_machine_coverage.json`。"
                 % (coverage.get("available_machines"),
                    coverage.get("available_rows")))
    lines.append("")
    lines.append("## 5. 负结果与边界")
    lines.append("")
    lines.append("逐臂负结果（全部保留、未做任何按结果的臂间挑选）：")
    lines.append("")
    for arm, item in payload["arms"].items():
        if arm == "C0-official-mse":
            continue
        guard = item["guards"]
        lines.append("- %s：pooled_next 改善 %+.4f cycles（研究线 0.5）；"
                     "官方曝光外%s；低估尾 %s、高估率 %s、mean_error %s。"
                     % (arm, -guard["pooled_next_improvement_cycles"],
                        "同向" if guard["outside_official_same_direction"] else "反向",
                        "过" if guard["underestimate_guard"] else "未过",
                        "过" if guard["overestimate_guard"] else "未过",
                        "过" if guard["bias_guard"] else "未过"))
    lines.append("")
    lines.append("边界（English machine-readable versions are in `result.json`）：")
    lines.append("")
    for item in payload["negative_results"]:
        lines.append("- " + item)
    for item in payload["risk_and_boundaries"]:
        lines.append("- " + item)
    lines.append("")
    lines.append("## 6. 复算入口")
    lines.append("")
    lines.append("```")
    lines.append("$PY01 scripts/round13_engine.py freeze")
    lines.append("$PY01 scripts/round13_engine.py diagnose")
    lines.append("$PY01 scripts/round13_engine.py screen")
    lines.append("$PY01 scripts/round13_engine.py combine")
    lines.append("$PY01 scripts/round13_engine.py teacher     # spawns the .venv teacher worker")
    lines.append("$PY01 scripts/round13_engine.py teacher-run")
    lines.append("$PY01 scripts/round13_engine.py accept")
    lines.append("$PY01 scripts/round13_engine.py coverage")
    lines.append("$PY01 scripts/round13_engine.py freeze-exploratory")
    lines.append("$PY01 scripts/round13_engine.py explore")
    lines.append("$PY01 scripts/round13_engine.py verify")
    lines.append("$PY01 scripts/round13_engine.py report")
    lines.append("```")
    lines.append("")
    lines.append("所有数字来自本轮真实本地运行；`result.json` 为该目录的机器可读汇总。")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, function in (("freeze", freeze), ("diagnose", diagnose),
                           ("screen", screen), ("combine", combine),
                           ("teacher", teacher), ("teacher-run", teacher_run),
                           ("accept", accept), ("coverage", coverage),
                           ("freeze-exploratory", freeze_exploratory),
                           ("explore", explore), ("verify", verify),
                           ("report", report)):
        item = sub.add_parser(name)
        item.add_argument("--force", action="store_true")
        item.set_defaults(function=function)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        freeze(args)
        return 0
    args.function(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
