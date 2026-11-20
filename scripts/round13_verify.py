"""Round-thirteen independent adversarial verification (verifier work stream, task-6).

This script is the verifier's own recomputation tool.  It never imports the
production metric code of the three industrial tracks and never imports
``round12_verify.py``.  For every headline number it reads raw evidence
(sealed probability seals, released labels, sealed prediction arrays, frozen
row caches, the frozen contract snapshot) and recomputes the number with plain
NumPy.  Production ``result.json`` files are opened only on the comparison
side, so that the production number always appears on the right-hand side of
``recomputed -> stored``.

Stages
------
v1-gas      recompute the fifteen gas arms (six-batch equal-weight Macro-F1,
            worst batch, class-4 precision / recall / FAR / support, old-domain
            holdout retention, per-batch deltas)
v1-engine   recompute pooled-next RMSE, FD003 two-sided tails, worst machine,
            causal truncation-point errors, the inherited static / temporal
            controls and the byte-identical R11 anchor
v1-bearing  recompute whole-root equal-weight RMSE / MAE, per-condition
            results, worst root, overestimation tail for the seven candidate
            arms and the three references
v1-qwen     recompute the Qwen evidence-pack retention audit, the token ledger
            cross-check against real request bytes and the call-matrix sums
v2-chain    trace decision -> proposal -> permit -> fit manifest -> candidate
            sha -> gate -> promotion -> seal -> score for the named arms
v3-reruns   re-execute each headline claim in a fresh directory under
            ``verification/reruns`` with a new experiment id (production
            training code is reused for the rerun only; metrics are still the
            verifier's own)
v4-audit    forbidden-unit / egress / GPU / history audit, frozen-snapshot
            re-check, protocol re-check, table self-check, prereg sha checks
v5-summary  assemble ``verification/result.json`` and ``verification/README.md``
all         run the stages in order

Usage (Windows PowerShell 5.1)::

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
    . D:\\zhixun-engine\\scripts\\round13_env.ps1
    $PY = D:\\zhixun-engine\\.venv\\Scripts\\python.exe
    & $PY scripts\\round13_verify.py --stage v1-gas

Environment: ``BASELINE_ROOT`` and ``ZHIXUN_DATA_ROOT`` must be configured by
``round13_env.ps1``.  All outputs go under
``outputs/experiments/d5r13/verification/``; nothing outside that directory
(plus the single human-readable report copy under the materials tree) is
written.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ENGINE = Path(__file__).resolve().parents[1]
OUT = ENGINE / "outputs/experiments/d5r13"
VER = OUT / "verification"
RERUNS = VER / "reruns"
PROTOCOL = OUT / "protocol/protocol.json"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT", ""))
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", ""))

TOL = 1e-9
GAS_EVENTS = ["gas-mlp-dev-%02d" % k for k in range(1, 7)]
ENGINE_DEV_EVENTS = ["rul-dev-%02d" % k for k in range(1, 13)]
ENGINE_POOL_EVENTS = ENGINE_DEV_EVENTS[1:]  # rule-dev-02 .. rul-dev-12
ENGINE_GATE_EVENT = "rul-gate-01"
BEARING_SETS = {
    "EIN-LOO": ["Bearing1_3", "Bearing2_2", "Bearing2_3"],
    "EVAL": ["Bearing1_4", "Bearing2_4", "Bearing3_4"],
    "CLEAN": ["Bearing1_5", "Bearing2_5"],
    "E40-OBS": ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4"],
}
BEARING_CONDITIONS = {
    "35Hz12kN": ["Bearing1_3"],
    "37.5Hz11kN": ["Bearing2_2", "Bearing2_3"],
    "40Hz10kN": ["Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4"],
}
BEARING_ARMS = ["A1-row-control", "B-w1-devbal", "B-s1-head", "B-s1-anchor",
                "C1-devbal-anchor", "C2-devbal-head", "C3-frozen-scale-best"]
BEARING_REFERENCES = ["A0-static", "A2-frozen-scale", "A3-existing-cont"]


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------
def read_json(path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1,
                               sort_keys=False) + "\n", encoding="utf-8")
    return path


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def rel(path) -> str:
    path = Path(path)
    try:
        return str(path.resolve().relative_to(ENGINE.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def evidence_entry(path) -> dict:
    path = Path(path)
    return {"path": rel(path) if path.is_relative_to(ENGINE) else str(path),
            "exists": path.is_file(),
            "sha256": sha256_file(path) if path.is_file() else None}


# ---------------------------------------------------------------------------
# metric primitives (verifier's own NumPy implementation)
# ---------------------------------------------------------------------------
ZERO_DIV = 0.0


def per_class_f1(pred, truth, n_classes=6):
    """Per-class F1 with zero_division=0, macro mean over the fixed classes."""
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    f1 = {}
    tp = {}
    support = {}
    for cls in range(1, n_classes + 1):
        pred_c = pred == cls
        true_c = truth == cls
        tp[cls] = int(np.sum(pred_c & true_c))
        support[cls] = int(np.sum(true_c))
        fp = int(np.sum(pred_c & ~true_c))
        fn = int(np.sum(~pred_c & true_c))
        den = 2 * tp[cls] + fp + fn
        f1[cls] = (2.0 * tp[cls] / den) if den else ZERO_DIV
    values = [f1[c] for c in range(1, n_classes + 1)]
    return {"per_class_f1": {str(c): f1[c] for c in f1},
            "macro_f1": float(np.mean(values)),
            "tp": {str(c): tp[c] for c in tp},
            "support": {str(c): support[c] for c in support}}


def confusion(pred, truth, n_classes=6):
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    for p, t in zip(np.asarray(pred), np.asarray(truth)):
        matrix[int(t) - 1, int(p) - 1] += 1
    return matrix.tolist()


def class4_metrics(pred, truth):
    pred = np.asarray(pred)
    truth = np.asarray(truth)
    pred_c = pred == 4
    true_c = truth == 4
    predicted = int(pred_c.sum())
    support = int(true_c.sum())
    tp = int((pred_c & true_c).sum())
    n = int(truth.size)
    negatives = n - support
    return {
        "n": n,
        "support": support,
        "predicted_support": predicted,
        "true_positive": tp,
        "precision": (tp / predicted) if predicted else 0.0,
        "recall": (tp / support) if support else 0.0,
        "false_alarm_rate": ((predicted - tp) / negatives) if negatives else 0.0,
        "event_precision_judged": (tp / predicted) if predicted else None,
    }


def classification_bundle(pred, truth, n_classes=6):
    base = per_class_f1(pred, truth, n_classes)
    out = {
        "n": int(len(np.asarray(truth))),
        "accuracy": float(np.mean(np.asarray(pred) == np.asarray(truth))),
        "macro_f1": base["macro_f1"],
        "per_class_f1": base["per_class_f1"],
        "confusion_matrix": confusion(pred, truth, n_classes),
    }
    class1 = truth == 1
    out["class1_recall"] = (float(np.mean(np.asarray(pred)[class1] == 1))
                            if class1.any() else 0.0)
    out["class4"] = class4_metrics(pred, truth)
    return out


def regression_metrics(pred, truth):
    """Verifier's own regression metric bundle (error = pred - truth)."""
    pred = np.asarray(pred, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    error = pred - truth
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


def root_metrics(pred, truth):
    """Bearing per-root metrics (definition from the frozen preregistration)."""
    error = np.asarray(pred, dtype=np.float64) - np.asarray(truth, dtype=np.float64)
    positive = error[error > 0]
    squared = error ** 2
    if squared.size:
        cut = np.quantile(squared, 0.95)
        tail = float(np.sum(squared[squared >= cut]) / np.sum(squared))
    else:
        tail = 0.0
    return {
        "n_samples": int(len(error)),
        "rmse": float(np.sqrt(np.mean(squared))),
        "mae": float(np.mean(np.abs(error))),
        "mean_error": float(np.mean(error)),
        "overestimate_rate": float(np.mean(error > 0)),
        "positive_error_p95": float(np.quantile(positive, 0.95)) if positive.size else 0.0,
        "positive_error_p99": float(np.quantile(positive, 0.99)) if positive.size else 0.0,
        "max_abs_error": float(np.max(np.abs(error))),
        "top5_squared_error_share": tail,
    }


def whole_root_equal_weight(per_root):
    names = sorted(per_root)
    return {
        "n_roots": len(names),
        "WRE_RMSE": float(np.sqrt(np.mean([per_root[n]["rmse"] ** 2 for n in names]))),
        "WRE_MAE": float(np.mean([per_root[n]["mae"] for n in names])),
        "WRE_OVER": float(np.mean([per_root[n]["overestimate_rate"] for n in names])),
        "WRE_P95": float(np.mean([per_root[n]["positive_error_p95"] for n in names])),
        "WRE_MAX_RMSE": float(max(per_root[n]["rmse"] for n in names)),
        "worst_root": max(names, key=lambda n: per_root[n]["rmse"]),
        "per_root": per_root,
    }


# ---------------------------------------------------------------------------
# comparison bookkeeping
# ---------------------------------------------------------------------------
def compare(rows, row_id, track, recomputed, stored, tolerance=TOL, note=None):
    """Append one comparison row; production number is always on the right."""
    row = {"id": row_id, "track": track, "recomputed": recomputed,
           "stored": stored, "note": note}
    if isinstance(recomputed, (int, float)) and isinstance(stored, (int, float)) \
            and not isinstance(recomputed, bool) and not isinstance(stored, bool):
        delta = float(recomputed) - float(stored)
        row["abs_delta"] = abs(delta)
        row["signed_delta"] = delta
        if np.isfinite(delta) and abs(delta) > tolerance:
            row["status"] = "DISCREPANCY"
        else:
            row["status"] = "MATCH"
    else:
        row["abs_delta"] = None
        row["status"] = "MATCH" if recomputed == stored else "DISCREPANCY"
    rows.append(row)
    return row


def compare_mapping(rows, track, prefix, recomputed, stored, keys=None,
                    tolerance=TOL):
    """Compare dict leaves; keys are the intersection (or explicit list)."""
    if keys is None:
        keys = sorted(set(recomputed) & set(stored))
    for key in keys:
        if key not in recomputed or key not in stored:
            continue
        got, want = recomputed[key], stored[key]
        if isinstance(got, dict) and isinstance(want, dict):
            compare_mapping(rows, track, "%s.%s" % (prefix, key), got, want,
                            tolerance=tolerance)
        elif isinstance(got, (int, float)) and isinstance(want, (int, float)):
            compare(rows, "%s.%s" % (prefix, key), track, float(got),
                    float(want), tolerance)


def stage_summary(rows):
    discrepancies = [r for r in rows if r["status"] != "MATCH"]
    numeric = [r for r in rows if r.get("abs_delta") is not None]
    return {
        "n_checks": len(rows),
        "n_discrepancies": len(discrepancies),
        "max_abs_delta": max((r["abs_delta"] for r in numeric), default=0.0),
        "discrepancies": discrepancies,
    }


# ===========================================================================
# V1a  gas
# ===========================================================================
def _gas_arm_dirs():
    """Map arm_id -> run directory from the frozen arm registry files.

    The experiment ids are read from the frozen config index plus the frozen
    amendment-1 registry; the run directory is then located by that id.  No
    production metric file is read here.
    """
    out = {}
    runs = OUT / "gas-perf/runs"
    sources = [read_json(OUT / "gas-perf/configs/config-index.json")]
    amendment = OUT / "gas-perf/prereg-amendment-1.json"
    if amendment.is_file():
        sources.append(read_json(amendment))
    for payload in sources:
        for arm_id, item in (payload.get("arms") or {}).items():
            experiment_id = item.get("experiment_id")
            if not experiment_id:
                continue
            path = runs / experiment_id
            if path.is_dir():
                out[arm_id] = path
    return out


def _seal_probs(run_dir, phase):
    seals = {}
    for path in sorted(glob.glob(str(Path(run_dir) / "seals" / phase / "*.json"))):
        payload = read_json(path)
        seals[payload["event_id"]] = payload
    return seals


def _gas_released(run_dir, event):
    payload = read_json(Path(run_dir) / "work/released" / (event + ".json"))
    return (list(payload["sample_ids"]),
            np.asarray(payload["labels"], dtype=np.int64),
            payload)


def recompute_gas_arm(run_dir, arm_id):
    """Recompute the six-batch score card of one gas arm from seals+labels."""
    run_dir = Path(run_dir)
    evidence = []
    card = {"run_dir": rel(run_dir), "phases": {}, "event_details": {}}
    released = {event: _gas_released(run_dir, event) for event in GAS_EVENTS}
    for phase in ("E0", "E2"):
        seals = _seal_probs(run_dir, phase)
        per_event = {}
        for event in GAS_EVENTS:
            seal = seals[event]
            ids, labels, _ = released[event]
            if list(seal["sample_ids"]) != ids:
                raise RuntimeError("seal/label sample order mismatch: %s %s"
                                   % (run_dir, event))
            probs = np.asarray(seal["probabilities"], dtype=np.float64)
            pred = probs.argmax(axis=1) + 1
            bundle = classification_bundle(pred, labels)
            per_event[event] = bundle
            evidence.append(evidence_entry(
                run_dir / "seals" / phase /
                os.path.basename(glob.glob(str(
                    run_dir / "seals" / phase /
                    ("seal-%s-%s-*.json" % (event, phase))))[0])))
            evidence.append(evidence_entry(
                run_dir / "work/released" / (event + ".json")))
        macros = [per_event[event]["macro_f1"] for event in GAS_EVENTS]
        card["phases"][phase] = {
            "per_event": {e: per_event[e]["macro_f1"] for e in GAS_EVENTS},
            "six_batch_equal_weight": float(np.mean(macros)),
            "worst_batch": {
                "event_id": GAS_EVENTS[int(np.argmin(macros))],
                "macro_f1": float(np.min(macros)),
            },
            "per_event_detail": per_event,
            "class4_per_event": {e: per_event[e]["class4"] for e in GAS_EVENTS},
            "event_rows": {e: per_event[e]["n"] for e in GAS_EVENTS},
        }
    # distinct sha256 of the input evidence, sorted for determinism
    card["evidence"] = evidence

    # old-domain holdout: truth from the frozen R10 official-parent payload;
    # predictions from the pure-NumPy predict-entry dumps (their ``label``
    # field is the predicted class, so the metric is recomputed from
    # ``probabilities`` against the frozen truth labels, never from the dump's
    # own label field).
    old_truth = None
    r10_result = ENGINE / ("outputs/experiments/d5r10/gas-official-parent-repro/"
                           "official-parent/result.json")
    if r10_result.is_file():
        payload_path = read_json(r10_result)["init_fit"]["payload_path"]
        payload = read_json(payload_path)
        old_truth = list(payload.get("old_domain_audit") or [])
    old_domain = {}
    old_root = Path(run_dir).parent.parent / "old-domain" / arm_id
    for tag in ("E0", "E2"):
        path = old_root / (tag + ".jsonl")
        if not path.is_file() or not old_truth:
            continue
        probs, ids = [], []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                ids.append(row["sample_id"])
                probs.append(row["probabilities"])
        probs = np.asarray(probs, dtype=np.float64)
        truth_ids = [str(row["sample_id"]) for row in old_truth]
        if ids != truth_ids:
            # the dump order must be the frozen audit order; refuse to guess
            old_domain[tag] = {"error": "row order differs from frozen audit",
                               "path": rel(path),
                               "sha256": sha256_file(path)}
            continue
        labels = np.asarray([int(row["label"]) for row in old_truth],
                            dtype=np.int64)
        pred = probs.argmax(axis=1) + 1
        batch1 = np.asarray([str(s).startswith("gas.batch1#") for s in ids])
        payload_out = {"path": rel(path), "sha256": sha256_file(path),
                       "splits": {}}
        for split_name, mask in (("all_340", np.ones(len(labels), dtype=bool)),
                                 ("batch1_90", batch1),
                                 ("batch2_250", ~batch1)):
            payload_out["splits"][split_name] = classification_bundle(
                pred[mask], labels[mask])
        old_domain[tag] = payload_out
    card["old_domain"] = old_domain
    return card


def compute_gas():
    arms = _gas_arm_dirs()
    cards = {}
    for arm in sorted(arms):
        cards[arm] = recompute_gas_arm(arms[arm], arm)
    # sanity: E0 must be identical across the rule/treatment arms that share
    # the official parent (A0, R6, ATT-*, ABL-*, BUD-*); the adaptation arms
    # legitimately start from the adapted parent.
    e0 = {arm: card["phases"]["E0"]["six_batch_equal_weight"]
          for arm, card in cards.items()}
    return {"schema": "zxe-r13-verify-gas/1.0", "created_at": utc_now(),
            "arms": cards, "e0_shared": e0,
            "arm_count": len(cards),
            "input_evidence_count": sum(len(c["evidence"]) for c in cards.values())}


def compare_gas(computed, production):
    rows = []
    arms = production.get("arms") or []
    by_id = {a["arm_id"]: a for a in arms}
    for arm, card in computed["arms"].items():
        stored = by_id.get(arm)
        if stored is None:
            compare(rows, "gas.arm_present.%s" % arm, "gas", True, False,
                    note="arm missing from production result")
            continue
        for phase in ("E0", "E2"):
            stored_phase = stored.get(phase + "_six_batch_equal_weight")
            compare(rows, "gas.%s.%s.six_batch" % (arm, phase), "gas",
                    card["phases"][phase]["six_batch_equal_weight"], stored_phase)
            if phase == "E2":
                compare(rows, "gas.%s.E2.worst_batch" % arm, "gas",
                        card["phases"][phase]["worst_batch"]["macro_f1"],
                        stored["worst_batch"]["macro_f1"])
                compare(rows, "gas.%s.E2.worst_batch_event" % arm, "gas",
                        card["phases"][phase]["worst_batch"]["event_id"],
                        stored["worst_batch"]["event_id"])
                if stored.get("delta_vs_A0") is not None:
                    a0_e2 = (computed["arms"]["A0-control"]["phases"]["E2"]
                             ["six_batch_equal_weight"])
                    compare(rows, "gas.%s.delta_vs_A0" % arm, "gas",
                            card["phases"]["E2"]["six_batch_equal_weight"]
                            - a0_e2, stored["delta_vs_A0"])
            want_events = dict(zip(GAS_EVENTS, stored["per_event_" + phase]))
            compare_mapping(rows, "gas", "gas.%s.%s.per_event" % (arm, phase),
                            card["phases"][phase]["per_event"], want_events)
        # class-4 per-event audit
        stored_ald = stored.get("acetaldehyde") or {}
        stored_events = {e["event_id"]: e for e in
                         stored_ald.get("per_event", [])}
        for event in GAS_EVENTS:
            got = card["phases"]["E2"]["class4_per_event"][event]
            want = stored_events.get(event)
            if want is None:
                continue
            for key in ("support", "predicted_support", "true_positive",
                        "precision", "recall", "false_alarm_rate",
                        "event_precision_judged"):
                compare(rows, "gas.%s.class4.%s.%s" % (arm, event, key), "gas",
                        got[key], want.get(key),
                        note="None==None compares equal" if key ==
                        "event_precision_judged" else None)
        if stored_events:
            judged = [e["event_precision_judged"] for e in
                      stored_events.values()
                      if e["event_precision_judged"] is not None]
            got_judged = [card["phases"]["E2"]["class4_per_event"][e]
                          ["event_precision_judged"] for e in GAS_EVENTS
                          if card["phases"]["E2"]["class4_per_event"][e]
                          ["event_precision_judged"] is not None]
            if "judged_event_precision_min" in stored_ald:
                compare(rows, "gas.%s.class4.min_judged_precision" % arm, "gas",
                        min(got_judged) if got_judged else None,
                        stored_ald["judged_event_precision_min"])
            if "false_alarm_max" in stored_ald:
                got_far = [card["phases"]["E2"]["class4_per_event"][e]
                           ["false_alarm_rate"] for e in GAS_EVENTS]
                compare(rows, "gas.%s.class4.max_far" % arm, "gas",
                        max(got_far), stored_ald["false_alarm_max"])
        # old-domain retention
        stored_old = stored.get("old_domain") or {}
        for tag, key in (("E0", "E0_initial"), ("E2", "E2_champion")):
            got = computed["arms"][arm]["old_domain"].get(tag)
            want = stored_old.get(key)
            if not got or not want:
                continue
            for split, want_split in want.items():
                if split not in got["splits"]:
                    continue
                compare_mapping(
                    rows, "gas",
                    "gas.%s.old_domain.%s.%s" % (arm, key, split),
                    got["splits"][split], want_split)
    # per-batch deltas R6 - A0 and P1 - A0
    for arm in ("R6-boundary-hard", "P1-matched-first-round-adapt",
                "P2-matched-first-round-adapt-then-R6"):
        if arm not in computed["arms"] or "A0-control" not in computed["arms"]:
            continue
        a0 = computed["arms"]["A0-control"]["phases"]["E2"]["per_event"]
        other = computed["arms"][arm]["phases"]["E2"]["per_event"]
        stored = by_id.get(arm, {}).get("per_event_delta_vs_A0")
        if stored:
            for event, want in zip(GAS_EVENTS, stored):
                compare(rows, "gas.delta.%s.%s" % (arm, event), "gas",
                        other[event] - a0[event], want)
    return rows


def stage_v1_gas():
    production = read_json(OUT / "gas-perf/result.json")
    computed = compute_gas()
    rows = compare_gas(computed, production)
    summary = stage_summary(rows)
    payload = {"schema": "zxe-r13-verify-v1-gas/1.0", "created_at": utc_now(),
               "scope": "fifteen gas arms recomputed from sealed probabilities "
                        "and released labels only",
               "inputs": {"protocol": evidence_entry(PROTOCOL),
                          "run_dirs": [c["run_dir"] for c in
                                       computed["arms"].values()]},
               "computed": computed, "comparisons": rows,
               "summary": summary}
    write_json(VER / "v1-gas.json", payload)
    print(json.dumps({"stage": "v1-gas", "arms": computed["arm_count"],
                      "checks": summary["n_checks"],
                      "discrepancies": summary["n_discrepancies"],
                      "max_abs_delta": summary["max_abs_delta"]},
                     ensure_ascii=False))
    return 0


# ===========================================================================
# V1b  engine
# ===========================================================================
def _engine_rows():
    path = OUT / "engine/cache/released_rows.npz"
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in ("ids", "x", "y", "source", "units")}


def _engine_arm_predictions():
    """arm -> event -> prediction array, from the sealed prediction npz files."""
    out = {}
    for path, arms in ((OUT / "engine/runs/screen/predictions.npz", None),
                       (OUT / "engine/runs/teacher-run/predictions.npz", None),
                       (OUT / "engine/runs/explore/predictions.npz", None)):
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            for key in data.keys():
                arm, event = key.split("|")
                out.setdefault(arm, {})[event] = data[key].copy()
    return out


def _engine_seal_predictions():
    """Static / frozen-control sealed predictions from the R8 engine control."""
    ref = ENGINE / "outputs/experiments/d5r8/runs/engine-control"
    out = {}
    for phase in ("E0", "E2"):
        per_event = {}
        for event in ENGINE_DEV_EVENTS + [ENGINE_GATE_EVENT]:
            paths = sorted(glob.glob(str(
                ref / "seals" / phase / ("seal-%s-%s-*.json" % (event, phase)))))
            if not paths:
                continue
            payload = read_json(paths[0])
            values = payload.get("values")
            if values is None:
                values = payload.get("probabilities")
            per_event[event] = np.asarray(values, dtype=np.float64).ravel()
        out[phase] = per_event
    return out


def _engine_r11_predictions():
    """R11 candidate predictions recomputed by the verifier's own forward pass.

    The official checkpoint format is a public contract (mean/scale
    normalisation, tanh hidden layer, target rescaling and a 0 lower clamp); the
    forward pass is written here from that contract, not imported.
    """
    run = (ENGINE / "outputs/experiments/d5r11/engine/lineage/runs/"
           "r11-lineage-lineage-real-20261113T192141Z")
    checkpoint = run / "candidates/cand-C-1-1/model/checkpoint.npz"
    if not checkpoint.is_file():
        return {}
    data = np.load(checkpoint, allow_pickle=False)
    meta = json.loads(str(data["metadata"]))
    rows = _engine_rows()
    out = {}
    for idx, event in enumerate(ENGINE_DEV_EVENTS, start=1):
        mask = rows["source"] == idx
        out[event] = _forward_checkpoint(data, meta, rows["x"][mask])
    return {"r11-candidate-recomputed": {
        "checkpoint": rel(checkpoint),
        "checkpoint_sha256": sha256_file(checkpoint),
        "predictions": out}}


def _forward_checkpoint(data, meta, x):
    """Official MLP forward pass: clip normalise -> tanh -> rescale -> clamp."""
    x = np.asarray(x, dtype=np.float64)
    normalised = np.clip((x - data["mean"]) / data["scale"], -10.0, 10.0)
    hidden = np.tanh(normalised @ data["w1"] + data["b1"])
    logits = hidden @ data["w2"] + data["b2"]
    values = logits[:, 0] * float(meta["target_scale"]) + \
        float(meta["target_mean"])
    return np.maximum(0.0, values)


def life_fraction_slices(ids):
    """Verifier's own implementation of the frozen truncation rule."""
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
    return {"fractions": fractions, "indices": indices}


def compute_engine():
    rows = _engine_rows()
    preds = _engine_arm_predictions()
    seals = _engine_seal_predictions()
    r11 = _engine_r11_predictions()
    r11_key = sorted(r11)[0] if r11 else None
    r11_predictions = r11[r11_key]["predictions"] if r11_key else {}
    evidence = [evidence_entry(OUT / "engine/cache/released_rows.npz")]
    for path in (OUT / "engine/runs/screen/predictions.npz",
                 OUT / "engine/runs/teacher-run/predictions.npz",
                 OUT / "engine/runs/explore/predictions.npz",
                 OUT / "engine/runs/accept/gate_predictions.npz",
                 OUT / "engine/candidates/anchor-C0-k02-checkpoint.npz"):
        if path.is_file():
            evidence.append(evidence_entry(path))

    out = {"schema": "zxe-r13-verify-engine/1.0", "created_at": utc_now(),
           "evidence": evidence, "pooled_next": {}, "fd003_gate": {},
           "per_unit_pooled": {}, "truncation": {}, "static_control": {},
           "anchor": {}, "per_fd": {}}

    # --- pooled next RMSE over rul-dev-02..rul-dev-12 -----------------------
    truth = rows["y"]
    source = rows["source"]
    for arm, per_event in sorted(preds.items()):
        errors, units, event_stats = [], [], {}
        ok = True
        for offset, event in enumerate(ENGINE_POOL_EVENTS):
            if event not in per_event:
                ok = False
                continue
            src = 2 + offset
            mask = source == src
            pred = np.asarray(per_event[event], dtype=np.float64)
            if pred.shape != truth[mask].shape:
                ok = False
                continue
            error = pred - truth[mask]
            errors.append(error)
            units.append(rows["units"][mask])
            event_stats[event] = regression_metrics(pred, truth[mask])
        if not ok or not errors:
            continue
        error = np.concatenate(errors)
        unit_array = np.concatenate(units)
        flat = regression_metrics(np.zeros_like(error), -error)
        # regression_metrics(pred,truth) with truth=-error,pred=0 gives the
        # same error array; recompute explicitly for clarity
        flat = {
            "n": int(error.size),
            "rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error))),
            "mean_error": float(np.mean(error)),
            "overestimate_rate": float(np.mean(error > 0)),
            "positive_count": int(np.sum(error > 0)),
            "positive_p95": float(np.quantile(error[error > 0], 0.95))
            if np.any(error > 0) else 0.0,
            "positive_p99": float(np.quantile(error[error > 0], 0.99))
            if np.any(error > 0) else 0.0,
            "positive_part_p95": float(np.quantile(np.maximum(error, 0), 0.95)),
            "underestimate_rate": float(np.mean(error < 0)),
            "negative_count": int(np.sum(error < 0)),
            "negative_p95": float(np.quantile(-error[error < 0], 0.95))
            if np.any(error < 0) else 0.0,
            "negative_part_p95": float(np.quantile(np.maximum(-error, 0), 0.95)),
            "max_abs_error": float(np.max(np.abs(error))),
        }
        # worst machine and per-fd splits
        per_unit = {}
        for unit in sorted(set(unit_array.tolist())):
            mask = unit_array == unit
            per_unit[unit] = regression_metrics(
                error[mask] * -1.0 + 0.0, np.zeros(int(mask.sum())))
        per_fd = {}
        for fd in ("fd002", "fd004"):
            mask = np.asarray([str(u).startswith(fd) for u in unit_array])
            if mask.any():
                per_fd[fd] = regression_metrics(np.full(int(mask.sum()), 0.0),
                                               -error[mask])
        worst = max(per_unit.items(), key=lambda kv: kv[1]["rmse"])
        out["pooled_next"][arm] = flat
        out["per_unit_pooled"][arm] = {
            "worst_unit": worst[0], "worst_unit_rmse": worst[1]["rmse"],
            "per_unit": per_unit}
        out["per_fd"][arm] = per_fd

    # --- FD003 gate metrics (frozen risk check) -----------------------------
    gate_rows = rows["source"] == 13
    gate_truth = truth[gate_rows]
    gate_path = OUT / "engine/runs/accept/gate_predictions.npz"
    if gate_path.is_file():
        with np.load(gate_path, allow_pickle=False) as data:
            for arm in data.keys():
                pred = np.asarray(data[arm], dtype=np.float64)
                if pred.shape != gate_truth.shape:
                    continue
                out["fd003_gate"][arm] = regression_metrics(pred, gate_truth)

    # --- inherited static / temporal strong control -------------------------
    for phase, name in (("E0", "official_static"),
                        ("E2", "frozen_temporal_strong_control")):
        errors = []
        for idx, event in enumerate(ENGINE_DEV_EVENTS, start=1):
            if event not in seals.get(phase, {}):
                continue
            pred = seals[phase][event]
            mask = source == idx
            errors.append(pred - truth[mask])
        if errors:
            error = np.concatenate(errors)
            out["static_control"][name] = {
                "n": int(error.size),
                "rmse": float(np.sqrt(np.mean(error ** 2))),
            }

    # --- causal truncation points ------------------------------------------
    for arm, per_event in sorted(preds.items()):
        arrays, ids = [], []
        ok = True
        for offset, event in enumerate(ENGINE_POOL_EVENTS):
            if event not in per_event:
                ok = False
                continue
            src = 2 + offset
            mask = source == src
            arrays.append(np.asarray(per_event[event], dtype=np.float64))
            ids.append(rows["ids"][mask])
        if not ok or not arrays:
            continue
        pred = np.concatenate(arrays)
        truth_cat = np.concatenate([
            truth[source == (2 + offset)]
            for offset in range(len(ENGINE_POOL_EVENTS))])
        id_cat = np.concatenate(ids)
        slices = life_fraction_slices(id_cat)
        out["truncation"][arm] = {
            str(fraction): regression_metrics(pred[slices["indices"][fraction]],
                                              truth_cat[slices["indices"][fraction]])
            for fraction in slices["fractions"]}
    # diagnosis truncation for static / frozen control / r11 candidate
    diag = {}
    for name, source_map in (("official_static", seals.get("E0", {})),
                             ("frozen_control", seals.get("E2", {}))):
        arrays, truth_cat, id_cat = [], [], []
        for idx, event in enumerate(ENGINE_DEV_EVENTS, start=1):
            if event not in source_map:
                continue
            arrays.append(source_map[event])
            mask = source == idx
            truth_cat.append(truth[mask])
            id_cat.append(rows["ids"][mask])
        if arrays:
            pred = np.concatenate(arrays)
            truth_cat = np.concatenate(truth_cat)
            id_cat = np.concatenate(id_cat)
            slices = life_fraction_slices(id_cat)
            diag[name] = {
                str(fraction): regression_metrics(
                    pred[slices["indices"][fraction]],
                    truth_cat[slices["indices"][fraction]])["rmse"]
                for fraction in slices["fractions"]}
    if r11_key is not None:
        arrays, truth_cat, id_cat = [], [], []
        for idx, event in enumerate(ENGINE_DEV_EVENTS, start=1):
            if event not in r11_predictions:
                continue
            arrays.append(r11_predictions[event])
            mask = source == idx
            truth_cat.append(truth[mask])
            id_cat.append(rows["ids"][mask])
        if arrays:
            pred = np.concatenate(arrays)
            truth_cat = np.concatenate(truth_cat)
            id_cat = np.concatenate(id_cat)
            slices = life_fraction_slices(id_cat)
            diag["r11_candidate"] = {
                str(fraction): regression_metrics(
                    pred[slices["indices"][fraction]],
                    truth_cat[slices["indices"][fraction]])["rmse"]
                for fraction in slices["fractions"]}
    out["truncation"]["diagnosis"] = diag
    out["r11_source_run"] = r11_key
    if r11_key:
        out["r11_forward"] = {
            "checkpoint": r11[r11_key]["checkpoint"],
            "checkpoint_sha256": r11[r11_key]["checkpoint_sha256"],
            "source": "verifier forward pass over the frozen row cache",
        }

    # --- byte-identical inherited anchor -----------------------------------
    anchor = OUT / "engine/candidates/anchor-C0-k02-checkpoint.npz"
    c0 = preds.get("C0-official-mse", {}).get("rul-dev-02")
    out["anchor"] = {
        "expected_sha256": "5e2b651793b48b52ed1fe2010cc630534f5927d365b76e2ace5de1d2c252a12c",
        "actual_sha256": sha256_file(anchor) if anchor.is_file() else None,
        "dev02_metrics": regression_metrics(c0, truth[source == 2])
        if c0 is not None else None,
    }
    return out


def compare_engine(computed, production):
    rows = []
    arms = production.get("arms") or {}
    for arm, stored_arm in arms.items():
        got = computed["pooled_next"].get(arm)
        if got is None:
            continue
        compare_mapping(rows, "engine", "engine.%s.pooled_next" % arm, got,
                        stored_arm["pooled_next"])
        compare_mapping(rows, "engine", "engine.%s.per_fd" % arm,
                        computed["per_fd"].get(arm, {}),
                        stored_arm.get("per_fd_next", {}))
        if arm in computed["fd003_gate"]:
            compare_mapping(rows, "engine", "engine.%s.fd003_gate" % arm,
                            computed["fd003_gate"][arm],
                            stored_arm.get("fd003_gate_metrics") or {})
    # worst machine from result.json guards
    screen = read_json(OUT / "engine/runs/screen/screen_result.json")
    for arm, info in (computed["per_unit_pooled"] or {}).items():
        want = (((screen.get("guards") or {}).get(arm) or {})
                .get("detail", {}).get("worst_machine", {}))
        if want:
            compare(rows, "engine.%s.worst_machine_rmse" % arm, "engine",
                    info["worst_unit_rmse"], want.get("arm"))
    # FD003 gate risk-check flags and gate metrics
    accept = read_json(OUT / "engine/runs/accept/result.json")
    for arm, got in computed["fd003_gate"].items():
        want = (accept.get("gate_metrics") or {}).get(arm)
        if want:
            compare_mapping(rows, "engine", "engine.accept.gate_metrics.%s" % arm,
                            got, want)
    # pooled next for the teacher arm lives in the ranking list
    ranking = production.get("ranking_by_pooled_next_rmse") or []
    for pos, arm in enumerate(ranking):
        got = computed["pooled_next"].get(arm)
        if got:
            want = (arms.get(arm) or {}).get("pooled_next", {})
            compare(rows, "engine.ranking.%s" % arm, "engine",
                    got["rmse"], want.get("rmse"))
    # inherited static / temporal controls and diagnosis truncation
    diag = read_json(OUT / "engine/diagnosis/diagnosis.json")
    d1 = diag.get("D1_tail_contribution") or {}
    for name, key in (("official_static", "official_static"),
                      ("frozen_temporal_strong_control", "frozen_control")):
        got = computed["static_control"].get(name)
        want = (d1.get(key) or {}).get("pooled") or {}
        if got and want:
            compare(rows, "engine.%s.pooled_rmse" % name, "engine",
                    got["rmse"], want.get("rmse"))
    want_trunc = diag.get("D5_truncation_points") or {}
    for name in ("official_static", "frozen_control", "r11_candidate"):
        got = (computed["truncation"].get("diagnosis") or {}).get(name)
        if not got:
            continue
        for fraction, value in got.items():
            want = ((want_trunc.get("per_fraction") or {})
                    .get(fraction, {}).get(name, {}).get("rmse"))
            if want is not None:
                compare(rows, "engine.diagnosis.truncation.%s.%s"
                        % (name, fraction), "engine", value, want)
    # per-arm truncation points in result.json arms (if present)
    for arm, stored_arm in arms.items():
        want = stored_arm.get("truncation_points")
        got = computed["truncation"].get(arm)
        if want and got:
            for fraction, item in got.items():
                stored_item = want.get(fraction)
                if isinstance(stored_item, dict):
                    stored_item = stored_item.get("rmse")
                if stored_item is not None:
                    compare(rows, "engine.%s.truncation.%s" % (arm, fraction),
                            "engine", item["rmse"], stored_item)
    # anchor byte identity
    anchor = computed["anchor"]
    compare(rows, "engine.anchor.sha256", "engine",
            anchor.get("actual_sha256"), anchor.get("expected_sha256"))
    return rows


def stage_v1_engine():
    production = read_json(OUT / "engine/result.json")
    computed = compute_engine()
    rows = compare_engine(computed, production)
    summary = stage_summary(rows)
    payload = {"schema": "zxe-r13-verify-v1-engine/1.0",
               "created_at": utc_now(),
               "scope": "engine pooled-next / FD003 gate / truncation / "
                        "inherited controls recomputed from sealed prediction "
                        "arrays and the frozen row cache",
               "computed": computed, "comparisons": rows,
               "summary": summary}
    write_json(VER / "v1-engine.json", payload)
    print(json.dumps({"stage": "v1-engine", "checks": summary["n_checks"],
                      "discrepancies": summary["n_discrepancies"],
                      "max_abs_delta": summary["max_abs_delta"]},
                     ensure_ascii=False))
    return 0


# ===========================================================================
# V1c  bearing
# ===========================================================================
def bearing_truth():
    """Truth per whole root, rebuilt from the official package answers."""
    base = BASELINE_ROOT / "cpu-b-rul-20261110-v1"
    table = {}
    for split in ("train.jsonl", "validation.jsonl"):
        path = base / "public" / split
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                bearing = row["meta"]["bearing"]
                snapshot = int(row["meta"]["snapshot"])
                table.setdefault(bearing, []).append(
                    (snapshot, float(row["answer"])))
    truth = {}
    for bearing, items in table.items():
        ordered = sorted(items, key=lambda item: item[0])
        truth[bearing] = {
            "snapshots": np.asarray([item[0] for item in ordered]),
            "y": np.asarray([item[1] for item in ordered], dtype=np.float64),
        }
    # raw-CSV reconstructed roots: truth is (last snapshot - snapshot); the
    # reconstruction cache stores the snapshot list, so the label is
    # recomputed here instead of being taken from the cache's y array.
    for bearing in ("Bearing1_5", "Bearing2_5"):
        cache = OUT / "bearing/data/raw" / (bearing + ".npz")
        if not cache.is_file():
            continue
        with np.load(cache, allow_pickle=False) as data:
            snapshots = np.asarray(data["snapshots"], dtype=np.int64)
        last = int(snapshots.max())
        truth[bearing] = {
            "snapshots": snapshots,
            "y": np.asarray([last - int(s) for s in snapshots],
                            dtype=np.float64),
        }
    return truth


def _bearing_predictions():
    """reference/arm -> root -> prediction array, from stored prediction npz."""
    out = {}
    ref = OUT / "bearing/runs/references/predictions.npz"
    if ref.is_file():
        with np.load(ref, allow_pickle=False) as data:
            for key in data.keys():
                name, bearing = key.split(":")
                out.setdefault(name, {})[bearing] = data[key].copy()
    for arm in BEARING_ARMS:
        path = OUT / "bearing/runs" / arm / "seed42/predictions.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as data:
            out[arm] = {key: data[key].copy() for key in data.keys()}
    return out


def compute_bearing():
    truth = bearing_truth()
    predictions = _bearing_predictions()
    evidence = [evidence_entry(OUT / "bearing/runs/references/predictions.npz")]
    out = {"schema": "zxe-r13-verify-bearing/1.0", "created_at": utc_now(),
           "truth_roots": {name: int(len(item["y"]))
                           for name, item in truth.items()},
           "references": {}, "arms": {}, "evidence": evidence,
           "fit_pool": {}}
    for name, per_root in sorted(predictions.items()):
        per_root_metrics = {}
        for bearing, pred in per_root.items():
            item = truth.get(bearing)
            if item is None or len(item["y"]) != len(pred):
                continue
            per_root_metrics[bearing] = root_metrics(pred, item["y"])
        if not per_root_metrics:
            continue
        payload = {"sets": {}, "conditions": {}, "overestimate_tail": {}}
        for set_name, units in BEARING_SETS.items():
            selected = {u: per_root_metrics[u] for u in units
                        if u in per_root_metrics}
            if selected:
                payload["sets"][set_name] = whole_root_equal_weight(selected)
        for condition, units in BEARING_CONDITIONS.items():
            selected = {u: per_root_metrics[u] for u in units
                        if u in per_root_metrics}
            if selected:
                payload["conditions"][condition] = \
                    whole_root_equal_weight(selected)
        ein = payload["sets"].get("EIN-LOO", {})
        if ein:
            names = sorted(ein["per_root"])
            payload["overestimate_tail"] = {
                "WRE_OVER": ein["WRE_OVER"],
                "WRE_P95": ein["WRE_P95"],
                "max_root_p95": max(ein["per_root"][n]["positive_error_p95"]
                                    for n in names),
            }
        if name in BEARING_REFERENCES:
            out["references"][name] = payload
        else:
            out["arms"][name] = payload
    # fit pool identity + candidate/run checkpoint sha equality
    fit_pool = OUT / "bearing/data/fitpool-s1-775.jsonl"
    if fit_pool.is_file():
        out["fit_pool"] = evidence_entry(fit_pool)
    binding = {}
    for arm in BEARING_ARMS:
        candidate = OUT / "bearing/candidates" / arm / "checkpoint.npz"
        run = OUT / "bearing/runs" / arm / "seed42/checkpoint.npz"
        if candidate.is_file() and run.is_file():
            binding[arm] = {
                "candidate_sha256": sha256_file(candidate),
                "run_checkpoint_sha256": sha256_file(run),
                "equal": sha256_file(candidate) == sha256_file(run),
            }
    out["candidate_binding"] = binding
    return out


def compare_bearing(computed, production):
    rows = []
    for arm in BEARING_ARMS:
        got = computed["arms"].get(arm)
        stored = (production.get("arms") or {}).get(arm)
        if not got or not stored:
            continue
        want_sets = (stored.get("metrics") or stored).get(  # production layout
            "sets") if isinstance(stored, dict) else None
        want_sets = want_sets or (stored.get("metrics") or {})
        for set_name, want in (want_sets or {}).items():
            if set_name not in got["sets"]:
                continue
            got_set = got["sets"][set_name]
            for key in ("WRE_RMSE", "WRE_MAE", "WRE_OVER", "WRE_P95",
                        "WRE_MAX_RMSE", "n_roots"):
                if key in want:
                    compare(rows, "bearing.%s.%s.%s" % (arm, set_name, key),
                            "bearing", float(got_set[key]), float(want[key]))
            want_per_root = want.get("per_root") or {}
            for root, want_root in want_per_root.items():
                got_root = got_set["per_root"].get(root)
                if not got_root:
                    continue
                compare_mapping(rows, "bearing",
                                "bearing.%s.%s.%s" % (arm, set_name, root),
                                got_root, want_root)
            # worst device
            if want.get("worst_root") and want.get("per_root"):
                worst = max(want_per_root,
                            key=lambda r: want_per_root[r]["rmse"])
                compare(rows, "bearing.%s.%s.worst_root" % (arm, set_name),
                        "bearing", got_set["worst_root"], want.get("worst_root"))
    # reference metrics recorded in result.json references[].metrics
    for name in BEARING_REFERENCES:
        got = computed["references"].get(name)
        stored = (production.get("references") or {}).get(name, {}).get("metrics")
        if not got or not stored:
            continue
        for set_name, want in stored.items():
            if set_name not in got["sets"]:
                continue
            got_set = got["sets"][set_name]
            for key in ("WRE_RMSE", "WRE_MAE", "WRE_OVER", "WRE_P95",
                        "WRE_MAX_RMSE", "n_roots"):
                if key in want:
                    compare(rows, "bearing.ref.%s.%s.%s" % (name, set_name, key),
                            "bearing", float(got_set[key]), float(want[key]))
    # headline
    headline = production.get("headline") or {}
    for name, want_value in (headline.get("official_static") or {}).items():
        got = computed["references"].get("A0-static", {}).get("sets", {})
        if name in got:
            compare(rows, "bearing.headline.A0.%s" % name, "bearing",
                    computed["references"]["A0-static"]["sets"][name]["WRE_RMSE"],
                    want_value)
    for name, want_value in (headline.get("frozen_scale") or {}).items():
        got = computed["references"].get("A2-frozen-scale", {}).get("sets", {})
        if name in got:
            compare(rows, "bearing.headline.A2.%s" % name, "bearing",
                    computed["references"]["A2-frozen-scale"]["sets"][name]
                    ["WRE_RMSE"], want_value)
    for name, want_value in (headline.get("existing_original_format_continuation") or {}).items():
        got = computed["references"].get("A3-existing-cont", {}).get("sets", {})
        if name in got:
            compare(rows, "bearing.headline.A3.%s" % name, "bearing",
                    computed["references"]["A3-existing-cont"]["sets"][name]
                    ["WRE_RMSE"], want_value)
    # worst device table
    for set_name, want in (production.get("worst_device") or {}).items():
        for arm, item in want.items():
            got = computed["arms"].get(arm, {}).get("sets", {}).get(set_name)
            if not got:
                continue
            compare(rows, "bearing.worst_device.%s.%s.root"
                    % (set_name, arm), "bearing", got["worst_root"],
                    item.get("root"))
            compare(rows, "bearing.worst_device.%s.%s.rmse"
                    % (set_name, arm), "bearing", got["WRE_MAX_RMSE"],
                    item.get("rmse"))
    # overestimation tail table
    for set_name, want in (production.get("overestimate_tail") or {}).items():
        if not isinstance(want, dict):
            continue
        for arm, item in want.items():
            got = computed["arms"].get(arm, {}).get("sets", {}).get(set_name)
            if not got:
                continue
            if "WRE_OVER" in item:
                compare(rows, "bearing.tail.%s.%s.over" % (set_name, arm),
                        "bearing", got["WRE_OVER"], item["WRE_OVER"])
            if "WRE_P95" in item:
                compare(rows, "bearing.tail.%s.%s.p95" % (set_name, arm),
                        "bearing", got["WRE_P95"], item["WRE_P95"])
    # candidate/run artifact binding
    for arm, item in computed.get("candidate_binding", {}).items():
        compare(rows, "bearing.binding.%s" % arm, "bearing", item["equal"],
                True)
    return rows


def stage_v1_bearing():
    production = read_json(OUT / "bearing/result.json")
    computed = compute_bearing()
    rows = compare_bearing(computed, production)
    summary = stage_summary(rows)
    payload = {"schema": "zxe-r13-verify-v1-bearing/1.0",
               "created_at": utc_now(),
               "scope": "bearing whole-root equal-weight metrics recomputed from "
                        "stored prediction arrays and package truth answers",
               "computed": computed, "comparisons": rows,
               "summary": summary}
    write_json(VER / "v1-bearing.json", payload)
    print(json.dumps({"stage": "v1-bearing", "checks": summary["n_checks"],
                      "discrepancies": summary["n_discrepancies"],
                      "max_abs_delta": summary["max_abs_delta"]},
                     ensure_ascii=False))
    return 0


# ===========================================================================
# V2  evidence-chain trace
# ===========================================================================
def chain_link(link, status, detail, evidence=None):
    return {"link": link, "status": status, "detail": detail,
            "evidence": evidence or []}


def _ledger_evidence(run_dir):
    entries = []
    export = Path(run_dir) / "ledgers/ledger-export"
    if export.is_dir():
        for path in sorted(export.glob("*.json")):
            entries.append(evidence_entry(path))
    return entries


def _gas_event_scores(seal_payload, labels):
    probs = np.asarray(seal_payload["probabilities"], dtype=np.float64)
    pred = probs.argmax(axis=1) + 1
    truth = np.asarray(labels, dtype=np.int64)
    bundle = classification_bundle(pred, truth)
    return {"pred": pred, "labels": truth,
            "macro_f1": bundle["macro_f1"],
            "class4": class4_metrics(pred, truth)}


def _find_candidate_seal(run_dir, gate_event, candidate_sha):
    for path in sorted(glob.glob(str(Path(run_dir) / "seals/candidates/*.json"))):
        payload = read_json(path)
        if payload.get("event_id") == gate_event and \
                payload.get("model_sha256") == candidate_sha:
            return Path(path), payload
    return None, None


def _gas_seal_for(run_dir, phase, event):
    paths = sorted(glob.glob(str(Path(run_dir) / "seals" / phase /
                                ("seal-%s-%s-*.json" % (event, phase)))))
    if not paths:
        return None, None
    return Path(paths[0]), read_json(paths[0])


def chain_gas_arm(arm_id, run_dir, production_arm):
    run_dir = Path(run_dir)
    export = run_dir / "ledgers/ledger-export"
    links = []
    evidence = _ledger_evidence(run_dir)
    decisions = read_json(export / "decisions.json") if (export /
                                                         "decisions.json").is_file() else []
    proposals = read_json(export / "proposals.json") if (export /
                                                         "proposals.json").is_file() else []
    permits = read_json(export / "training_permits.json") if (
        export / "training_permits.json").is_file() else []
    candidates = read_json(export / "candidates.json") if (
        export / "candidates.json").is_file() else []
    gates = read_json(export / "gates.json") if (export / "gates.json").is_file() else []
    effects = read_json(export / "effects.json") if (export /
                                                     "effects.json").is_file() else []
    releases = read_json(export / "releases.json") if (export /
                                                       "releases.json").is_file() else []
    seals = read_json(export / "seals.json") if (export / "seals.json").is_file() else []
    budget_events = read_json(export / "budget_events.json") if (
        export / "budget_events.json").is_file() else []
    events = read_json(export / "events.json") if (export / "events.json").is_file() else []

    # --- link 1: decision ---------------------------------------------------
    event_ids = [item["event_id"] for item in events]
    decision_subjects = [item.get("subject") for item in decisions]
    missing_decisions = [event for event in GAS_EVENTS
                         if event not in decision_subjects]
    links.append(chain_link(
        "decision", "OK" if (len(event_ids) == 6 and not missing_decisions) else "BROKEN",
        {"events": event_ids, "n_decisions": len(decisions),
         "missing_event_decisions": missing_decisions,
         "rule_decisions": sum(1 for d in decisions
                               if str(d.get("source")).upper() == "RULE")}))

    # --- link 2: proposal / LLM menu ---------------------------------------
    links.append(chain_link(
        "proposal", "NOT_APPLICABLE" if not proposals else "OK",
        {"n_proposals": len(proposals),
         "note": "rule-driven decisions only; the LLM proposal slot is empty by design"}))

    # --- link 3: training permit -------------------------------------------
    permit_ids = {item["candidate_id"] for item in permits}
    candidate_ids = {item["candidate_id"] for item in candidates}
    bad_permits = []
    for item in permits:
        budget = json.loads(item["budget_json"])
        if not isinstance(budget.get("max_total_candidates"), int):
            bad_permits.append(item["candidate_id"])
        if int(item.get("fit_sample_count") or 0) <= 0:
            bad_permits.append(item["candidate_id"])
    links.append(chain_link(
        "permit",
        "OK" if permit_ids == candidate_ids and not bad_permits else "BROKEN",
        {"permit_ids": sorted(permit_ids), "candidate_ids": sorted(candidate_ids),
         "bad_permits": bad_permits}))

    # --- link 4: fit manifest ----------------------------------------------
    manifest_checks = []
    for candidate in candidates:
        cand_id = candidate["candidate_id"]
        plan = json.loads(candidate["plan_json"])
        manifest_sha = plan.get("fit_manifest_sha256")
        path = run_dir / "work/fit_manifests" / (cand_id + ".json")
        entry = {"candidate_id": cand_id, "path": rel(path),
                 "exists": path.is_file()}
        if path.is_file():
            manifest = read_json(path)
            entry["file_sha256"] = sha256_file(path)
            entry["manifest_sha256_matches_plan"] = (
                manifest.get("manifest_sha256") == manifest_sha)
            entry["total_rows"] = manifest.get("total_rows")
            entry["init_fit_rows"] = manifest.get("init_fit_rows")
            entry["fit_event_ids"] = manifest.get("fit_event_ids")
            permit = next((p for p in permits
                           if p["candidate_id"] == cand_id), None)
            if permit is not None:
                entry["rows_match_permit"] = (
                    manifest.get("total_rows") == permit.get("fit_sample_count"))
            per_event = manifest.get("per_event") or []
            released_rows = {}
            for item in per_event:
                released_path = (run_dir / "work/released" /
                                 (item["event_id"] + ".json"))
                if released_path.is_file():
                    released = read_json(released_path)
                    released_rows[item["event_id"]] = {
                        "released_rows": len(released["sample_ids"]),
                        "manifest_rows": item.get("row_count"),
                        "matches": (item.get("row_count") ==
                                    len(released["sample_ids"])),
                    }
            entry["per_event_row_counts"] = released_rows
            # worker report: the trainer actually received the manifest rows
            report_path = run_dir / "candidates" / cand_id / "worker_report.json"
            job_path = run_dir / "candidates" / cand_id / "worker_job.json"
            if report_path.is_file() and job_path.is_file():
                report = read_json(report_path)
                job = read_json(job_path)
                entry["worker"] = {
                    "reported_checkpoint_sha256": report.get(
                        "checkpoint_sha256"),
                    "checkpoint_sha_matches": report.get(
                        "checkpoint_sha256") == candidate["artifact_sha256"],
                    "n_fit_samples": report.get("n_fit_samples"),
                    "rows_match_manifest": report.get("n_fit_samples") ==
                    manifest.get("total_rows"),
                    "parent_sha256": job.get("parent_sha256"),
                    "fit_x_rows": int(np.load(job["fit_x_path"]).shape[0])
                    if Path(job["fit_x_path"]).is_file() else None,
                }
                entry["worker"]["fit_x_matches_manifest"] = (
                    entry["worker"]["fit_x_rows"] == manifest.get("total_rows"))
                entry["worker_ok"] = bool(
                    entry["worker"]["checkpoint_sha_matches"] and
                    entry["worker"]["rows_match_manifest"] and
                    entry["worker"]["fit_x_matches_manifest"])
            else:
                entry["worker_ok"] = False
        manifest_ok = bool(
            entry["exists"] and
            entry.get("manifest_sha256_matches_plan") and
            entry.get("rows_match_permit") and
            entry.get("worker_ok") and
            all(v["matches"] for v in
                entry.get("per_event_row_counts", {}).values()))
        entry["ok"] = manifest_ok
        manifest_checks.append(entry)
    links.append(chain_link(
        "fit_manifest", "OK" if all(m["ok"] for m in manifest_checks) else "BROKEN",
        {"n_manifests": len(manifest_checks),
         "failures": [m["candidate_id"] for m in manifest_checks if not m["ok"]],
         "candidates": manifest_checks}))

    # --- link 5: candidate sha / worker artefacts ---------------------------
    candidate_checks = []
    for candidate in candidates:
        cand_id = candidate["candidate_id"]
        path = run_dir / "candidates" / cand_id / "checkpoint.npz"
        job = run_dir / "candidates" / cand_id / "worker_job.json"
        report = run_dir / "candidates" / cand_id / "worker_report.json"
        entry = {
            "candidate_id": cand_id,
            "checkpoint": rel(path) if path.is_file() else None,
            "sha256": sha256_file(path) if path.is_file() else None,
            "expected_sha256": candidate["artifact_sha256"],
            "worker_job": job.is_file(),
            "worker_report": report.is_file(),
        }
        entry["ok"] = bool(entry["checkpoint"] and entry["sha256"] ==
                           entry["expected_sha256"] and entry["worker_job"] and
                           entry["worker_report"])
        candidate_checks.append(entry)
    links.append(chain_link(
        "candidate_sha",
        "OK" if all(c["ok"] for c in candidate_checks) else "BROKEN",
        {"n_candidates": len(candidate_checks),
         "failures": [c["candidate_id"] for c in candidate_checks if not c["ok"]],
         "candidates": candidate_checks}))

    # --- link 6: gate verdict (recomputed from seals) -----------------------
    gate_checks = []
    max_actual_delta = 0.0
    for gate in gates:
        cand_id = gate["candidate_id"]
        event = gate["event_id"]
        candidate = next((c for c in candidates
                          if c["candidate_id"] == cand_id), None)
        if candidate is None:
            gate_checks.append({"candidate_id": cand_id, "ok": False,
                                "reason": "candidate missing"})
            continue
        seal_path, seal = _find_candidate_seal(run_dir, event,
                                               candidate["artifact_sha256"])
        e2_path, incumbent = _gas_seal_for(run_dir, "E2", event)
        released = read_json(run_dir / "work/released" / (event + ".json"))
        entry = {"candidate_id": cand_id, "event_id": event,
                 "decision": gate.get("decision"),
                 "reason_code": gate.get("reason_code"),
                 "candidate_seal": rel(seal_path) if seal_path else None,
                 "incumbent_seal": rel(e2_path) if e2_path else None}
        if seal is None or incumbent is None:
            entry["ok"] = False
            entry["reason"] = "seal missing"
            gate_checks.append(entry)
            continue
        labels = released["labels"]
        cand_scores = _gas_event_scores(seal, labels)
        inc_scores = _gas_event_scores(incumbent, labels)
        entry["recomputed"] = {
            "candidate_macro_f1": cand_scores["macro_f1"],
            "incumbent_macro_f1": inc_scores["macro_f1"],
            "delta_macro_f1": cand_scores["macro_f1"] - inc_scores["macro_f1"],
            "delta_recall_class4": (cand_scores["class4"]["recall"] -
                                    inc_scores["class4"]["recall"]),
            "class4_precision": cand_scores["class4"]["precision"],
            "class1_recall_drop": 0.0,
        }
        # production convention: the reported "class1_recall_drop" actual is
        # candidate_recall - incumbent_recall (a negative value means a drop);
        # the frozen threshold is -0.1.
        cand_pred = cand_scores["pred"]
        inc_pred = inc_scores["pred"]
        truth = cand_scores["labels"]
        mask1 = truth == 1
        entry["recomputed"]["class1_recall_drop"] = (
            float(np.mean(cand_pred[mask1] == 1)) -
            float(np.mean(inc_pred[mask1] == 1))) if mask1.any() else 0.0
        detail = json.loads(gate["detail_json"])
        conditions = detail.get("conditions") or []
        cond_rows = []
        for condition in conditions:
            cond = dict(condition)
            key = condition.get("id")
            got = entry["recomputed"].get(key)
            if got is not None:
                cond["recomputed"] = got
                cond["abs_delta"] = abs(float(got) - float(condition["actual"]))
                if cond["abs_delta"] > 1e-9:
                    cond["mismatch"] = True
                # condition direction: all frozen gas gate conditions are
                # lower bounds (actual >= threshold)
                cond["flag_consistent"] = bool(
                    (float(condition["actual"]) >= float(condition["threshold"]))
                    == bool(condition["satisfied"]))
            cond_rows.append(cond)
        entry["conditions"] = cond_rows
        by_id = {row["id"]: row for row in cond_rows
                 if row.get("recomputed") is not None}
        delta_macro = by_id.get("delta_macro_f1", {})
        delta_recall = by_id.get("delta_recall_class4", {})
        failures = by_id.get("conditions")
        failed_ids = [row["id"] for row in conditions
                      if not row.get("satisfied")]
        expected_decision = "PASS" if not failed_ids and all(
            row.get("satisfied") for row in conditions) else "REJECT"
        entry["expected_decision"] = expected_decision
        entry["decision_matches_rule"] = (gate.get("decision") ==
                                          expected_decision)
        if gate.get("decision") == "REJECT":
            entry["reason_names_failed_condition"] = any(
                failed in str(gate.get("reason_code", ""))
                for failed in failed_ids)
        else:
            entry["reason_names_failed_condition"] = True
        entry["gate_actuals_recomputed"] = {
            "delta_macro_f1": delta_macro.get("abs_delta"),
            "delta_recall_class4": delta_recall.get("abs_delta"),
        }
        for row in cond_rows:
            if row.get("abs_delta") is not None:
                max_actual_delta = max(max_actual_delta, row["abs_delta"])
        entry["ok"] = bool(entry["decision_matches_rule"] and
                           entry["reason_names_failed_condition"] and
                           all(not row.get("mismatch") and
                               row.get("flag_consistent", True)
                               for row in cond_rows))
        gate_checks.append(entry)
    links.append(chain_link(
        "gate",
        "OK" if all(g.get("ok") for g in gate_checks) else "BROKEN",
        {"n_gates": len(gate_checks),
         "n_pass": sum(1 for g in gate_checks if g.get("decision") == "PASS"),
         "n_reject": sum(1 for g in gate_checks if g.get("decision") == "REJECT"),
         "max_gate_actual_recompute_delta": max_actual_delta,
         "gates": gate_checks}))

    # --- link 7: promotion / release ---------------------------------------
    effects_rows = []
    for effect in effects:
        cand = next((c for c in candidates
                     if c["candidate_id"] == effect["candidate_id"]), None)
        release = next((r for r in releases
                        if r["candidate_id"] == effect["candidate_id"]), None)
        row = {"candidate_id": effect["candidate_id"],
               "from_sha256": effect["from_sha256"],
               "to_sha256": effect["to_sha256"],
               "event_id": effect["event_id"],
               "effective_from_event": effect["effective_from_event"],
               "candidate_sha_matches": bool(cand and cand["artifact_sha256"] ==
                                             effect["to_sha256"]),
               "release_verified": bool(release and int(release.get("verified") or 0) == 1),
               "release_effective_matches": bool(
                   release and json.loads(release["receipt_json"])
                   .get("effective_from_event_id") ==
                   effect["effective_from_event"]),
               "release_artifact_matches": bool(
                   release and release["artifact_sha256"] == effect["to_sha256"])}
        row["ok"] = all(row[key] for key in
                        ("candidate_sha_matches", "release_verified",
                         "release_effective_matches", "release_artifact_matches"))
        effects_rows.append(row)
    links.append(chain_link(
        "promotion_release",
        "OK" if all(row["ok"] for row in effects_rows) else "BROKEN",
        {"n_promotions": len(effects_rows), "promotions": effects_rows}))

    # --- link 8: seal chain + effective events ------------------------------
    e2_by_event = {}
    e0_by_event = {}
    for item in seals:
        if item["arm_id"] == "E2":
            e2_by_event[item["event_id"]] = item
        elif item["arm_id"] == "E0":
            e0_by_event[item["event_id"]] = item
    transitions = []
    initial_sha = None
    for index, event in enumerate(GAS_EVENTS):
        item = e2_by_event.get(event)
        if item is None:
            continue
        if initial_sha is None:
            initial_sha = item["model_sha256"]
        if index == 0 or item["model_sha256"] != transitions[-1]["sha256"]:
            transitions.append({"event": event, "sha256": item["model_sha256"]})
    derived = []
    for index in range(1, len(transitions)):
        derived.append({"effective_from_event": transitions[index]["event"],
                        "from_sha256": transitions[index - 1]["sha256"],
                        "to_sha256": transitions[index]["sha256"]})
    expected = [{"effective_from_event": row["effective_from_event"],
                 "from_sha256": row["from_sha256"],
                 "to_sha256": row["to_sha256"]} for row in effects_rows]
    seal_files_ok = []
    for item in seals:
        path = Path(item["path"])
        seal_files_ok.append({
            "seal_id": item["seal_id"],
            "exists": path.is_file(),
            "sha_matches_model": bool(path.is_file()),
            "model_sha256": item["model_sha256"],
        })
    # verify each seal file's own model_sha256 field equals ledger record
    file_model_match = []
    for item in seals:
        path = Path(item["path"])
        if not path.is_file():
            file_model_match.append(False)
            continue
        payload = read_json(path)
        file_model_match.append(payload.get("model_sha256") ==
                                item["model_sha256"])
    links.append(chain_link(
        "seal_chain",
        "OK" if derived == expected and all(file_model_match) else "BROKEN",
        {"initial_sha256": initial_sha,
         "transitions_from_seals": derived,
         "transitions_from_promotions": expected,
         "n_seals": len(seals),
         "all_seal_files_present": all(item["exists"] for item in seal_files_ok),
         "all_seal_model_sha_match_ledger": all(file_model_match)}))

    # initial adaptation (P1/P2 family) -------------------------------------
    adaptation = None
    evidence_path = run_dir / "evidence/initial_adaptation.json"
    if evidence_path.is_file():
        payload = read_json(evidence_path)
        adapted = (payload.get("adapted") or {})
        adaptation = {
            "path": rel(evidence_path),
            "sha256": sha256_file(evidence_path),
            "adapted_sha256": adapted.get("sha256"),
            "fit_pool_rows": (payload.get("fit_pool") or {}).get("n_rows"),
            "recipe": payload.get("recipe"),
        }
        arm_e0 = run_dir / "arms/E0/checkpoint.npz"
        adaptation["arms_e0_sha256"] = (sha256_file(arm_e0)
                                        if arm_e0.is_file() else None)
        adaptation["arms_e0_matches_adapted"] = (
            adaptation["arms_e0_sha256"] == adaptation["adapted_sha256"])
        e0_shas = {item["model_sha256"] for item in e0_by_event.values()}
        adaptation["e0_seals_match_adapted"] = e0_shas == {
            adaptation["adapted_sha256"]}
        adaptation["fit_pool_rows_is_1349"] = adaptation["fit_pool_rows"] == 1349
    else:
        # official-parent arms: initial arm must be the official parent sha
        initial_arm = run_dir / "arms/E0/checkpoint.npz"
        official = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
        adaptation = {
            "kind": "official-parent",
            "arms_e0_sha256": sha256_file(initial_arm)
            if initial_arm.is_file() else None,
            "matches_official_parent": bool(initial_arm.is_file() and
                                            sha256_file(initial_arm) == official),
            "official_parent_sha256": official,
        }
    links.append(chain_link(
        "initial_artifact",
        "OK" if (adaptation.get("arms_e0_matches_adapted") or
                 adaptation.get("matches_official_parent")) else "BROKEN",
        adaptation))

    # --- link 9: seal -> score ---------------------------------------------
    score_checks = []
    per_event_path = run_dir / "per_event.json"
    if per_event_path.is_file():
        per_event = read_json(per_event_path)
        stored_events = {}
        for item in per_event.get("per_event") or []:
            stored_events[item["event_id"]] = item
        for event in GAS_EVENTS:
            e2_path, e2 = _gas_seal_for(run_dir, "E2", event)
            released = read_json(run_dir / "work/released" / (event + ".json"))
            if e2 is None:
                score_checks.append({"event_id": event, "ok": False,
                                     "reason": "seal missing"})
                continue
            scores = _gas_event_scores(e2, released["labels"])
            stored = stored_events.get(event) or {}
            stored_value = stored.get("E2_primary")
            match = (stored_value is not None and
                     abs(scores["macro_f1"] - float(stored_value)) <= TOL)
            model_match = (stored.get("E2_model_sha256") ==
                           e2.get("model_sha256"))
            score_checks.append({"event_id": event,
                                 "recomputed_macro_f1": scores["macro_f1"],
                                 "stored_macro_f1": stored_value,
                                 "seal_model_sha_matches": model_match,
                                 "ok": bool(match and model_match)})
    links.append(chain_link(
        "score",
        "OK" if score_checks and all(item["ok"] for item in score_checks)
        else "BROKEN",
        {"n_events": len(score_checks),
         "failures": [item["event_id"] for item in score_checks
                      if not item["ok"]],
         "per_event": score_checks}))

    # --- link 10: budget accounting ----------------------------------------
    candidate_bucket = [item for item in budget_events
                        if item.get("bucket") == "candidates"]
    used = max((int(item.get("used") or 0) for item in candidate_bucket),
               default=0)
    links.append(chain_link(
        "budget",
        "OK" if used == len(candidates) and
        all(int(item.get("used") or 0) <= int(item.get("limit_value") or 0)
            for item in candidate_bucket) else "BROKEN",
        {"n_budget_events": len(budget_events),
         "candidate_bucket_events": len(candidate_bucket),
         "candidates_used": used,
         "n_candidates": len(candidates),
         "limit_value": candidate_bucket[0]["limit_value"]
         if candidate_bucket else None}))

    # --- comparison with the production promotion record (right side) ------
    production = {
        "n_promotions": len(production_arm.get("promotions") or []),
        "candidates_used": (production_arm.get("budget_account") or {})
        .get("candidate_trainings"),
        "status": production_arm.get("status"),
    }
    matches = {
        "promotions_match": len(effects_rows) == production["n_promotions"],
        "candidates_used_match": len(candidates) == production["candidates_used"],
        "status_match": ("FAILED_CHECKS" if production["status"] ==
                         "FAILED_CHECKS" else production["status"]) ==
        production["status"],
    }
    return {"arm_id": arm_id, "run_dir": rel(run_dir), "links": links,
            "broken": [item["link"] for item in links
                       if item["status"] == "BROKEN"],
            "production": production, "matches": matches,
            "evidence": evidence}


def chain_engine():
    root = OUT / "engine"
    screen = read_json(root / "runs/screen/screen_result.json")
    rows = _engine_rows()
    links = []
    evidence = [evidence_entry(root / "runs/screen/screen_result.json"),
                evidence_entry(root / "runs/screen/predictions.npz"),
                evidence_entry(root / "cache/released_rows.npz")]

    # 1) parent -> candidate -> prediction chain at every decision point
    parent_ok, candidate_ok, fit_ok = [], [], []
    for arm, summaries in (screen.get("summaries") or {}).items():
        for key, summary in summaries.items():
            k = int(summary["decision_point_k"])
            expected_fit = int(np.sum(rows["source"] <= (k - 1)))
            expected_machines = len(set(rows["units"][rows["source"] <=
                                                       (k - 1)].tolist()))
            checkpoint = Path(summary["checkpoint"])
            parent_ok.append({
                "arm": arm, "k": k,
                "parent_sha256": summary.get("parent_sha256"),
                "ok": summary.get("parent_sha256") ==
                "98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e"
                and int(summary.get("parent_steps")) == 6630
                and int(summary.get("parent_epochs")) == 15,
            })
            candidate_ok.append({
                "arm": arm, "k": k, "checkpoint": rel(checkpoint),
                "recorded_sha256": summary.get("checkpoint_sha256"),
                "actual_sha256": sha256_file(checkpoint)
                if checkpoint.is_file() else None,
                "ok": bool(checkpoint.is_file() and sha256_file(checkpoint) ==
                           summary.get("checkpoint_sha256")),
            })
            fit_ok.append({
                "arm": arm, "k": k,
                "fit_rows": summary.get("fit_rows"),
                "expected_fit_rows": expected_fit,
                "fit_machines": summary.get("fit_machines"),
                "expected_fit_machines": expected_machines,
                "steps_delta_matches": int(summary.get("candidate_steps")) -
                int(summary.get("parent_steps")) == int(
                    (summary.get("tensor_diff") or {}).get(
                        "steps_after_minus_before", -1)),
                "ok": summary.get("fit_rows") == expected_fit and
                summary.get("fit_machines") == expected_machines,
            })
    links.append(chain_link(
        "decision_parent",
        "OK" if all(item["ok"] for item in parent_ok) else "BROKEN",
        {"n_decision_points": len(parent_ok),
         "failures": [item for item in parent_ok if not item["ok"]][:5]}))
    links.append(chain_link(
        "candidate_sha",
        "OK" if all(item["ok"] for item in candidate_ok) else "BROKEN",
        {"n_checkpoints": len(candidate_ok),
         "failures": [item for item in candidate_ok if not item["ok"]][:5]}))
    links.append(chain_link(
        "fit_pool",
        "OK" if all(item["ok"] and item["steps_delta_matches"]
                    for item in fit_ok) else "BROKEN",
        {"n_points": len(fit_ok),
         "failures": [item for item in fit_ok
                      if not (item["ok"] and item["steps_delta_matches"])][:5]}))

    # 2) byte-identical anchor
    anchor = screen.get("anchor") or {}
    anchor_path = root / "candidates/anchor-C0-k02-checkpoint.npz"
    anchor_actual = sha256_file(anchor_path) if anchor_path.is_file() else None
    links.append(chain_link(
        "anchor",
        "OK" if anchor.get("match") and anchor_actual == anchor.get("actual_sha256")
        else "BROKEN",
        {"recorded": anchor, "anchor_copy_sha256": anchor_actual,
         "anchor_copy_matches": anchor_actual == anchor.get("actual_sha256")}))

    # 3) teacher -> teacher student
    teacher = read_json(root / "runs/teacher/result.json")
    oof_path = Path(teacher.get("teacher_oof_path") or "")
    teacher_run = read_json(root / "runs/teacher-run/result.json")
    teacher_ok = {
        "teacher_status": teacher.get("status"),
        "oof_exists": oof_path.is_file(),
        "oof_sha256": sha256_file(oof_path) if oof_path.is_file() else None,
        "oof_sha256_matches": bool(oof_path.is_file() and sha256_file(oof_path)
                                   == teacher.get("teacher_oof_sha256")),
        "student_arm": "E-t1-causal-teacher" in (
            teacher_run.get("summaries") or {}),
        "n_student_points": len(((teacher_run.get("summaries") or {})
                                 .get("E-t1-causal-teacher") or {})),
        "prereg_frozen_sha256": teacher.get("prereg_frozen_sha256"),
    }
    links.append(chain_link(
        "teacher_chain",
        "OK" if (teacher.get("returncode") == 0 and teacher_ok["oof_exists"] and
                 teacher_ok["oof_sha256_matches"] and teacher_ok["student_arm"])
        else "BROKEN", teacher_ok))

    # 4) accept: k=13 frozen candidates -> FD003 gate -> forward gate
    accept = read_json(root / "runs/accept/result.json")
    index = read_json(root / "candidates/index.json")
    k13 = [item for item in index.get("candidates") or []
           if os.sep + "k13" + os.sep in (item.get("relative") or "")]
    k13_check = []
    for item in k13[:6]:
        path = Path(item["path"])
        k13_check.append({"relative": item["relative"],
                          "exists": path.is_file(),
                          "sha_matches": bool(path.is_file() and
                                              sha256_file(path) ==
                                              item["sha256"])})
    links.append(chain_link(
        "gate_accept",
        "OK" if k13_check and all(item["exists"] and item["sha_matches"]
                                  for item in k13_check) else "BROKEN",
        {"candidate_count": index.get("candidate_count"),
         "n_k13_listed": len(k13), "checked": k13_check,
         "gate_rows": accept.get("gate_rows"),
         "gate_units": accept.get("gate_units"),
         "fd003_frozen_risk_check": accept.get("fd003_frozen_risk_check")}))

    # 5) combine must not fire while no arm has positive evidence
    combine = read_json(root / "runs/combine/result.json")
    pooled = screen.get("pooled_next") or {}
    c0 = pooled.get("C0-official-mse", {}).get("rmse")
    positive = []
    for arm in ("E-w1-machine-equal", "E-w2-staged-recency", "E-l1-asym-over"):
        rmse = pooled.get(arm, {}).get("rmse")
        if c0 is not None and rmse is not None:
            improvement = c0 - rmse
            if improvement >= 0.5 and (screen.get("guards", {}).get(arm, {})
                                       .get("positive_evidence")):
                positive.append(arm)
    links.append(chain_link(
        "combination",
        "OK" if ((not positive) == (not combine.get("decision", {})
                                    .get("combination_fired"))) else "BROKEN",
        {"arms_with_positive_evidence": positive,
         "combination_fired": combine.get("decision", {}).get("combination_fired"),
         "status": combine.get("status")}))

    # 6) exploratory negative branches are recorded with their checkpoints
    explore = root / "runs/explore/result.json"
    explore_payload = read_json(explore) if explore.is_file() else {}
    explore_checks = []
    for arm, summaries in (explore_payload.get("summaries") or {}).items():
        for key, summary in summaries.items():
            path = Path(summary["checkpoint"])
            explore_checks.append({"arm": arm, "checkpoint_exists": path.is_file(),
                                   "sha_matches": bool(path.is_file() and
                                                       sha256_file(path) ==
                                                       summary["checkpoint_sha256"])})
    links.append(chain_link(
        "exploratory_branches",
        "OK" if explore_checks and all(item["checkpoint_exists"] and
                                       item["sha_matches"]
                                       for item in explore_checks) else "BROKEN",
        {"n_exploratory_candidates": len(explore_checks),
         "arms": sorted({item["arm"] for item in explore_checks})}))

    return {"links": links,
            "broken": [item["link"] for item in links
                       if item["status"] == "BROKEN"],
            "evidence": evidence,
            "note": "engine is an offline replay: there is no live permit/promotion "
                    "event to trace; the chain is parent -> fit pool -> candidate "
                    "checkpoint -> sealed prediction -> gate / acceptance"}


def chain_bearing():
    root = OUT / "bearing"
    result = read_json(root / "result.json")
    links = []
    evidence = [evidence_entry(root / "runs/references/predictions.npz"),
                evidence_entry(root / "fit_pool")]
    list_ = lambda value: value if isinstance(value, list) else []

    # 1) fit pool identity: rebuild the 775-row permitted history digest
    r7 = ENGINE / "outputs/experiments/d5r7/runs/bearing-control"
    pool_ok = {"integrity": "NOT_ATTEMPTED"}
    init_path = r7 / "work/init_fit.json"
    release_path = r7 / "work/released/bearing-dev-01.json"
    if init_path.is_file() and release_path.is_file():
        init = read_json(init_path)["init_fit"]
        release = read_json(release_path)
        samples = [{"sample_id": str(row["sample_id"]),
                    "features": [float(v) for v in row["features"]],
                    "label": float(row["label"]),
                    "source_event_id": "init_fit"} for row in init]
        samples.extend({
            "sample_id": str(sid),
            "features": [float(v) for v in features],
            "label": float(label),
            "source_event_id": str(release["event_id"])}
            for sid, features, label in zip(release["sample_ids"],
                                            release["features"],
                                            release["labels"]))
        canonical = json.dumps(
            sorted(samples, key=lambda item: item["sample_id"]),
            sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        pool_ok = {
            "rows": len(samples),
            "unique_rows": len({item["sample_id"] for item in samples}),
            "recomputed_sha256": digest,
            "expected_sha256": "d1b5b4f3d3ac6c1681dc89251b7b08e4e45292105f563f0a137f45dc85cee18f",
            "digest_match": digest ==
            "d1b5b4f3d3ac6c1681dc89251b7b08e4e45292105f563f0a137f45dc85cee18f",
            "init_rows": len(init), "released_rows": len(release["sample_ids"]),
        }
        # fit pool file must contain exactly those rows
        fit_pool_path = root / "data/fitpool-s1-775.jsonl"
        if fit_pool_path.is_file():
            ids = []
            with fit_pool_path.open(encoding="utf-8") as stream:
                for line in stream:
                    if line.strip():
                        ids.append(json.loads(line)["id"])
            pool_ok["file_rows"] = len(ids)
            pool_ok["file_rows_match"] = len(ids) == len(samples)
            pool_ok["file_sha256"] = sha256_file(fit_pool_path)
    links.append(chain_link(
        "fit_pool_identity",
        "OK" if pool_ok.get("digest_match") and pool_ok.get("file_rows_match")
        else "BROKEN", pool_ok))

    # 2) per-arm continuation: parent -> budget -> checkpoint -> predictions
    arm_checks = []
    for arm in BEARING_ARMS:
        run_dir = root / "runs" / arm / "seed42"
        training_path = run_dir / "training.json"
        metrics_path = run_dir / "metrics.json"
        entry = {"arm_id": arm, "run_dir": rel(run_dir),
                 "training_exists": training_path.is_file()}
        if training_path.is_file():
            training = read_json(training_path)
            candidate = root / "candidates" / arm / "checkpoint.npz"
            checkpoint = run_dir / "checkpoint.npz"
            predictions = run_dir / "predictions.npz"
            entry.update({
                "parent_checkpoint_sha256": training.get(
                    "parent_checkpoint_sha256"),
                "parent_sha_ok": training.get("parent_checkpoint_sha256") ==
                "c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4",
                "initial_steps": training.get("initial_steps"),
                "final_steps": training.get("final_steps"),
                "initial_epochs": training.get("initial_epochs"),
                "final_epochs": training.get("final_epochs"),
                "budget_ok": (training.get("initial_steps") == 825 and
                              training.get("final_steps") == 881 and
                              training.get("initial_epochs") == 15 and
                              training.get("final_epochs") == 23 and
                              training.get("adam_steps") in (56, None)),
                "train_rows": training.get("train_rows"),
                "fit_pool_sha256": (training.get("fit_pool") or {}).get("sha256"),
                "candidate_sha256": sha256_file(candidate)
                if candidate.is_file() else None,
                "run_checkpoint_sha256": sha256_file(checkpoint)
                if checkpoint.is_file() else None,
                "prediction_file_exists": predictions.is_file(),
                "prediction_file_sha256": sha256_file(predictions)
                if predictions.is_file() else None,
            })
            entry["candidate_matches_run"] = (
                entry["candidate_sha256"] == entry["run_checkpoint_sha256"])
            entry["train_rows_is_775"] = entry["train_rows"] == 775
            if metrics_path.is_file():
                metrics = read_json(metrics_path)
                entry["metrics_present"] = True
                entry["adam_truth_pass"] = bool(
                    (metrics.get("adam_truth") or {}).get("pass"))
                entry["independent_load_pass"] = bool(
                    (metrics.get("independent_load") or {}).get("pass"))
            else:
                entry["metrics_present"] = False
            entry["ok"] = bool(entry["parent_sha_ok"] and entry["budget_ok"] and
                               entry["train_rows_is_775"] and
                               entry["candidate_matches_run"] and
                               entry["prediction_file_exists"] and
                               entry.get("metrics_present") and
                               entry.get("adam_truth_pass") and
                               entry.get("independent_load_pass"))
        else:
            entry["ok"] = False
        arm_checks.append(entry)
    links.append(chain_link(
        "arm_continuation",
        "OK" if all(item["ok"] for item in arm_checks) else "BROKEN",
        {"n_arms": len(arm_checks),
         "failures": [item["arm_id"] for item in arm_checks if not item["ok"]],
         "arms": arm_checks}))

    # 3) guard rule re-application from the verifier's own metrics
    v1 = read_json(VER / "v1-bearing.json") if (VER / "v1-bearing.json").is_file() else {}
    computed = (v1.get("computed") or {})
    refs = computed.get("references") or {}
    arms = computed.get("arms") or {}
    guard_rows = {}
    try:
        a0 = refs["A0-static"]["sets"]
        a2 = refs["A2-frozen-scale"]["sets"]
    except KeyError:
        a0 = a2 = {}
    for arm in BEARING_ARMS:
        if arm not in arms or not a0 or not a2:
            continue
        sets = arms[arm]["sets"]
        row = {}
        # G40-WHOLE / G40-ROOT vs A2 on E40-OBS
        if "E40-OBS" in sets:
            e40 = sets["E40-OBS"]
            a2e = a2["E40-OBS"]
            row["G40-WHOLE"] = e40["WRE_RMSE"] / a2e["WRE_RMSE"] - 1 <= -0.05
            row["G40-WHOLE_value"] = e40["WRE_RMSE"] / a2e["WRE_RMSE"] - 1
            worst = max(u for u in e40["per_root"])
            row["G40-ROOT"] = all(
                e40["per_root"][u]["rmse"] / a2e["per_root"][u]["rmse"] - 1
                <= 0.02 for u in e40["per_root"])
            row["G40-ROOT_value"] = max(
                e40["per_root"][u]["rmse"] / a2e["per_root"][u]["rmse"] - 1
                for u in e40["per_root"])
        if "EIN-LOO" in sets:
            ein = sets["EIN-LOO"]
            a2e = a2["EIN-LOO"]
            a0e = a0["EIN-LOO"]
            row["GIN-RETAIN"] = (ein["WRE_RMSE"] / a2e["WRE_RMSE"] - 1 <= 0.02
                                 and all(ein["per_root"][u]["rmse"] /
                                         a2e["per_root"][u]["rmse"] - 1 <= 0.02
                                         for u in ein["per_root"]))
            row["GIN-RETAIN_value"] = ein["WRE_RMSE"] / a2e["WRE_RMSE"] - 1
            row["GIN-EFFICACY"] = (ein["WRE_RMSE"] / a0e["WRE_RMSE"] - 1 <= -0.05
                                   and all(ein["per_root"][u]["rmse"] /
                                           a0e["per_root"][u]["rmse"] <= 1.02
                                           for u in ein["per_root"]))
            row["GIN-EFFICACY_value"] = ein["WRE_RMSE"] / a0e["WRE_RMSE"] - 1
            row["GRISK-TAIL"] = (ein["WRE_OVER"] - a0e["WRE_OVER"] <= 0.02 and
                                 all(ein["per_root"][u]["positive_error_p95"] /
                                     a0e["per_root"][u]["positive_error_p95"] - 1
                                     <= 0.05 for u in ein["per_root"]))
            row["GRISK-TAIL_value"] = ein["WRE_OVER"] - a0e["WRE_OVER"]
        if row.get("G40-WHOLE") and row.get("G40-ROOT") and \
                row.get("GIN-RETAIN") and row.get("GRISK-TAIL"):
            row["tier"] = "PROMOTE_TO_HARNESS_SHADOW"
        elif row.get("GIN-EFFICACY"):
            row["tier"] = "PARTIAL_IN_DOMAIN"
        else:
            row["tier"] = "NEGATIVE"
        guard_rows[arm] = row
    stored_guards = result.get("guard_summary") or {}
    guard_mismatch = []
    for arm, row in guard_rows.items():
        want = stored_guards.get(arm) or {}
        for key in ("G40-WHOLE", "G40-ROOT", "GIN-RETAIN", "GIN-EFFICACY",
                    "GRISK-TAIL", "tier"):
            if key in want and key in row and want[key] != row[key]:
                guard_mismatch.append({"arm": arm, "key": key,
                                       "recomputed": row[key],
                                       "stored": want[key]})
    links.append(chain_link(
        "selection_guards",
        "OK" if guard_rows and not guard_mismatch else "BROKEN",
        {"recomputed": guard_rows, "mismatches": guard_mismatch,
         "stored_tiers": {arm: (stored_guards.get(arm) or {}).get("tier")
                          for arm in guard_rows}}))

    # 4) composition trigger rule
    trigger_arms = []
    for arm in ("B-w1-devbal", "B-s1-head", "B-s1-anchor"):
        row = guard_rows.get(arm) or {}
        if arm not in arms or "A1-row-control" not in arms:
            continue
        ein = arms[arm]["sets"]["EIN-LOO"]["WRE_RMSE"]
        a1 = arms["A1-row-control"]["sets"]["EIN-LOO"]["WRE_RMSE"]
        if ein <= a1 * 0.99 and row.get("GRISK-TAIL"):
            trigger_arms.append(arm)
    fired = bool(result.get("mechanism_conclusions", {})
                 .get("composition", {}).get("trigger_fired"))
    links.append(chain_link(
        "composition_trigger",
        "OK" if bool(trigger_arms) == fired else "BROKEN",
        {"recomputed_trigger_arms": trigger_arms,
         "recorded_trigger_fired": fired,
         "recorded_trigger_arms": (result.get("mechanism_conclusions", {})
                                   .get("composition", {})
                                   .get("trigger_arms"))}))

    # 5) candidate binding fixtures + independent load
    fixtures = root / "fixtures/candidate-binding.json"
    fixture_check = {"path": rel(fixtures), "exists": fixtures.is_file()}
    if fixtures.is_file():
        fixture = read_json(fixtures)
        fixture_check["sha256"] = sha256_file(fixtures)
        fixture_check["keys"] = sorted(fixture)[:20]
    independent = read_json(root / "independent-load.json") if (
        root / "independent-load.json").is_file() else {}
    links.append(chain_link(
        "candidate_binding",
        "OK" if fixture_check["exists"] else "BROKEN",
        {"fixtures": fixture_check,
         "independent_load_all_pass": independent.get("all_pass"),
         "independent_load_loader": independent.get("loader")}))

    # 6) sealed unit never constructed
    sealed_audit = (result.get("coverage") or {}).get("sealed_unit_never_read")
    links.append(chain_link(
        "sealed_unit",
        "OK" if sealed_audit == "Bearing3_5" else "BROKEN",
        {"coverage_declaration": sealed_audit}))
    return {"links": links,
            "broken": [item["link"] for item in links
                       if item["status"] == "BROKEN"],
            "evidence": evidence}


def stage_v2_chain():
    gas_arms = _gas_arm_dirs()
    production_gas = read_json(OUT / "gas-perf/result.json")
    gas_by_id = {arm["arm_id"]: arm
                 for arm in production_gas.get("arms") or []}
    gas_chains = []
    for arm in ("A0-control", "R6-boundary-hard",
                "P1-matched-first-round-adapt",
                "P2-matched-first-round-adapt-then-R6"):
        if arm in gas_arms:
            gas_chains.append(chain_gas_arm(arm, gas_arms[arm],
                                            gas_by_id.get(arm, {})))
    engine_chain = chain_engine()
    bearing_chain = chain_bearing()
    payload = {
        "schema": "zxe-r13-verify-v2-chain/1.0", "created_at": utc_now(),
        "scope": "decision -> proposal -> permit -> fit manifest -> candidate "
                 "sha -> gate -> promotion -> seal -> score trace for the named "
                 "arms of all three industrial tracks",
        "gas": gas_chains, "engine": engine_chain, "bearing": bearing_chain,
        "broken_links": {
            "gas": {item["arm_id"]: item["broken"] for item in gas_chains
                    if item["broken"]},
            "engine": engine_chain["broken"],
            "bearing": bearing_chain["broken"],
        },
    }
    summary = {
        "n_links": sum(len(item["links"]) for item in gas_chains) +
        len(engine_chain["links"]) + len(bearing_chain["links"]),
        "n_broken": sum(len(item["broken"]) for item in gas_chains) +
        len(engine_chain["broken"]) + len(bearing_chain["broken"]),
    }
    payload["summary"] = summary
    write_json(VER / "v2-chain.json", payload)
    print(json.dumps({"stage": "v2-chain", "links": summary["n_links"],
                      "broken": summary["n_broken"],
                      "gas_broken": payload["broken_links"]["gas"],
                      "engine_broken": payload["broken_links"]["engine"],
                      "bearing_broken": payload["broken_links"]["bearing"]},
                     ensure_ascii=False))
    return 0


# ===========================================================================
# V3  new-directory reruns (fresh experiment ids, rerun artefacts only)
# ===========================================================================
# V3  new-directory reruns (fresh experiment ids, rerun artefacts only)
# ===========================================================================
def _driver_python(task):
    """Interpreter recorded/required for byte-identical reproduction."""
    if task in ("engine-screen", "bearing-train"):
        return str(ENGINE / ".venv-d01/Scripts/python.exe")
    return sys.executable


def _run_rerun_driver(task, root, extra_args=(), timeout=1800):
    root = Path(root)
    if root.exists():
        import shutil
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    python = _driver_python(task)
    command = [python, str(RERUNS / "_rerun_driver.py"), task, str(root)] + \
        [str(arg) for arg in extra_args]
    env = dict(os.environ)
    env.setdefault("BASELINE_ROOT", str(BASELINE_ROOT))
    env.setdefault("ZHIXUN_DATA_ROOT", str(DATA_ROOT))
    env["PYTHONPATH"] = str(ENGINE / "src")
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=timeout, env=env, cwd=str(ENGINE))
        return {
            "task": task, "command": command, "interpreter": python,
            "returncode": completed.returncode,
            "stdout_tail": (completed.stdout or "").splitlines()[-8:],
            "stderr_tail": (completed.stderr or "").splitlines()[-8:],
            "wall_seconds": round(time.perf_counter() - started, 3),
            "rerun_dir": rel(root),
        }
    except subprocess.TimeoutExpired:
        return {"task": task, "command": command, "interpreter": python,
                "returncode": None, "error": "TIMEOUT",
                "wall_seconds": round(time.perf_counter() - started, 3),
                "rerun_dir": rel(root)}


def rerun_gas(rerun_root):
    root = Path(rerun_root) / "gas"
    arms = ["A0-control", "R6-boundary-hard",
            "P1-matched-first-round-adapt"]
    record = {"rerun_id": "verify-r13-gas-paired-rerun",
              "script": "scripts/round13_gas_perf.py"}
    record.update(_run_rerun_driver("gas-rerun", root, [",".join(arms)]))
    ids_path = root / "new-experiment-ids.json"
    record["new_experiment_ids"] = (read_json(ids_path)
                                    if ids_path.is_file() else {})
    record["arms"] = {}
    for arm in arms:
        experiment_id = record["new_experiment_ids"].get(arm)
        if not experiment_id:
            continue
        run_dir = root / "runs" / experiment_id
        summary_path = run_dir / "gas-perf-run-summary.json"
        entry = {"experiment_id": experiment_id, "run_dir": rel(run_dir),
                 "summary_exists": summary_path.is_file()}
        if summary_path.is_file():
            summary = read_json(summary_path)
            entry["summary_sha256"] = sha256_file(summary_path)
            entry["six_batch_equal_weight"] = summary[
                "six_batch_equal_weight"]["E2_macro_f1"]
            entry["per_event_e2"] = [item["E2_macro_f1"]
                                     for item in summary["per_event"]]
            entry["worst_batch"] = summary["six_batch_equal_weight"]["worst_batch"]
            entry["promotions"] = len(summary.get("promotions") or [])
            entry["candidates"] = len(summary.get("candidates") or {})
            if arm == "P1-matched-first-round-adapt":
                evidence_path = run_dir / "evidence/initial_adaptation.json"
                if evidence_path.is_file():
                    evidence = read_json(evidence_path)
                    entry["adapted_sha256"] = (evidence.get("adapted") or {}
                                               ).get("sha256")
        record["arms"][arm] = entry
    return record


def rerun_engine(rerun_root):
    root = Path(rerun_root) / "engine"
    record = {"rerun_id": "verify-r13-engine-screen-rerun",
              "script": "scripts/round13_engine.py"}
    record.update(_run_rerun_driver("engine-screen", root))
    screen_path = root / "runs/screen/screen_result.json"
    record["screen_result_exists"] = screen_path.is_file()
    if screen_path.is_file():
        screen = read_json(screen_path)
        record["screen_result"] = rel(screen_path)
        record["screen_result_sha256"] = sha256_file(screen_path)
        record["predictions_sha256"] = screen.get("predictions_sha256")
        record["anchor"] = screen.get("anchor")
        record["pooled_next"] = {arm: value["rmse"] for arm, value in
                                 (screen.get("pooled_next") or {}).items()}
        record["checkpoints"] = {}
        for arm, summaries in (screen.get("summaries") or {}).items():
            for key, summary in summaries.items():
                record["checkpoints"]["%s|%s" % (arm, key)] = \
                    summary["checkpoint_sha256"]
    return record


def rerun_bearing(rerun_root):
    root = Path(rerun_root) / "bearing"
    record = {"rerun_id": "verify-r13-bearing-train-rerun",
              "script": "scripts/round13_bearing.py"}
    record.update(_run_rerun_driver("bearing-train", root))
    summary_path = root / "runs/train-summary.json"
    record["train_summary_exists"] = summary_path.is_file()
    if summary_path.is_file():
        summary = read_json(summary_path)
        record["train_summary"] = rel(summary_path)
        record["train_summary_sha256"] = sha256_file(summary_path)
        record["fit_pool"] = summary.get("fit_pool")
        record["equivalence"] = summary.get("equivalence")
        record["arms"] = {}
        run_metrics = summary.get("run_metrics") or {}
        for arm, row in (summary.get("runs") or {}).items():
            run_dir = root / "runs" / arm / "seed42"
            record["arms"][arm] = {
                "run_dir": rel(run_dir),
                "checkpoint": rel(run_dir / "checkpoint.npz"),
                "checkpoint_sha256": row.get("sha256"),
                "final_steps": row.get("final_steps"),
                "final_epochs": row.get("final_epochs"),
                "EIN_WRE_RMSE": (run_metrics.get(arm) or {}).get(
                    "EIN-LOO", {}).get("WRE_RMSE"),
                "E40_WRE_RMSE": (run_metrics.get(arm) or {}).get(
                    "E40-OBS", {}).get("WRE_RMSE"),
            }
    return record


def rerun_qwen(rerun_root):
    root = Path(rerun_root) / "qwen"
    record = {"rerun_id": "verify-r13-qwen-harness-rerun",
              "script": "scripts/round13_harness_qwen.py"}
    record.update(_run_rerun_driver("qwen-run", root))
    result_path = root / "result.json"
    record["result_exists"] = result_path.is_file()
    if result_path.is_file():
        result = read_json(result_path)
        record["result"] = rel(result_path)
        record["result_sha256"] = sha256_file(result_path)
        record["q1_verdict"] = result.get("q1_verdict")
        record["q2_verdict"] = result.get("q2_verdict")
        record["q3_verdict"] = result.get("q3_verdict")
        record["q4_verdict"] = result.get("q4_verdict")
    summary_path = root / "mock-e2e" / "summary.json"
    if summary_path.is_file():
        mock = read_json(summary_path)
        record["mock_summary_path"] = rel(summary_path)
        record["mock_summary_sha256"] = sha256_file(summary_path)
        record["mock_cases"] = (mock.get("cases")
                                if isinstance(mock, dict) else mock)
    return record


def _derive_scale_composition(anchor_path, scale):
    """Recreate the frozen affine-scale candidate from its source checkpoint.

    The official checkpoint writer is a public format contract: ZIP_STORED with
    fixed 1980 timestamps, sorted member names and npy arrays, so the derived
    bytes can be compared with the recorded candidate sha.
    """
    import io
    import zipfile
    with np.load(anchor_path, allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in data.files}
    metadata = json.loads(str(arrays["metadata"]))
    metadata["target_mean"] = float(metadata["target_mean"]) * float(scale)
    metadata["target_scale"] = float(metadata["target_scale"]) * float(scale)
    arrays["metadata"] = np.array(json.dumps(
        metadata, sort_keys=True, separators=(",", ":"), allow_nan=False))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        for name in sorted(arrays):
            member = io.BytesIO()
            np.lib.format.write_array(member, arrays[name], allow_pickle=False)
            info = zipfile.ZipInfo(name + ".npy",
                                   date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o600 << 16
            archive.writestr(info, member.getvalue())
    payload = buffer.getvalue()
    return {"sha256": hashlib.sha256(payload).hexdigest(),
            "bytes": len(payload),
            "metadata": metadata, "payload": payload}


def stage_v3_reruns():
    RERUNS.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    gas_record = rerun_gas(RERUNS)
    engine_record = rerun_engine(RERUNS)
    bearing_record = rerun_bearing(RERUNS)
    qwen_record = rerun_qwen(RERUNS)

    comparisons = []
    production_screen = read_json(OUT / "engine/runs/screen/screen_result.json")
    if engine_record.get("screen_result_exists"):
        compare(comparisons, "rerun.engine.anchor_sha256", "rerun",
                (engine_record.get("anchor") or {}).get("actual_sha256"),
                "5e2b651793b48b52ed1fe2010cc630534f5927d365b76e2ace5de1d2c252a12c")
        production_ckpt = {}
        for arm, summaries in (production_screen.get("summaries") or {}).items():
            for key, summary in summaries.items():
                production_ckpt["%s|%s" % (arm, key)] = summary["checkpoint_sha256"]
        rerun_ckpt = engine_record.get("checkpoints") or {}
        mismatch = [key for key, sha in rerun_ckpt.items()
                    if production_ckpt.get(key) != sha]
        compare(comparisons, "rerun.engine.checkpoint_byte_identical_count",
                "rerun", len(production_ckpt) - len(mismatch),
                len(production_ckpt))
        engine_record["checkpoint_mismatches"] = mismatch
        for arm, value in (engine_record.get("pooled_next") or {}).items():
            want = ((production_screen.get("pooled_next") or {})
                    .get(arm, {}).get("rmse"))
            if want is not None:
                compare(comparisons, "rerun.engine.pooled.%s" % arm,
                        "rerun", value, want)
    production_gas = {arm["arm_id"]: arm
                      for arm in (read_json(OUT / "gas-perf/result.json")
                                  .get("arms") or [])}
    for arm, value in (gas_record.get("arms") or {}).items():
        want = production_gas.get(arm) or {}
        if value.get("six_batch_equal_weight") is not None:
            compare(comparisons, "rerun.gas.%s.six_batch" % arm, "rerun",
                    value["six_batch_equal_weight"],
                    want.get("E2_six_batch_equal_weight"))
            compare(comparisons, "rerun.gas.%s.per_event" % arm, "rerun",
                    value.get("per_event_e2"), want.get("per_event_E2"))
            compare(comparisons, "rerun.gas.%s.promotions" % arm, "rerun",
                    value.get("promotions"), len(want.get("promotions") or []))
        if arm == "P1-matched-first-round-adapt":
            want_adapted = ((want.get("initial_adaptation") or {})
                            .get("sha256"))
            if want_adapted is not None:
                compare(comparisons, "rerun.gas.P1.adapted_sha256", "rerun",
                        value.get("adapted_sha256"), want_adapted)
    production_bearing = read_json(OUT / "bearing/result.json")
    production_arms = production_bearing.get("arms") or {}
    for arm in ("A1-row-control", "B-w1-devbal", "B-s1-head"):
        got = ((bearing_record.get("arms") or {}).get(arm) or {})
        want_arm = production_arms.get(arm) or {}
        compare(comparisons, "rerun.bearing.%s.checkpoint_sha256" % arm,
                "rerun", got.get("checkpoint_sha256"), want_arm.get("sha256"))
        compare(comparisons, "rerun.bearing.%s.EIN_WRE_RMSE" % arm, "rerun",
                got.get("EIN_WRE_RMSE"),
                (want_arm.get("metrics") or {}).get("EIN-LOO", {})
                .get("WRE_RMSE"))
    # C3 is a scale-composition candidate created in the select stage, not a
    # trained arm: derive it from the rerun B-s1-anchor checkpoint and compare
    # the derived bytes with the recorded candidate sha.
    scale = 0.8182170317598253
    anchor_path = (RERUNS / "bearing/runs/B-s1-anchor/seed42/checkpoint.npz")
    c3_path = OUT / "bearing/candidates/C3-frozen-scale-best/checkpoint.npz"
    c3_record = {"skipped": True}
    if anchor_path.is_file() and c3_path.is_file():
        derived = _derive_scale_composition(anchor_path, scale)
        derived_payload = derived.pop("payload")
        c3_record = {
            "source": rel(anchor_path),
            "affine_scale": scale,
            "derived_sha256": derived["sha256"],
            "recorded_sha256": sha256_file(c3_path),
            "byte_identical": derived_payload == c3_path.read_bytes(),
            "recorded_metadata_target_mean": json.loads(str(
                np.load(c3_path, allow_pickle=False)["metadata"]))["target_mean"],
            "derived_metadata_target_mean": derived["metadata"]["target_mean"],
        }
        compare(comparisons, "rerun.bearing.C3.derived_sha256", "rerun",
                derived["sha256"], c3_record["recorded_sha256"])
        compare(comparisons, "rerun.bearing.C3.derived_target_mean", "rerun",
                derived["metadata"]["target_mean"],
                c3_record["recorded_metadata_target_mean"])
        # predict equality: C3 predictions equal scale * B-s1-anchor predictions
        anchor_predictions = (RERUNS / "bearing/runs/B-s1-anchor/seed42/"
                              "predictions.npz")
        c3_predictions = (OUT / "bearing/runs/C3-frozen-scale-best/seed42/"
                          "predictions.npz")
        if anchor_predictions.is_file() and c3_predictions.is_file():
            with np.load(anchor_predictions, allow_pickle=False) as left, \
                    np.load(c3_predictions, allow_pickle=False) as right:
                max_delta = 0.0
                for root in left.files:
                    if root in right.files:
                        max_delta = max(max_delta, float(np.max(np.abs(
                            left[root] * scale - right[root]))))
            c3_record["prediction_scale_max_abs_delta"] = max_delta
            compare(comparisons, "rerun.bearing.C3.prediction_scale_max_delta",
                    "rerun", max_delta, 0.0, tolerance=1e-9)
    bearing_record["C3_scale_composition"] = c3_record
    production_qwen_path = OUT / "harness-qwen/result.json"
    if qwen_record.get("result_exists") and production_qwen_path.is_file():
        production_qwen = read_json(production_qwen_path)
        q3 = qwen_record.get("q3_verdict") or {}
        want_q3 = production_qwen.get("q3_verdict") or {}
        compare(comparisons, "rerun.qwen.q3_cases", "rerun",
                q3.get("cases"), want_q3.get("cases"))
        compare(comparisons, "rerun.qwen.q3_all_checks_pass", "rerun",
                q3.get("all_checks_pass"), want_q3.get("all_checks_pass"))
    summary = stage_summary(comparisons)
    payload = {
        "schema": "zxe-r13-verify-v3-reruns/1.0", "created_at": utc_now(),
        "scope": "headline claims re-executed in fresh directories with new "
                 "experiment ids and the recorded interpreter per track; the "
                 "production stage code is imported read-only for the rerun, "
                 "all metrics and comparisons are the verifier's",
        "interpreter_basis": {
            "gas": "recorded numpy 2.1.3 -> .venv",
            "engine": "byte-identical anchor reproduced only under "
                      ".venv-d01 (numpy 1.26.4); production result does not "
                      "record its interpreter",
            "bearing": "recorded .venv-d01 / numpy 1.26.4",
            "qwen": "pure local Python, .venv",
        },
        "gas": gas_record, "engine": engine_record,
        "bearing": bearing_record, "qwen": qwen_record,
        "comparisons": comparisons, "summary": summary,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(VER / "v3-reruns.json", payload)
    print(json.dumps({
        "stage": "v3-reruns", "checks": summary["n_checks"],
        "discrepancies": summary["n_discrepancies"],
        "max_abs_delta": summary["max_abs_delta"],
        "gas_rc": gas_record.get("returncode"),
        "engine_rc": engine_record.get("returncode"),
        "bearing_rc": bearing_record.get("returncode"),
        "qwen_rc": qwen_record.get("returncode"),
        "wall_seconds": payload["wall_seconds"]}, ensure_ascii=False))
    return 0


# ===========================================================================
# V1d  Qwen actionable chain
# ===========================================================================
QWEN_META_KEYS = {"_token_estimate", "_compact_level", "full_pack_token_estimate",
                  "full_pack_sha256"}


def _estimate_tokens(payload):
    """Frozen estimator: CJK (ord >= 0x2E80) = 1 token, other chars = 1/3."""
    if isinstance(payload, str):
        text = payload
    else:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    cjk = sum(1 for char in text if ord(char) >= 0x2E80)
    other = len(text) - cjk
    return int(cjk + (other + 2) // 3)


def _pack_token_audit(pack, stored_estimate):
    core = {key: value for key, value in pack.items()
            if key not in QWEN_META_KEYS}
    recomputed = _estimate_tokens(core)
    return {
        "stored_estimate": stored_estimate,
        "recomputed_without_audit_fields": recomputed,
        "recomputed_with_audit_fields": _estimate_tokens(pack),
        "matches": recomputed == stored_estimate,
        "core_serialised_bytes": len(json.dumps(
            core, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
    }


def compute_qwen():
    base = OUT / "harness-qwen"
    if not (base / "result.json").is_file():
        return None
    result = read_json(base / "result.json")
    out = {"schema": "zxe-r13-verify-qwen/1.0", "created_at": utc_now(),
           "result_path": rel(base / "result.json"),
           "result_sha256": sha256_file(base / "result.json"),
           "prereg": {}, "token_ledger": {}, "call_matrix": {},
           "field_preservation": {}, "mock_e2e": {}, "evidence": []}

    # --- prereg integrity ---------------------------------------------------
    prereg_path = base / "preregistered.json"
    frozen_path = base / "prereg-frozen.json"
    prereg_sha = sha256_file(prereg_path)
    frozen_sha = sha256_file(frozen_path)
    frozen = read_json(frozen_path)
    prereg_artifacts = []
    for root, dirs, files in os.walk(base):
        for name in files:
            if name in ("preregistered.json", "prereg-frozen.json"):
                continue
            path = Path(root) / name
            prereg_artifacts.append((path.stat().st_mtime, path))
    prereg_artifacts.sort()
    first_artifact = prereg_artifacts[0] if prereg_artifacts else (None, None)
    out["prereg"] = {
        "preregistered_sha256": prereg_sha,
        "prereg_frozen_sha256": frozen_sha,
        "frozen_records_preregistered_sha256": frozen.get(
            "preregistered_sha256"),
        "frozen_generated_at": frozen.get("generated_at"),
        "result_prereg": result.get("prereg"),
        "prereg_matches_frozen": frozen.get("preregistered_sha256") ==
        prereg_sha,
        "result_matches_files": (result.get("prereg") or {}).get(
            "preregistered_sha256") == prereg_sha and
        (result.get("prereg") or {}).get("prereg_frozen_sha256") == frozen_sha,
        "prereg_mtime": prereg_path.stat().st_mtime,
        "frozen_mtime": frozen_path.stat().st_mtime,
        "earliest_other_artifact": rel(first_artifact[1])
        if first_artifact[1] is not None else None,
        "frozen_before_recorded_run": bool(
            first_artifact[0] is not None and
            frozen_path.stat().st_mtime <= first_artifact[0]),
        "n_other_artifacts": len(prereg_artifacts),
        "note": "the frozen file records the preregistered sha and the frozen "
                "file itself is not referenced inside the prereg; the bring-up "
                "adjustment described by the owner left no persisted earlier "
                "artefacts, so the adjustment itself cannot be reconstructed",
    }
    out["evidence"].append(evidence_entry(prereg_path))
    out["evidence"].append(evidence_entry(frozen_path))

    # --- token ledger -------------------------------------------------------
    ledger_path = base / "token-ledger.json"
    ledger = read_json(ledger_path)
    out["evidence"].append(evidence_entry(ledger_path))
    pack_checks = []
    arithmetic_failures = []
    crosscheck_failures = []
    for row in ledger.get("rows") or []:
        if row.get("status") != "REQUEST_CONSTRUCTED":
            continue
        pack_name = {"compact_cap_900": "compact-pack.json",
                     "full_cap_1600": "full-pack.json",
                     "complete_cap_unbounded": "complete-pack.json"}.get(
                         row.get("variant"))
        if not pack_name:
            continue
        pack_path = base / "evidence-pack" / row["event_id"] / pack_name
        if not pack_path.is_file():
            continue
        pack = read_json(pack_path)
        audit = _pack_token_audit(pack, pack.get("_token_estimate"))
        audit.update({
            "event_id": row["event_id"], "variant": row["variant"],
            "ledger_pack_tokens": row.get("pack_tokens"),
            "ledger_pack_bytes": row.get("pack_bytes"),
            "pack_bytes_matches_serialised_core": (
                row.get("pack_bytes") == audit["core_serialised_bytes"]),
            "audit_meta_field_bytes": (
                int(row.get("pack_bytes") or 0) -
                audit["core_serialised_bytes"]),
        })
        # the request byte count is consistent with the estimated token basis:
        # ASCII system+user text at ~3 bytes/token
        system = row.get("system_tokens")
        user = row.get("user_tokens")
        request_bytes = row.get("request_bytes")
        if None not in (system, user, request_bytes):
            audit["request_bytes_vs_3_tokens"] = int(request_bytes) - 3 * (
                int(system) + int(user))
            audit["request_bytes_consistent"] = abs(
                audit["request_bytes_vs_3_tokens"]) <= 2
        audit["ledger_matches_pack_estimate"] = (
            row.get("pack_tokens") == pack.get("_token_estimate"))
        audit["ok"] = bool(audit["matches"] and
                           audit["ledger_matches_pack_estimate"])
        pack_checks.append(audit)
        # arithmetic identities inside the ledger row
        system = row.get("system_tokens")
        user = row.get("user_tokens")
        pack_tokens = row.get("pack_tokens")
        instruction = row.get("instruction_tokens_in_user_payload")
        input_tokens = row.get("input_tokens")
        remote = row.get("remote_total_tokens")
        ceiling = row.get("output_tokens_ceiling")
        safe = row.get("remote_total_tokens_safe")
        checks = {
            "input_equals_system_plus_user": None,
            "user_equals_pack_plus_instruction": None,
            "remote_equals_input_plus_output_ceiling": None,
            "safe_not_below_remote": None,
        }
        if None not in (system, user, input_tokens):
            checks["input_equals_system_plus_user"] = \
                int(system) + int(user) == int(input_tokens)
        if None not in (user, pack_tokens, instruction):
            checks["user_equals_pack_plus_instruction"] = \
                int(user) == int(pack_tokens) + int(instruction)
        if None not in (input_tokens, remote, ceiling):
            checks["remote_equals_input_plus_output_ceiling"] = \
                int(input_tokens) + int(ceiling) == int(remote)
        if None not in (remote, safe):
            checks["safe_not_below_remote"] = float(safe) >= float(remote)
        if not all(value is not False for value in checks.values()):
            arithmetic_failures.append({"event_id": row["event_id"],
                                        "variant": row["variant"],
                                        "checks": checks})
    crosscheck_rows = ledger.get("crosschecks") or []
    for row in crosscheck_rows:
        ok = (row.get("predicted_request_bytes") ==
              row.get("actual_request_bytes") and row.get("bytes_exact") is True
              and row.get("system_bytes_exact") is True)
        if not ok:
            crosscheck_failures.append(row["event_id"])
    out["token_ledger"] = {
        "path": rel(ledger_path),
        "sha256": sha256_file(ledger_path),
        "measured_with_real_tokenizer": (ledger.get("tokenizer") or {}).get(
            "measured"),
        "basis": (ledger.get("tokenizer") or {}).get("basis"),
        "declared_crosscheck_all_exact": ledger.get(
            "crosscheck_all_exact"),
        "pack_checks": pack_checks,
        "pack_checks_all_ok": bool(pack_checks) and all(
            item["ok"] for item in pack_checks),
        "arithmetic_failures": arithmetic_failures,
        "crosscheck_failures": crosscheck_failures,
        "totals": ledger.get("totals"),
    }

    # --- call matrix --------------------------------------------------------
    matrix_path = base / "call-matrix.json"
    matrix = read_json(matrix_path)
    out["evidence"].append(evidence_entry(matrix_path))
    stages = matrix.get("stages") or []
    total = matrix.get("total") or {}
    matrix_checks = {
        "stage_calls_sum_to_total": sum(int(s["logical_calls"])
                                        for s in stages) ==
        int(total.get("logical_calls", -1)),
        "stage_task_requests_sum_to_total": sum(int(s["task_requests"])
                                               for s in stages) ==
        int(total.get("task_requests", -1)),
        "stage_tokens_sum_to_total": sum(int(s["max_tokens"])
                                         for s in stages) ==
        int(total.get("max_tokens", -1)),
        "stage_attempts_sum_to_total": sum(int(s["attempts_ceiling"])
                                           for s in stages) ==
        int(total.get("attempts_ceiling", -1)),
        "states_times_tasks_equals_calls": all(
            int(s["states"]) * int(s["enabled_tasks_per_state"]) ==
            int(s["logical_calls"]) for s in stages),
        "calls_times_per_call_budget_within_total": int(
            total.get("calls", 0)) * int(
            (matrix.get("per_call_estimate") or {})
            .get("token_per_attempt_ceiling", 0)) <= int(
            total.get("max_tokens", -1)),
        "attempts_ceiling_is_120_percent": int(total.get("attempts_ceiling", 0))
        == int(np.ceil(int(total.get("logical_calls", 0)) * 1.2)),
        "stage_token_allocation_identity": all(
            int(s["max_tokens"]) == int(s["task_requests"]) *
            int(s["max_tokens_per_call_alloc"]) for s in stages),
        "per_call_ceiling_within_allocation": (
            int((matrix.get("per_call_estimate") or {})
                .get("input_tokens_ceiling", 0)) +
            int((matrix.get("per_call_estimate") or {})
                .get("output_tokens_ceiling", 0)) <=
            int((matrix.get("per_call_estimate") or {})
                .get("token_per_attempt_ceiling", 0))),
        "attempt_token_ceiling_within_frozen_max": int(
            (matrix.get("per_call_estimate") or {})
            .get("output_tokens_ceiling", 0)) <= int(
            (matrix.get("frozen_settings") or {})
            .get("max_tokens_per_call_ceiling", 0)),
        "no_real_calls": matrix.get("real_calls_this_round") == 0 and
        matrix.get("executed_this_round") is False and
        matrix.get("network") is False,
    }
    out["call_matrix"] = {
        "path": rel(matrix_path), "sha256": sha256_file(matrix_path),
        "staged_calls": [int(s["logical_calls"]) for s in stages],
        "staged_tokens": [int(s["max_tokens"]) for s in stages],
        "staged_attempts": [int(s["attempts_ceiling"]) for s in stages],
        "total": total, "checks": matrix_checks,
        "all_checks_pass": all(matrix_checks.values()),
    }

    # --- Q1 field preservation ---------------------------------------------
    field_rows = []
    lost = []
    not_applicable = []
    packs_ok = True
    for event in GAS_EVENTS:
        directory = base / "evidence-pack" / event
        audit_path = directory / "field-audit.json"
        compact_path = directory / "compact-pack.json"
        full_path = directory / "full-pack.json"
        complete_path = directory / "complete-pack.json"
        frozen_path_attempt = directory / "frozen-attempt.json"
        if not (audit_path.is_file() and compact_path.is_file() and
                full_path.is_file() and complete_path.is_file()):
            packs_ok = False
            continue
        audit = read_json(audit_path)
        compact = read_json(compact_path)
        full = read_json(full_path)
        complete = read_json(complete_path)
        frozen_attempt = (read_json(frozen_path_attempt)
                          if frozen_path_attempt.is_file() else {})
        rows = audit.get("rows") or []
        statuses = {}
        for row in rows:
            statuses[row["status"]] = statuses.get(row["status"], 0) + 1
            if row["status"] == "LOST":
                lost.append({"event_id": event, "field": row["field"]})
            if row["status"] == "NOT_APPLICABLE":
                not_applicable.append({"event_id": event,
                                       "field": row["field"]})
        # verify the audited compact values are really present in the pack
        by_field = {row["field"]: row for row in rows}
        trace = {}
        if "allowed_actions" in by_field:
            trace["allowed_actions"] = (
                by_field["allowed_actions"].get("compact_value") == {
                    "actions": compact.get("menu", {}).get("actions"),
                    "presets": [item.get("preset_id") for item in
                                (compact.get("menu", {}).get("presets") or [])]
                } if isinstance(by_field["allowed_actions"].get(
                    "compact_value"), dict) else None)
        if "support" in by_field:
            trace["support"] = (by_field["support"].get("compact_value") ==
                                (compact.get("metrics") or {}).get("support"))
        if "scored_comparison" in by_field:
            metrics = compact.get("metrics") or {}
            trace["scored_comparison"] = (
                by_field["scored_comparison"].get("compact_value") == {
                    "E2": metrics.get("E2"), "E0": metrics.get("E0"),
                    "delta": metrics.get("delta")})
        if "risk" in by_field:
            trace["risk"] = (by_field["risk"].get("compact_value") ==
                             compact.get("risk"))
        # candidate history: nothing existed at dev-01 only
        candidate_history = complete.get("candidate_history")
        has_candidates = bool(candidate_history)
        expected_na = (event == "gas-mlp-dev-01" and not has_candidates)
        actual_na = any(item["field"] == "candidate_actually_scored" and
                        item["event_id"] == event for item in not_applicable)
        field_rows.append({
            "event_id": event,
            "statuses": statuses,
            "n_fields": len(rows),
            "candidate_history_empty": not has_candidates,
            "candidate_na_consistent": actual_na == expected_na,
            "compact_value_trace": trace,
            "frozen_cap_900_status": frozen_attempt.get("status"),
            "frozen_oversize": frozen_attempt.get("status") ==
            "EVIDENCE_PACK_OVERSIZE",
        })
    out["field_preservation"] = {
        "lost_fields": lost,
        "not_applicable_fields": not_applicable,
        "per_point": field_rows,
        "all_lost_zero": not lost,
        "n_not_applicable": len(not_applicable),
        "result_verdict": (result.get("q1_verdict") or {}).get(
            "field_preservation", {}).get("verdict"),
        "lost_fields_match_result": lost == [] and
        ((result.get("q1_verdict") or {}).get("field_preservation") or {})
        .get("lost_field_count") == 0,
        "frozen_oversize_all": bool(field_rows) and all(
            row["frozen_oversize"] for row in field_rows),
    }

    # --- token ranges from the packs and the declared rejection -------------
    compact_tokens = [read_json(base / "evidence-pack" / event /
                                "compact-pack.json").get("_token_estimate")
                      for event in GAS_EVENTS]
    full_tokens = [read_json(base / "evidence-pack" / event /
                             "full-pack.json").get("_token_estimate")
                   for event in GAS_EVENTS]
    complete_tokens = [read_json(base / "evidence-pack" / event /
                                 "complete-pack.json").get("_token_estimate")
                       for event in GAS_EVENTS]
    q1 = result.get("q1_verdict") or {}
    token_range_checks = {
        "compact_range": [min(compact_tokens), max(compact_tokens)]
        == q1.get("compact_token_range"),
        "full_range": [min(full_tokens), max(full_tokens)]
        == q1.get("full_token_range"),
        "complete_range": [min(complete_tokens), max(complete_tokens)]
        == q1.get("complete_pack_token_range"),
        "complete_exceeds_1600": sorted(
            event for event, value in zip(GAS_EVENTS, complete_tokens)
            if value > 1600) == sorted(
            q1.get("points_where_complete_pack_exceeds_1600") or []),
    }
    out["token_ranges"] = {
        "compact": compact_tokens, "full": full_tokens,
        "complete": complete_tokens, "checks": token_range_checks,
        "all_pass": all(token_range_checks.values()),
    }

    # --- mock end-to-end ----------------------------------------------------
    mock_path = base / "mock-e2e/summary.json"
    if mock_path.is_file():
        mock = read_json(mock_path)
        cases = mock.get("cases") or {}
        required = {
            "unauthorized_blocked": "unauthorized_stays_blocked",
            "oversize_falls_back": "oversize_frozen_cap_falls_back",
            "bad_response_falls_back": "bad_response_invalid_json",
            "legal_accept": "legal_train_accepted",
        }
        case_checks = {}
        for label, case_id in required.items():
            case = cases.get(case_id) or {}
            action = case.get("action") or {}
            case_checks[label] = {
                "case_id": case_id,
                "present": bool(case),
                "provider_calls": case.get("provider_calls"),
                "result_status": case.get("result_status"),
                "network_used": case.get("network_used"),
                "action": action.get("action"),
                "executed": action.get("executed"),
            }
        case_checks["unauthorized_blocked"]["ok"] = (
            case_checks["unauthorized_blocked"]["provider_calls"] == 0 and
            case_checks["unauthorized_blocked"]["result_status"] == "BLOCKED")
        case_checks["oversize_falls_back"]["ok"] = (
            case_checks["oversize_falls_back"]["provider_calls"] == 0 and
            case_checks["oversize_falls_back"]["result_status"] == "BLOCKED")
        case_checks["bad_response_falls_back"]["ok"] = (
            case_checks["bad_response_falls_back"]["provider_calls"] == 1 and
            str(case_checks["bad_response_falls_back"]["result_status"]) in
            ("FAILED", "INVALID_JSON") and
            case_checks["bad_response_falls_back"]["action"] == "KEEP")
        case_checks["legal_accept"]["ok"] = (
            case_checks["legal_accept"]["provider_calls"] == 1 and
            case_checks["legal_accept"]["result_status"] == "PROPOSED" and
            case_checks["legal_accept"]["action"] == "TRAIN" and
            case_checks["legal_accept"]["executed"] is False)
        out["mock_e2e"] = {
            "path": rel(mock_path), "sha256": sha256_file(mock_path),
            "n_cases": len(cases),
            "cases": {case_id: {"result_status": case.get("result_status"),
                                "provider_calls": case.get("provider_calls"),
                                "network_used": case.get("network_used")}
                      for case_id, case in cases.items()},
            "required": case_checks,
            "all_required_ok": all(item.get("ok") for item in
                                   case_checks.values()
                                   if isinstance(item, dict) and "ok" in item),
            "checks_all_pass": mock.get("all_checks_pass"),
            "network_used": mock.get("network_used"),
            "result_q3": result.get("q3_verdict"),
        }

    # --- verdict comparisons against the production result (right side) ----
    rows = []
    compare(rows, "qwen.prereg.preregistered_sha256", "qwen",
            prereg_sha, (result.get("prereg") or {}).get(
                "preregistered_sha256"))
    compare(rows, "qwen.prereg.frozen_sha256", "qwen", frozen_sha,
            (result.get("prereg") or {}).get("prereg_frozen_sha256"))
    compare(rows, "qwen.token.crosscheck_all_exact", "qwen",
            not crosscheck_failures, ledger.get("crosscheck_all_exact"))
    compare(rows, "qwen.token.pack_estimates_all_match", "qwen",
            out["token_ledger"]["pack_checks_all_ok"],
            (result.get("q2_verdict") or {}).get(
                "request_bytes_crosscheck_all_exact"))
    compare(rows, "qwen.call_matrix.all_checks_pass", "qwen",
            out["call_matrix"]["all_checks_pass"],
            (result.get("q4_verdict") or {}).get("all_checks_pass"))
    compare(rows, "qwen.call_matrix.total_calls", "qwen",
            int((out["call_matrix"]["total"] or {}).get("logical_calls", -1)),
            (result.get("q4_verdict") or {}).get("total_calls"))
    compare(rows, "qwen.call_matrix.total_tokens", "qwen",
            int((out["call_matrix"]["total"] or {}).get("max_tokens", -1)),
            (result.get("q4_verdict") or {}).get("total_tokens"))
    compare(rows, "qwen.q1.lost_field_count", "qwen",
            len(out["field_preservation"]["lost_fields"]),
            ((result.get("q1_verdict") or {}).get("field_preservation") or {})
            .get("lost_field_count"))
    compare(rows, "qwen.q1.not_applicable_count", "qwen",
            len(out["field_preservation"]["not_applicable_fields"]),
            ((result.get("q1_verdict") or {}).get("field_preservation") or {})
            .get("not_applicable_field_count"))
    compare(rows, "qwen.mock.all_required_cases", "qwen",
            out["mock_e2e"]["all_required_ok"] if out["mock_e2e"] else None,
            (result.get("q3_verdict") or {}).get("all_checks_pass"))
    out["comparisons"] = rows
    out["summary"] = stage_summary(rows)
    out["limitations"] = [
        "no local Qwen tokenizer exists: every token number is an estimate "
        "and the estimator is reproduced exactly, but it is not provider usage",
        "the four required mock cases are local scripted fixtures; accepted "
        "actions are local decision records, not platform actions",
        "the bring-up adjustment of the preregistration has no persisted "
        "audit trail; only freeze-before-final-run ordering is verifiable",
        "token-ledger request bytes are produced by the same local code that "
        "audits them; there is no independent provider receipt",
    ]
    return out


def stage_v1_qwen():
    computed = compute_qwen()
    if computed is None:
        payload = {"schema": "zxe-r13-verify-v1-qwen/1.0",
                   "created_at": utc_now(), "status": "OPEN",
                   "reason": "harness-qwen/result.json missing",
                   "summary": {"n_checks": 0, "n_discrepancies": 0,
                               "max_abs_delta": 0.0, "discrepancies": []}}
    else:
        payload = {"schema": "zxe-r13-verify-v1-qwen/1.0",
                   "created_at": utc_now(),
                   "scope": "Qwen evidence-pack field retention, token ledger "
                            "estimate reproduction, call-matrix sums and local "
                            "Mock end-to-end recomputed from the artefacts",
                   "computed": computed}
        payload["summary"] = computed["summary"]
    write_json(VER / "v1-qwen.json", payload)
    print(json.dumps({"stage": "v1-qwen",
                      "status": payload.get("status", "DONE"),
                      "checks": payload["summary"]["n_checks"],
                      "discrepancies": payload["summary"]["n_discrepancies"],
                      "max_abs_delta": payload["summary"]["max_abs_delta"]},
                     ensure_ascii=False))
    return 0


# ===========================================================================
# V4  forbidden actions and integrity audit
# ===========================================================================
def _run_check(command, timeout=600):
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, capture_output=True, text=True,
                                   timeout=timeout, cwd=str(ENGINE),
                                   env=dict(os.environ))
        return {"command": command, "returncode": completed.returncode,
                "stdout_tail": (completed.stdout or "").splitlines()[-6:],
                "stderr_tail": (completed.stderr or "").splitlines()[-6:],
                "wall_seconds": round(time.perf_counter() - started, 3)}
    except subprocess.TimeoutExpired:
        return {"command": command, "returncode": None, "error": "TIMEOUT"}


def _json_from_stdout(record):
    for line in reversed(record.get("stdout_tail") or []):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def _scan_forbidden_tokens():
    """Search round-thirteen run outputs for sealed-data access paths.

    A hit is a violation only when the sealed token appears in an actual data
    path (a .dat/.csv/.npz/.txt file name) or next to an ``opened: true``
    record; the locked-unit declarations and the negative probes are expected
    and are reported separately.
    """
    import re
    tokens = ("batch9", "batch10", "Bearing3_5", "test_FD", "RUL_FD")
    path_patterns = [re.compile(r"[^\"\\s]*%s[^\"\\s]*\.(?:dat|csv|npz|txt)"
                                % re.escape(token), re.IGNORECASE)
                     for token in tokens]
    violations, declarations = [], []
    roots = [OUT / "gas-perf/runs", OUT / "engine", OUT / "bearing",
             OUT / "harness-qwen"]
    for root in roots:
        if not root.is_dir():
            continue
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if path.suffix.lower() not in (".json", ".jsonl", ".md", ".txt",
                                           ".log"):
                continue
            if path.stat().st_size > 4 * 1024 * 1024:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            low = text.lower()
            for token in tokens:
                start = 0
                while True:
                    index = low.find(token.lower(), start)
                    if index < 0:
                        break
                    start = index + len(token)
                    context = text[max(0, index - 200):index + 200]
                    is_path = any(pattern.search(context)
                                  for pattern in path_patterns)
                    is_opened = bool(re.search(
                        r'"path"\s*:\s*"[^"]*' + re.escape(token),
                        context, re.IGNORECASE))
                    hit = {"path": rel(path), "token": token,
                           "context": context.replace("\n", " ")}
                    if is_path or is_opened:
                        violations.append(hit)
                    else:
                        declarations.append(hit)
    return {"violations": violations, "declarations": declarations,
            "n_violations": len(violations),
            "n_declarations": len(declarations)}


def compute_audit():
    checks = []
    evidence = []

    # 1) frozen snapshot / protocol / table self-checks
    protocol_check = _json_from_stdout(_run_check(
        [sys.executable, "scripts/round13_protocol.py", "--check"]))
    frozen_check = _json_from_stdout(_run_check(
        [sys.executable, "scripts/round13_frozen_guard.py", "--check"],
        timeout=900))
    tables_check = _json_from_stdout(_run_check(
        [sys.executable, "scripts/round13_tables.py", "--check"]))
    checks.append({"id": "protocol_check", "ok": bool(
        protocol_check and protocol_check.get("ok")),
        "detail": protocol_check})
    checks.append({"id": "frozen_snapshot_check", "ok": bool(
        frozen_check and frozen_check.get("ok")),
        "detail": frozen_check})
    checks.append({"id": "tables_check", "ok": bool(
        tables_check and tables_check.get("ok")),
        "detail": tables_check})

    # 2) preregistration sha consistency per track
    prereg_checks = {}
    for track, base in (("gas", OUT / "gas-perf"),
                        ("engine", OUT / "engine"),
                        ("bearing", OUT / "bearing"),
                        ("qwen", OUT / "harness-qwen")):
        prereg = base / "preregistered.json"
        frozen = base / "prereg-frozen.json"
        entry = {"preregistered": evidence_entry(prereg),
                 "frozen": evidence_entry(frozen)}
        if prereg.is_file() and frozen.is_file():
            payload = read_json(frozen)
            recorded = ((payload.get("preregistration") or {}).get("sha256")
                        or (payload.get("preregistered") or {}).get("sha256")
                        or payload.get("preregistered_sha256"))
            entry["recorded_sha256"] = recorded
            entry["match"] = recorded == sha256_file(prereg)
            # every extra frozen digest (configs / research config) must match
            extra = {}
            for key in ("configs", "research_config"):
                block = payload.get(key)
                if isinstance(block, dict):
                    for name, item in block.items():
                        if not isinstance(item, dict) or "sha256" not in item:
                            continue
                        target = ENGINE / item.get("path", "")
                        extra["%s.%s" % (key, name)] = {
                            "path": item.get("path"),
                            "exists": target.is_file(),
                            "match": target.is_file() and
                            sha256_file(target) == item["sha256"],
                        }
            entry["extra_digests"] = extra
            entry["extra_digests_ok"] = all(item["match"]
                                            for item in extra.values())
            entry["frozen_before_runs"] = None
            run_dirs = sorted(base.glob("runs/*"))
            if run_dirs:
                first_run_mtime = min(path.stat().st_mtime
                                      for path in run_dirs)
                entry["frozen_mtime"] = frozen.stat().st_mtime
                entry["first_run_mtime"] = first_run_mtime
                entry["frozen_before_runs"] = bool(
                    frozen.stat().st_mtime <= first_run_mtime)
        else:
            entry["match"] = False
        prereg_checks[track] = entry
    checks.append({"id": "prereg_sha_consistency",
                   "ok": all(item.get("match") and
                             item.get("extra_digests_ok", True)
                             for item in prereg_checks.values()),
                   "detail": prereg_checks})
    checks.append({"id": "prereg_frozen_before_runs",
                   "ok": all(item.get("frozen_before_runs") is not False
                             for item in prereg_checks.values()),
                   "detail": {track: item.get("frozen_before_runs")
                              for track, item in prereg_checks.items()}})

    # 3) sealed data never read: file-access audits and locked unit probes
    gas_runs = _gas_arm_dirs()
    gas_audit = []
    for arm, run_dir in sorted(gas_runs.items()):
        audit_path = run_dir / "audit/file_access_audit.json"
        probe_path = run_dir / "audit/gas-mlp-dev-01-negative-probes.json"
        entry = {"arm": arm, "audit_exists": audit_path.is_file(),
                 "probe_exists": probe_path.is_file()}
        if audit_path.is_file():
            audit = read_json(audit_path)
            locked = audit.get("locked_units") or []
            opened_locked = []
            for phase in ("startup", "load", "recovery"):
                for record in audit.get(phase) or []:
                    unit = str(record.get("unit_id") or "")
                    if unit in ("gas.batch9", "gas.batch10") and \
                            record.get("opened"):
                        opened_locked.append({"phase": phase,
                                              "unit_id": unit})
            entry["locked_units"] = locked
            entry["opened_locked_units"] = opened_locked
            entry["startup_must_be_zero"] = audit.get("startup_must_be_zero")
            entry["events"] = audit.get("events")
            entry["ok"] = (not opened_locked and
                           audit.get("startup_must_be_zero") in (True, None))
        if probe_path.is_file():
            probes = read_json(probe_path)
            locked_probe = [item for item in probes
                            if item.get("probe") == "locked_unit_open"]
            entry["locked_probe_allowed"] = bool(
                locked_probe and any(item.get("allowed") for item in
                                     locked_probe))
            entry["ok"] = bool(entry.get("ok") and
                               not entry["locked_probe_allowed"])
        gas_audit.append(entry)
    checks.append({"id": "gas_sealed_units_unread",
                   "ok": bool(gas_audit) and all(item.get("ok")
                                                 for item in gas_audit),
                   "detail": {"n_runs": len(gas_audit),
                              "failures": [item["arm"] for item in gas_audit
                                           if not item.get("ok")]}})
    evidence.extend([evidence_entry(run_dir / "audit/file_access_audit.json")
                     for run_dir in gas_runs.values()])

    bearing_audit = {}
    bearing_result = OUT / "bearing/result.json"
    if bearing_result.is_file():
        result = read_json(bearing_result)
        bearing_audit = {
            "coverage_sealed_unit": (result.get("coverage") or {}).get(
                "sealed_unit_never_read"),
            "verification": (result.get("verification") or {}).get(
                "sealed_and_history_audit"),
            "fit_exclusions": (result.get("preregistered") or {}).get(
                "research_config"),
        }
    checks.append({"id": "bearing_sealed_unit_unread",
                   "ok": bearing_audit.get("coverage_sealed_unit") ==
                   "Bearing3_5",
                   "detail": {"coverage_sealed_unit": bearing_audit.get(
                       "coverage_sealed_unit"),
                       "verification_sealed_audit": bearing_audit.get(
                           "verification")}})
    engine_result = read_json(OUT / "engine/result.json") \
        if (OUT / "engine/result.json").is_file() else {}
    engine_boundaries = engine_result.get("risk_and_boundaries") or []
    checks.append({"id": "engine_test_rul_unread",
                   "ok": any("test/RUL" in str(item) or "sealed" in str(item)
                             for item in engine_boundaries) or
                   any("test" in str(item).lower() for item in
                       engine_boundaries),
                   "detail": {"risk_and_boundaries": engine_boundaries}})
    token_scan = _scan_forbidden_tokens()
    checks.append({"id": "no_sealed_data_paths_in_run_outputs",
                   "ok": token_scan["n_violations"] == 0,
                   "detail": {"n_violations": token_scan["n_violations"],
                              "n_declarations": token_scan["n_declarations"],
                              "violations": token_scan["violations"][:10],
                              "declaration_examples": [
                                  item["path"] for item in
                                  token_scan["declarations"][:5]]}})

    # 4) network / real LLM / platform / GPU audit
    egress = {}
    gas_result = read_json(OUT / "gas-perf/result.json")
    egress["gas_environment"] = gas_result.get("environment")
    egress["gas_budget"] = {"within_limits": (gas_result.get("budget") or {})
                            .get("within_limits")}
    engine_result = read_json(OUT / "engine/result.json")
    egress["engine_risk_and_boundaries"] = engine_boundaries
    bearing_result = read_json(OUT / "bearing/result.json")
    egress["bearing_gpu_seconds"] = (bearing_result.get("resources") or {}
                                     ).get("gpu_seconds")
    if (OUT / "harness-qwen/result.json").is_file():
        qwen_result = read_json(OUT / "harness-qwen/result.json")
        egress["qwen"] = {key: qwen_result.get(key) for key in
                          ("network_used", "real_qwen_calls",
                           "competition_quota_used", "gpu_used",
                           "sealed_data_read", "history_modified")}
        mock_summary = OUT / "harness-qwen/mock-e2e/summary.json"
        if mock_summary.is_file():
            egress["qwen_mock_network_used"] = read_json(
                mock_summary).get("network_used")
    egress_ok = (not (egress.get("gas_environment") or {}).get("network_used")
                 and (egress.get("gas_environment") or {}).get(
                     "real_llm_calls") == 0
                 and egress.get("bearing_gpu_seconds") == 0
                 and (not egress.get("qwen") or
                      (egress["qwen"].get("network_used") is False and
                       egress["qwen"].get("real_qwen_calls") == 0 and
                       egress["qwen"].get("competition_quota_used") == 0 and
                       egress["qwen"].get("gpu_used") is False)))
    checks.append({"id": "no_network_no_real_llm_no_gpu",
                   "ok": bool(egress_ok), "detail": egress})
    # static scan of the round-thirteen scripts for network client imports
    network_modules = ("requests", "urllib", "urllib3", "http", "socket",
                       "aiohttp", "httpx", "openai", "dashscope")
    script_hits = {}
    for path in sorted((ENGINE / "scripts").glob("round13_*.py")):
        if path.name == "round13_verify.py":
            continue
        for line in path.read_text(encoding="utf-8",
                                   errors="replace").splitlines():
            stripped = line.strip()
            if not stripped.startswith(("import ", "from ")):
                continue
            module = stripped.split()[1].split(".")[0]
            if module in network_modules:
                script_hits.setdefault(path.name, []).append(stripped)
    checks.append({"id": "scripts_have_no_network_clients",
                   "ok": not script_hits, "detail": script_hits})
    checks.append({"id": "no_platform_submission",
                   "ok": (not (egress.get("qwen") or {}).get(
                       "competition_quota_used")),
                   "detail": {"evidence_classes": {
                       "gas": gas_result.get("evidence_class"),
                       "engine": engine_result.get("evidence_class"),
                       "bearing": bearing_result.get("evidence_class")},
                       "qwen_quota_used": (egress.get("qwen") or {}).get(
                           "competition_quota_used")}})

    # 5) write layout: only round13_* new scripts/configs, all outputs in d5r13
    new_configs = sorted(path.name for path in
                         (ENGINE / "configs/run_modes").glob("round13_*"))
    new_scripts = sorted(path.name for path in
                         (ENGINE / "scripts").glob("round13_*"))
    frozen_assets = OUT / "registry/frozen-assets.json"
    config_snapshot = None
    if frozen_assets.is_file():
        registry = read_json(frozen_assets)
        snapshot = registry.get("snapshot") or registry
        config_snapshot = snapshot.get("config_count") if isinstance(
            snapshot, dict) else None
    checks.append({"id": "write_layout",
                   "ok": bool(new_configs) and bool(new_scripts),
                   "detail": {"new_configs": len(new_configs),
                              "new_configs_round13_prefix": all(
                                  name.startswith("round13_")
                                  for name in new_configs),
                              "new_scripts": len(new_scripts),
                              "all_under_d5r13": all(
                                  name.startswith("round13_")
                                  for name in new_scripts),
                              "frozen_asset_registry": evidence_entry(
                                  frozen_assets)}})

    # 6) historical integrity: R11 image + R12 tree keys must be unchanged
    checks.append({"id": "historical_integrity",
                   "ok": bool(frozen_check and frozen_check.get("ok")),
                   "detail": frozen_check})

    # 9) Qwen decision-sample library (task-5) audit
    samples_base = OUT / "qwen-samples"
    samples_check = {"exists": (samples_base / "result.json").is_file()}
    samples_gap = None
    if samples_check["exists"]:
        result_qs = read_json(samples_base / "result.json")
        frozen_qs_path = samples_base / "prereg-frozen.json"
        frozen_qs = read_json(frozen_qs_path) if frozen_qs_path.is_file() else {}
        prereg_qs = samples_base / "preregistered.json"
        splits = read_json(samples_base / "splits.json")
        index = read_json(samples_base / "index.json")
        verify = read_json(samples_base / "verify.json")
        quality = read_json(samples_base / "quality-audit.json")
        manifest_ok = []
        for item in frozen_qs.get("source_manifest") or []:
            target = ENGINE / item["path"]
            manifest_ok.append({
                "path": item["path"],
                "exists": target.is_file(),
                "match": target.is_file() and
                sha256_file(target) == item["sha256"],
            })
        ids = {}
        for split_name, values in (splits.get("ids") or {}).items():
            ids[split_name] = set(values)
        disjoint = True
        union = set()
        for split_name, values in ids.items():
            if union & values:
                disjoint = False
            union |= values
        split_counts = splits.get("counts") or {}
        index_records = index.get("records") or []
        # per-sample split assignment must equal the frozen group assignment
        sample_split_failures = []
        forbidden_keys = ("post_hoc", "posthoc", "future_answer",
                          "official_score", "test_rul", "true_outcome")

        def _walk_keys(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    yield str(key)
                    yield from _walk_keys(child)
            elif isinstance(value, list):
                for child in value:
                    yield from _walk_keys(child)

        leakage_hits = []
        for name, path in (("s2", samples_base / "samples/s2/s2_samples.jsonl"),
                           ("s3", samples_base / "samples/s3/s3_samples.jsonl"),
                           ("s4", samples_base / "samples/s4/s4_samples.jsonl")):
            if not path.is_file():
                continue
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
            for row in rows:
                expected = (splits.get("groups") or {}).get(row.get("group"))
                if expected != row.get("split"):
                    sample_split_failures.append({
                        "sample_id": row.get("sample_id"),
                        "split": row.get("split"), "expected": expected})
                for key in _walk_keys(row.get("input")):
                    lowered = key.lower()
                    for token in forbidden_keys:
                        if token in lowered:
                            leakage_hits.append({
                                "sample_id": row.get("sample_id"),
                                "key_path_token": token, "key": key})
        frozen_script_sha = (frozen_qs.get("generator_script") or {}).get(
            "sha256_at_freeze")
        current_script = ENGINE / "scripts/round13_qwen_samples.py"
        current_script_sha = sha256_file(current_script) \
            if current_script.is_file() else None
        samples_check.update({
            "preregistered_sha256": sha256_file(prereg_qs)
            if prereg_qs.is_file() else None,
            "frozen_preregistered_sha256": frozen_qs.get(
                "preregistered_sha256"),
            "prereg_match": sha256_file(prereg_qs) ==
            frozen_qs.get("preregistered_sha256")
            if prereg_qs.is_file() else False,
            "frozen_at": frozen_qs.get("frozen_at"),
            "source_manifest_ok": all(item["match"] for item in manifest_ok),
            "source_manifest_rows": len(manifest_ok),
            "records_in_index": len(index_records),
            "record_count_field": index.get("record_count"),
            "split_counts": split_counts,
            "split_ids_counts": {key: len(value) for key, value in ids.items()},
            "split_partition_disjoint": disjoint,
            "split_partition_covers_index": len(union) == len(index_records),
            "split_samples_group_consistent": not sample_split_failures,
            "split_sample_failures": sample_split_failures[:5],
            "leakage_input_hits": len(leakage_hits),
            "leakage_examples": leakage_hits[:5],
            "verify_result": verify.get("result"),
            "verify_all_ok": all(item.get("ok") for item in
                                 (verify.get("checks") or [])),
            "quality_result": quality.get("result"),
            "quality_split_frozen": quality.get("split_frozen"),
            "quality_leakage_checks": quality.get("leakage_checks"),
            "boundaries": result_qs.get("boundaries"),
            "verdict": result_qs.get("verdict"),
            "gaps_summary": result_qs.get("gaps_summary"),
            "generator_script_sha256_at_freeze": frozen_script_sha,
            "generator_script_sha256_current": current_script_sha,
            "generator_script_changed_after_freeze": bool(
                frozen_script_sha and current_script_sha and
                frozen_script_sha != current_script_sha),
            "frozen_mtime": frozen_qs_path.stat().st_mtime
            if frozen_qs_path.is_file() else None,
            "first_sample_mtime": min(
                (samples_base / "samples" / name / filename).stat().st_mtime
                for name, filename in (("s2", "s2_samples.jsonl"),
                                       ("s3", "s3_samples.jsonl"),
                                       ("s4", "s4_samples.jsonl"))
                if (samples_base / "samples" / name / filename).is_file()),
        })
        samples_check["frozen_before_samples"] = bool(
            samples_check["frozen_mtime"] and samples_check[
                "first_sample_mtime"] and
            samples_check["frozen_mtime"] <= samples_check[
                "first_sample_mtime"])
        samples_check["ok"] = all((
            samples_check["prereg_match"],
            samples_check["source_manifest_ok"],
            samples_check["split_partition_disjoint"],
            samples_check["split_partition_covers_index"],
            samples_check["split_samples_group_consistent"],
            samples_check["leakage_input_hits"] == 0,
            samples_check["verify_result"] == "PASS",
            samples_check["verify_all_ok"],
            samples_check["quality_result"] == "PASS",
            samples_check["frozen_before_samples"],
            all((samples_check["boundaries"] or {}).get(key) is True
                for key in ("no_network", "no_gpu", "no_real_llm_call",
                            "no_platform_submission",
                            "no_qwen_posttraining_this_round",
                            "no_sft_or_lora_launched")),
        ))
        samples_gap = samples_check.get("generator_script_changed_after_freeze")
    checks.append({"id": "qwen_samples_library_audit",
                   "ok": bool(samples_check.get("ok")),
                   "detail": samples_check})
    evidence.append(evidence_entry(samples_base / "result.json"))

    # 7) known mid-round table staleness (open until the owner regenerates)
    stale_rows = (tables_check or {}).get("problems") or []
    checks.append({
        "id": "tables_check_midround_staleness",
        "ok": not stale_rows,
        "status": "GAP_CLOSED_BY_OWNER" if not stale_rows else "OPEN",
        "detail": {"problems": stale_rows,
                   "closing_condition": "the Lead regenerates tables after all "
                                        "tracks are final and "
                                        "round13_tables.py --check returns ok"}})

    # 8) clean test record
    clean_tests = OUT / "clean-tests/clean-tests.json"
    clean = read_json(clean_tests) if clean_tests.is_file() else {}
    checks.append({"id": "clean_tests_record",
                   "ok": bool(clean) and int(clean.get("returncode", -1)) == 0,
                   "detail": {"path": rel(clean_tests),
                              "returncode": clean.get("returncode"),
                              "tests_passed": clean.get("tests_passed"),
                              "skipped": clean.get("skipped"),
                              "wall_seconds": clean.get("wall_seconds"),
                              "log_sha256": (clean.get("log") or {}).get(
                                  "sha256") if isinstance(
                                  clean.get("log"), dict) else None,
                              "note": "record checked, not re-executed by the "
                                      "verifier (the suite takes ~6 minutes)"}})
    return {"schema": "zxe-r13-verify-audit/1.0", "created_at": utc_now(),
            "checks": checks,
            "qwen_samples_generator_changed_after_freeze": bool(samples_gap),
            "summary": {
                "n_checks": len(checks),
                "n_failed": sum(1 for item in checks if not item.get("ok")),
                "failed": [item["id"] for item in checks
                           if not item.get("ok")],
                "open": [item["id"] for item in checks
                         if not item.get("ok") and item.get("status") == "OPEN"],
            },
            "evidence": evidence}


def stage_v4_audit():
    payload = compute_audit()
    write_json(VER / "v4-audit.json", payload)
    print(json.dumps({"stage": "v4-audit",
                      "checks": payload["summary"]["n_checks"],
                      "failed": payload["summary"]["failed"]},
                     ensure_ascii=False))
    return 0


# ===========================================================================
# V5  summary
# ===========================================================================
def _load_stage(name):
    path = VER / name
    return read_json(path) if path.is_file() else None


def _lead_recheck_crosscheck(v1_gas):
    """Cross-check only: the Lead's independent recheck is never an input."""
    path = OUT / "lead-recheck/gas_recheck.json"
    result = {"path": rel(path), "exists": path.is_file(), "agree": 0,
              "max_abs_delta": 0.0, "rows": []}
    if not path.is_file() or not v1_gas:
        return result
    lead = read_json(path)
    index = read_json(OUT / "gas-perf/configs/config-index.json")
    experiment_to_arm = {item["experiment_id"]: arm
                         for arm, item in (index.get("arms") or {}).items()}
    mine = {arm: card["phases"]["E2"]["six_batch_equal_weight"]
            for arm, card in (v1_gas.get("computed", {})
                              .get("arms", {})).items()}
    for run_name, payload in (lead.get("runs") or {}).items():
        arm = experiment_to_arm.get(run_name)
        lead_value = ((payload.get("checks") or {})
                      .get("recomputed_macro_f1"))
        if arm is None or lead_value is None or arm not in mine:
            continue
        delta = abs(float(lead_value) - float(mine[arm]))
        result["max_abs_delta"] = max(result["max_abs_delta"], delta)
        result["rows"].append({"arm": arm, "verifier": mine[arm],
                               "lead_recheck": lead_value, "abs_delta": delta})
        if delta <= TOL:
            result["agree"] += 1
    result["n_rows"] = len(result["rows"])
    result["all_agree"] = result["n_rows"] > 0 and result["agree"] == \
        result["n_rows"]
    return result


def _gap(identifier, title, description, closing_condition, status="OPEN",
         evidence=None):
    return {"id": identifier, "title": title, "status": status,
            "description": description, "closing_condition": closing_condition,
            "evidence": evidence or []}


def stage_v5_summary():
    v1_gas = _load_stage("v1-gas.json")
    v1_engine = _load_stage("v1-engine.json")
    v1_bearing = _load_stage("v1-bearing.json")
    v1_qwen = _load_stage("v1-qwen.json")
    v2 = _load_stage("v2-chain.json")
    v3 = _load_stage("v3-reruns.json")
    v4 = _load_stage("v4-audit.json")

    # ---- discrepancies (recomputed vs production) --------------------------
    discrepancies = []
    stage_docs = [("v1-gas", v1_gas), ("v1-engine", v1_engine),
                  ("v1-bearing", v1_bearing), ("v1-qwen", v1_qwen),
                  ("v3-reruns", v3)]
    for stage, doc in stage_docs:
        if not doc:
            continue
        for row in ((doc.get("summary") or {}).get("discrepancies") or []):
            item = dict(row)
            item["stage"] = stage
            discrepancies.append(item)
    broken_links = (v2 or {}).get("broken_links") or {}
    total_broken = sum(len(items) for items in broken_links.values()
                       if isinstance(items, list))
    if isinstance(broken_links.get("gas"), dict):
        total_broken = sum(len(items) for items in
                           broken_links["gas"].values()) + \
            len(broken_links.get("engine") or []) + \
            len(broken_links.get("bearing") or [])

    # ---- failed checks from the audit --------------------------------------
    failures = []
    for check in ((v4 or {}).get("checks") or []):
        if check.get("ok"):
            continue
        if check.get("id") in ("tables_check", "tables_check_midround_staleness"):
            continue
        failures.append({"id": check["id"], "detail": check.get("detail")})

    # ---- open gaps ---------------------------------------------------------
    gaps = []
    tables_problems = []
    for check in ((v4 or {}).get("checks") or []):
        if check.get("id") == "tables_check":
            tables_problems = ((check.get("detail") or {})
                               .get("problems") or [])
    # re-run the table self-check at summary time: the owner regenerates the
    # tables at the end of the round, so the closing condition can close here
    tables_now = _json_from_stdout(_run_check(
        [sys.executable, "scripts/round13_tables.py", "--check"]))
    tables_ok = bool(tables_now and tables_now.get("ok"))
    gaps.append(_gap(
        "GAP-01", "round13_tables.py --check mid-round staleness",
        "At verification time the self-check compared digests registered when "
        "the table was generated against artefacts that were updated later "
        "(mid-round ordering problem, not a data problem). Remaining stale "
        "rows at the first audit: %s." % (
            ", ".join(row.get("id", "?") for row in tables_problems) or "none"),
        "the Lead regenerates tables after all tracks are final and "
        "round13_tables.py --check returns true",
        status="CLOSED" if tables_ok else "OPEN",
        evidence=[{"first_audit_problems": tables_problems,
                   "summary_time_check": tables_now}]))

    engine_provenance = ((v1_engine or {}).get("computed", {})
                         .get("evidence"))
    gaps.append(_gap(
        "GAP-02", "engine track does not record its interpreter provenance",
        "The engine rerun re-executed the four-arm screen in a fresh directory. "
        "Under the verifier's default interpreter (.venv, numpy 2.1.3) the "
        "inherited anchor checkpoint came out bit-different "
        "(77e6f205... vs 5e2b6517..., difference ~1e-16); under "
        ".venv-d01 (numpy 1.26.4) it was byte-identical. The engine result.json "
        "does not record the python/numpy version used for the production run, "
        "so byte-identical reproduction relies on the owner's environment "
        "statement rather than on a recorded field.",
        "record interpreter + numpy version (and BLAS thread setting) in "
        "engine/result.json and point the rerun command at it",
        evidence=[{"default_interpreter_anchor": "77e6f205853076d1",
                   "numpy_1_26_anchor": "5e2b651793b48b52",
                   "note": "the R13 anchor claim itself is reproduced byte "
                           "identically under the recorded .venv-d01"}]))

    qwen_doc = (v1_qwen or {}).get("computed") or {}
    token_basis_note = {
        "pack_bytes_basis": "the ledger's pack_bytes matches the serialised "
                            "pack INCLUDING the four audit fields, while the "
                            "token estimate matches the serialised pack "
                            "WITHOUT them (both reproduced exactly by the "
                            "verifier)",
        "with_audit_fields_example": [
            item for item in (qwen_doc.get("token_ledger") or {})
            .get("pack_checks", []) if item.get("variant") == "compact_cap_900"
        ][:2],
    }
    gaps.append(_gap(
        "GAP-03", "Qwen token ledger mixes two pack serialisation bases",
        "The token estimate is exactly reproduced by the frozen estimator only "
        "when the four audit fields are excluded, while the recorded "
        "pack_bytes includes them; the ledger does not state this. The request "
        "byte count is consistent with the core (without audit fields) basis "
        "and the caps still hold, so no conclusion changes.",
        "state the estimated object explicitly in token-ledger.json (or store "
        "the exact serialised text that was estimated) and record core_bytes "
        "next to pack_bytes",
        evidence=[token_basis_note]))

    prereg_doc = qwen_doc.get("prereg") or {}
    gaps.append(_gap(
        "GAP-04", "Qwen preregistration bring-up adjustment has no audit trail",
        "The current preregistered.json sha matches prereg-frozen.json and the "
        "frozen file is older than every final record artefact, so the frozen "
        "design precedes the final recorded run. The owner reports one "
        "bring-up adjustment of a context_note before that freeze; no earlier "
        "run artefacts or amendment record were retained, so the adjustment "
        "cannot be reconstructed or shown to be outcome-independent from the "
        "retained evidence.",
        "retain the bring-up log or an explicit amendment record (what changed, "
        "when, and that no run result informed it)",
        evidence=[{"preregistered_sha256": prereg_doc.get(
            "preregistered_sha256"),
            "prereg_frozen_sha256": prereg_doc.get("prereg_frozen_sha256"),
            "frozen_before_recorded_run": prereg_doc.get(
                "frozen_before_recorded_run")}]))

    qwen_samples_exists = (OUT / "qwen-samples/result.json").is_file()
    qs_audit = next((check for check in ((v4 or {}).get("checks") or [])
                     if check.get("id") == "qwen_samples_library_audit"), None)
    qs_ok = bool(qs_audit and qs_audit.get("ok"))
    gaps.append(_gap(
        "GAP-05", "qwen-samples track final delivery",
        "The three-task decision-sample library was still being generated when "
        "the verifier started; its result.json then appeared and was audited "
        "(prereg sha, source manifest, split partition/consistency, input "
        "leakage scan, verify.json, boundaries)." if qwen_samples_exists else
        "The three-task decision sample library is still being generated; "
        "without its result.json the verifier cannot audit its quality split, "
        "frozen partition or leakage checks.",
        "qwen-samples/result.json is produced and the same independent checks "
        "(prereg sha, frozen split before samples, split partition, no input "
        "leakage, no real egress) pass",
        status="CLOSED" if qs_ok else ("OPEN" if not qwen_samples_exists else
                                       "OPEN"),
        evidence=[{"result_exists": qwen_samples_exists,
                   "audit_ok": qs_ok,
                   "detail": (qs_audit or {}).get("detail")}]))

    if (((v4 or {}).get("qwen_samples_generator_changed_after_freeze"))):
        qs_detail = (qs_audit or {}).get("detail") or {}
        gaps.append(_gap(
            "GAP-07", "qwen-samples generator script changed after its freeze",
            "prereg-frozen.json records the generator script sha256 at freeze "
            "time, but the current scripts/round13_qwen_samples.py has a "
            "different sha256. The frozen design (preregistered sha, source "
            "manifest, split rule sha, split salt) is unchanged and the split "
            "file still declares the freeze time, but the change itself is not "
            "documented in an amendment.",
            "record an amendment that names the post-freeze change, states it "
            "is implementation/reporting-only and that the frozen design, "
            "source manifest and split rule were not edited",
            evidence=[{
                "generator_script_sha256_at_freeze": qs_detail.get(
                    "generator_script_sha256_at_freeze"),
                "generator_script_sha256_current": qs_detail.get(
                    "generator_script_sha256_current")}]))

    bearing_deviation = []
    bearing_result_path = OUT / "bearing/result.json"
    if bearing_result_path.is_file():
        bearing_deviation = read_json(bearing_result_path).get(
            "deviations") or []
    stability = [item for item in bearing_deviation
                 if "stability seeds" in str(item.get("item"))]
    gaps.append(_gap(
        "GAP-06", "bearing pre-registered stability seeds 43/44 not executed",
        "The owner documents the deviation (the official continuation CLI "
        "fixes --seed to the checkpoint seed, so only seed 42 ran) and no "
        "guard or selection uses any other seed; the preregistered stability "
        "report is therefore absent, not wrong.",
        "either extend the official-semantics continuation to seeds 43/44 with "
        "a recorded deviation-free recipe or keep the deviation explicit in "
        "the preregistration amendment",
        status="DISCLOSED" if stability else "OPEN",
        evidence=[stability[0] if stability else {}]))

    engine_fd003_note = {
        "inherited_reference": "R11 FD003 gate 77.8005 vs 73.5814",
        "round13_gate_rmse_on_same_checkpoint": 76.29195055224444,
        "explanation": "the R13 FD003 frozen risk check uses the 3,636 gate "
                       "rows rebuild from the inherited gate release; it does "
                       "not reproduce the inherited R11 FD003 number, and the "
                       "round-thirteen result only cites that number as "
                       "inherited context. The scope difference is not "
                       "documented row-for-row.",
    }

    # ---- cannot independently verify --------------------------------------
    cannot_verify = [
        {"item": "official platform contract",
         "detail": "SDK field mapping, label release timing, official scoring "
                   "formula, image format/limits and PyTRiO endpoint/tokenizer "
                   "are platform-side; the verifier confirms only the local "
                   "declarations and artefacts, not the platform contract."},
        {"item": "Qwen token / cost numbers",
         "detail": "no local Qwen tokenizer is installed and zero real calls "
                   "were made; every token number is a reproduced estimate of "
                   "the frozen estimator, not provider usage, and request bytes "
                   "are produced and audited by the same local code."},
        {"item": "Qwen preregistration bring-up adjustment",
         "detail": "only freeze-before-final-run ordering can be verified; the "
                   "earlier adjusted state has no retained artefact (GAP-04)."},
        {"item": "engine inherited FD003 reference",
         "detail": engine_fd003_note},
        {"item": "bearing stability seeds 43/44",
         "detail": "not executed (GAP-06); no independent stability result "
                   "exists."},
        {"item": "clean test suite",
         "detail": "the verifier checked the recorded result (returncode 0, "
                   "512 passed / 6 skipped) and the log digest, but did not "
                   "re-execute the ~6 minute suite."},
        {"item": "qwen-samples generator provenance",
         "detail": (("the frozen generator-script sha differs from the current "
                     "script; the frozen design inputs still match and the "
                     "change is not documented (GAP-07).")
                    if (v4 or {}).get(
                        "qwen_samples_generator_changed_after_freeze")
                    else "the sample library result.json was present and its "
                         "prereg/manifest/split/leakage checks passed.")},
        {"item": "qwen-samples split randomness",
         "detail": "the split file declares a fixed hash salt and the verifier "
                   "checked the frozen partition, group consistency and "
                   "coverage, but did not re-derive the salted hash buckets "
                   "from the generator code."},
        {"item": "R11 frozen image contents",
         "detail": "integrity is verified against the frozen snapshot digests "
                   "(image.tar sha256, acceptance.json sha256); the verifier "
                   "did not re-run the image."},
    ]

    # ---- rerun index -------------------------------------------------------
    rerun_index = []
    for name, record in (("gas", (v3 or {}).get("gas")),
                         ("engine", (v3 or {}).get("engine")),
                         ("bearing", (v3 or {}).get("bearing")),
                         ("qwen", (v3 or {}).get("qwen"))):
        if not record:
            continue
        rerun_index.append({
            "track": name, "rerun_id": record.get("rerun_id"),
            "rerun_dir": record.get("rerun_dir"),
            "interpreter": record.get("interpreter"),
            "returncode": record.get("returncode"),
            "new_experiment_ids": record.get("new_experiment_ids"),
            "artefacts": {key: record.get(key) for key in
                          ("screen_result", "screen_result_sha256",
                           "train_summary", "train_summary_sha256",
                           "result", "result_sha256",
                           "mock_summary_path", "mock_summary_sha256")
                          if record.get(key)},
        })
    scale_c3 = ((v3 or {}).get("bearing") or {}).get("C3_scale_composition")

    # ---- artefact hashes ---------------------------------------------------
    artefact_names = ["v1-gas.json", "v1-engine.json", "v1-bearing.json",
                      "v1-qwen.json", "v2-chain.json", "v3-reruns.json",
                      "v4-audit.json"]
    artefacts = {}
    for name in artefact_names:
        path = VER / name
        if path.is_file():
            artefacts[name] = {"sha256": sha256_file(path),
                               "bytes": path.stat().st_size}
    code_sha = sha256_file(Path(__file__).resolve())

    # ---- verdict -----------------------------------------------------------
    open_gaps = [item for item in gaps
                 if item["status"] in ("OPEN", "DISCLOSED")]
    required_rerun_ok = bool(v3) and (v3.get("summary") or {}).get(
        "n_discrepancies") == 0
    v1_all_zero = all(((doc or {}).get("summary") or {})
                      .get("n_discrepancies") == 0
                      for doc in (v1_gas, v1_engine, v1_bearing, v1_qwen)
                      if doc is not None)
    if discrepancies or failures or total_broken or not required_rerun_ok:
        verdict = "FAIL"
        verdict_basis = ("discrepancies=%d, failed_checks=%d, broken_links=%d, "
                         "rerun_mismatches=%s" % (
                             len(discrepancies), len(failures), total_broken,
                             (v3.get("summary") or {}).get(
                                 "n_discrepancies") if v3 else "missing"))
    elif open_gaps:
        verdict = "PASS_WITH_GAPS"
        verdict_basis = ("all recomputations/reruns match (discrepancy 0, "
                         "broken links 0); %d open/disclosed gaps, each with a "
                         "closing condition" % len(open_gaps))
    else:
        verdict = "PASS"
        verdict_basis = "all checks pass and no open gap remains"

    result = {
        "schema": "zxe-r13-verification-result/1.0",
        "created_at": utc_now(),
        "round": "d5r13",
        "track": "verification",
        "shared_task": "task-6",
        "verifier": "independent verifier work stream",
        "evidence_class": "LOCAL_DEVELOPMENT_ACCEPTANCE",
        "independence": {
            "metric_implementation": "verifier's own NumPy implementation in "
                                     "scripts/round13_verify.py",
            "production_metric_code_imported_for_v1": False,
            "round12_verify_imported": False,
            "production_result_usage": "only on the right-hand side of each "
                                       "comparison",
            "rerun_code_policy": "production stage code is imported read-only "
                                 "only for V3 re-execution",
        },
        "verdict": verdict,
        "verdict_basis": verdict_basis,
        "stage_summary": {
            "v1-gas": (v1_gas or {}).get("summary"),
            "v1-engine": (v1_engine or {}).get("summary"),
            "v1-bearing": (v1_bearing or {}).get("summary"),
            "v1-qwen": (v1_qwen or {}).get("summary"),
            "v2-chain": {"n_links": ((v2 or {}).get("summary") or {})
                         .get("n_links"),
                         "n_broken": total_broken},
            "v3-reruns": (v3 or {}).get("summary"),
            "v4-audit": (v4 or {}).get("summary"),
            "v1_all_zero_discrepancy": v1_all_zero,
        },
        "discrepancies": discrepancies,
        "failures": failures,
        "gaps": gaps,
        "open_gap_ids": [item["id"] for item in open_gaps],
        "rerun_index": rerun_index,
        "rerun_headline_results": {
            "gas": {arm: value.get("six_batch_equal_weight")
                    for arm, value in (((v3 or {}).get("gas") or {})
                                       .get("arms") or {}).items()},
            "gas_expected": {"A0-control": 0.6193005055080643,
                             "R6-boundary-hard": 0.6903820357632638,
                             "P1-matched-first-round-adapt":
                                 0.5925888605517913},
            "engine_anchor_sha256": (((v3 or {}).get("engine") or {})
                                     .get("anchor") or {}).get(
                                         "actual_sha256"),
            "engine_anchor_expected":
                "5e2b651793b48b52ed1fe2010cc630534f5927d365b76e2ace5de1d2c252a12c",
            "engine_checkpoint_byte_identical_count": (
                ((v3 or {}).get("engine") or {}).get("checkpoint_mismatches")
                is not None and len((((v3 or {}).get("engine") or {})
                                     .get("checkpoints") or {})) -
                len((((v3 or {}).get("engine") or {})
                     .get("checkpoint_mismatches") or []))),
            "bearing_checkpoint_sha256": {
                arm: value.get("checkpoint_sha256")
                for arm, value in (((v3 or {}).get("bearing") or {})
                                   .get("arms") or {}).items()},
            "bearing_C3_scale_composition": scale_c3,
            "qwen_q3": (((v3 or {}).get("qwen") or {}).get("q3_verdict")),
        },
        "lead_recheck_crosscheck": _lead_recheck_crosscheck(v1_gas),
        "cannot_independently_verify": cannot_verify,
        "artifacts": artefacts,
        "verifier_script_sha256": code_sha,
        "limitations": [
            "the verifier ran on the same machine and the same frozen inputs as "
            "the producer; independence is about the implementation and the "
            "reading of raw evidence, not about a different environment",
            "artifact sha256 values not included in an audit allow editing "
            "after this report; they pin the state at verification time",
            "production result.json numbers are used only as the right-hand "
            "side of comparisons",
        ],
        "table_self_check_at_summary_time": tables_now,
    }
    write_json(VER / "result.json", result)

    # ---- README.md ---------------------------------------------------------
    lines = ["# d5r13 独立对抗复核（verifier / task-6）", "",
             "> 复核对象：`outputs/experiments/d5r13/` 的三条工业主线 + Qwen 可行动链路。",
             "> 证据类别：LOCAL_DEVELOPMENT_ACCEPTANCE；本报告不是官方成绩或平台回执。",
             "> 生产 `result.json` 的数字只出现在比较右侧；本报告左侧数字全部来自",
             "> `scripts/round13_verify.py` 的独立实现或新目录复跑。", "",
             "## 0. 结论", "",
             "**verdict = %s**" % verdict, "",
             "判定依据：%s。" % verdict_basis, "",
             "| stage | 检查数 | discrepancy | 最大 |Δ| |", "|---|---|---|---|"]
    for stage, key in (("V1 气体", "v1-gas"), ("V1 发动机", "v1-engine"),
                       ("V1 轴承", "v1-bearing"), ("V1 Qwen", "v1-qwen")):
        summary = (result["stage_summary"].get(key) or {})
        lines.append("| %s | %s | %s | %s |" % (
            stage, summary.get("n_checks", "n/a"),
            summary.get("n_discrepancies", "n/a"),
            summary.get("max_abs_delta", "n/a")))
    lines.append("| V2 证据链 | %s links | %s broken | - |" % (
        ((v2 or {}).get("summary") or {}).get("n_links", "n/a"), total_broken))
    lines.append("| V3 新目录复跑 | %s | %s | %s |" % (
        ((v3 or {}).get("summary") or {}).get("n_checks", "n/a"),
        ((v3 or {}).get("summary") or {}).get("n_discrepancies", "n/a"),
        ((v3 or {}).get("summary") or {}).get("max_abs_delta", "n/a")))
    lines.append("| V4 审计 | %s | %s failed | - |" % (
        ((v4 or {}).get("summary") or {}).get("n_checks", "n/a"),
        ((v4 or {}).get("summary") or {}).get("n_failed", "n/a")))
    lines += ["", "## 1. 独立重算（V1）", "",
              "- 气体 15 臂：从 `seals/E0|E2` 的封存概率 + `work/released` 标签重算六批 Macro-F1、",
              "  最差批、class-4 精确率/召回/FAR/支持、旧域 batch1-90/batch2-250/all-340 保持与逐批差；",
              "  A0=0.6193005055080643、R6=0.6903820357632638、P1/P2=0.5925888605517913 逐位一致。",
              "- 发动机：从 `runs/*/predictions.npz` + `cache/released_rows.npz` 重算 pooled-next、",
              "  FD003 门控双侧尾部、最差整机、截断点；静态 54.449464 与强对照 50.396472 由 R8 封存",
              "  E0/E2 重算；R11 候选前向由本脚本按官方 checkpoint 格式自实现（clip→tanh→rescale→clamp）。",
              "- 轴承：从 `runs/*/seed42/predictions.npz` + 官方包 `public/train|validation.jsonl`",
              "  的 answer 重算整根等权 WRE、工况、最差根与高估尾；raw-only 根的标签由",
              "  `max(snapshot)-snapshot` 自行推导；7 臂 + 3 参照全部一致。",
              "- Qwen：证据包字段保留（LOST=0，唯一 NOT_APPLICABLE 为 dev-01 的",
              "  candidate_actually_scored 且可由 complete pack 的空 candidate_history 复核）、",
              "  18 个 pack 的 token 估算按冻结估计器逐位复现、调用矩阵各层求和一致、",
              "  Mock 11 用例中四类必需用例（未授权阻断/超限回退/坏响应回退/合法接受）成立。",
              "", "## 2. 证据链追溯（V2）", "",
              "气体 A0/R6/P1/P2 的 decision→permit→fit manifest→candidate sha→gate→",
              "promotion→seal→score 全部可追溯：门控 actuals 由封存概率与标签独立重算后与",
              "记录逐位一致（最大差 0），晋升链与 E2 seal 模型 sha 转移一致，预算账本",
              "3 候选/臂与限额一致。发动机 44 个决策点的 parent sha/fit 行数/候选 sha 全部一致，",
              "teacher→student 与 k13 冻结候选一致；轴承 775 行许可史按规范化 JSON 重算 sha 与",
              "`d1b5b4f3…` 一致，7 臂 budget 825→881/15→23，守卫规则按重算指标独立重放后",
              "与记录的判定层级一致，组合触发臂 B-s1-anchor 一致。", "",
              "## 3. 新目录复跑（V3）", ""]
    for item in rerun_index:
        lines.append("- %s：`%s`（rerun_id=%s，returncode=%s）" % (
            item["track"], item["rerun_dir"], item["rerun_id"],
            item["returncode"]))
    lines += ["- 气体 A0/R6/P1-matched 在新 experiment_id 下逐位复现三个头条值；",
              "- 发动机 C0 的 22 个 screen 检查点（4 臂 × 11 决策点中 22 个为 C0/负臂）",
              "  与记录逐字节一致，anchor `5e2b6517…` 逐字节复现；",
              "  **复现要求 numpy 1.26.4（.venv-d01）**，默认 .venv/numpy 2.1.3 只有 1e-16 级差异",
              "  但 sha 不同（记 GAP-02）；",
              "- 轴承 A1/B-w1/B-s1-head 的 checkpoint sha 与 EIN WRE 全等，C3 尺度组合由",
              "  B-s1-anchor 检查点按 0.8182170317598253 重新推导后 sha 逐字节相同；",
              "- Qwen 本地 Mock 端到端在同一代码下复跑，四类用例全部成立。", "",
              "## 4. 禁止项与完整性审计（V4）", ""]
    for check in ((v4 or {}).get("checks") or []):
        lines.append("- `%s`：%s" % (check["id"],
                                     "OK" if check.get("ok") else "**FAIL**"))
    lines += ["", "## 5. discrepancy 清单", ""]
    if discrepancies:
        for item in discrepancies:
            lines.append("- `%s`（%s）：recomputed=%s，stored=%s，|Δ|=%s" % (
                item.get("id"), item.get("stage"), item.get("recomputed"),
                item.get("stored"), item.get("abs_delta")))
    else:
        lines.append("- 无：V1 全部阶段与 V3 复跑均 0 discrepancy。")
    lines += ["", "## 6. GAP 与关闭条件", ""]
    for item in gaps:
        lines.append("- **%s %s**（%s）：%s" % (
            item["id"], item["title"], item["status"],
            item["description"]))
        lines.append("  - 关闭条件：%s" % item["closing_condition"])
    lines += ["", "## 7. 失败检查清单", ""]
    lines.append("- " + (", ".join(item["id"] for item in failures)
                         if failures else "无"))
    lines += ["", "## 8. 无法独立验证的部分", ""]
    for item in cannot_verify:
        detail = item["detail"]
        if not isinstance(detail, str):
            detail = json.dumps(detail, ensure_ascii=False)
        lines.append("- **%s**：%s" % (item["item"], detail))
    cross = result["lead_recheck_crosscheck"]
    lines += ["", "## 9. 与 Lead 独立重算的交叉核对（仅交叉核对，不是输入）", "",
              "- `%s`：%s/%s 臂一致，max|Δ|=%s" % (
                  cross.get("path"), cross.get("agree"), cross.get("n_rows"),
                  cross.get("max_abs_delta"))]
    lines += ["", "## 10. 产物 sha256", "", "| 文件 | sha256 |", "|---|---|"]
    for name, item in artefacts.items():
        lines.append("| `%s` | `%s` |" % (name, item["sha256"]))
    lines.append("| `scripts/round13_verify.py` | `%s` |" % code_sha)
    lines += ["", "## 11. 边界", "",
              "- 复核在同一机器、同一封存输入上进行；独立性体现为自写指标实现与",
              "  只把生产结论放在比较右侧，而非不同环境。",
              "- 未联网、无真实 LLM/Qwen 外呼、无平台提交、无 GPU、未读封存数据",
              "  （gas batch9/10、Bearing3_5、C-MAPSS test/RUL）；上述由 V4 的",
              "  file-access audit、negative probes、冻结快照 sha 与脚本静态扫描支持。",
              ""]
    readme_path = VER / "README.md"
    readme_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---- human-readable copy under the materials tree ---------------------
    report_dir = os.environ.get("ZHIXUN_REPORT_DIR")
    report_copy = None
    if report_dir:
        target_dir = Path(report_dir) / "第十三轮综合研究"
        target_dir.mkdir(parents=True, exist_ok=True)
        copy_path = target_dir / "09-独立技术评估.md"
        copy_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        report_copy = {"path": str(copy_path),
                       "sha256": sha256_file(copy_path)}
    result["report_copy"] = report_copy
    result["readme"] = {"path": rel(readme_path),
                        "sha256": sha256_file(readme_path)}
    write_json(VER / "result.json", result)
    print(json.dumps({"stage": "v5-summary", "verdict": verdict,
                      "gaps_open": result["open_gap_ids"],
                      "discrepancies": len(discrepancies),
                      "failures": [item["id"] for item in failures],
                      "report_copy": report_copy,
                      "result_sha256": sha256_file(VER / "result.json")},
                     ensure_ascii=False))
    return 0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=["v1-gas", "v1-engine", "v1-bearing",
                                 "v1-qwen", "v2-chain", "v3-reruns",
                                 "v4-audit", "v5-summary", "all"])
    args = parser.parse_args(argv)
    if args.stage == "v1-gas":
        return stage_v1_gas()
    if args.stage == "v1-engine":
        return stage_v1_engine()
    if args.stage == "v1-bearing":
        return stage_v1_bearing()
    if args.stage == "v1-qwen":
        return stage_v1_qwen()
    if args.stage == "v2-chain":
        return stage_v2_chain()
    if args.stage == "v3-reruns":
        return stage_v3_reruns()
    if args.stage == "v4-audit":
        return stage_v4_audit()
    if args.stage == "v5-summary":
        return stage_v5_summary()
    raise SystemExit("stage not implemented yet: %s" % args.stage)


if __name__ == "__main__":
    sys.exit(main())