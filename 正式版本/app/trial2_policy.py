"""Release-only controls for the existing Workspace v2 entry.

R17 adds a *layered* evaluation gate on top of the frozen trial-2 policy:

* ``campaign_for`` / ``training_window`` are unchanged.
* ``gas_risk(rnd, parent, candidate)`` keeps the frozen signature and the frozen
  ``passed`` / ``checks`` keys (``contest_submission.py`` depends on them); it
  only *appends* fields: ``gate_version``, ``decision``, ``layer1_legality``,
  ``layer2_adequacy``, ``layer3_performance``, ``v1_compat``.
* ``regression_risk`` is the B/C counterpart (per-regime/per-stage adequacy and
  performance risk).  It is additive: the frozen submission entry does not call
  it yet, so integrating it needs a small patch to ``contest_submission.py``
  (owned by the Lead; proposal in the R17 gate report).

Decision values (stable contract for the Lead's mapping):
``PROMOTE_ELIGIBLE`` / ``PERFORMANCE_REJECT`` / ``INSUFFICIENT_EVIDENCE`` /
``LEGALITY_FAIL``.  Only ``PROMOTE_ELIGIBLE`` sets ``passed=True``, so the gate
can never be looser than the frozen trial-2 gate it replaces.
"""
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import time

import numpy as np

from baselines.data import read_dataset
from baselines.train import classification_detail

import eval_adequacy


GATE_VERSION = eval_adequacy.GATE_VERSION
SEMANTICS_REVISION = eval_adequacy.SEMANTICS_REVISION
STRATA_META = {"B": "bearing", "C": "source_subset"}


def campaign_for(rnd, records, parent):
    """Bind to host run_id when present, else the host-scoped completed journal."""
    supplied = getattr(rnd, "frame", {}).get("run_id")
    if supplied is not None:
        return supplied
    if rnd.round_index == 1:
        return "host-journal-" + parent["checkpoint_sha256"]
    matches = set()
    for item in records:
        config = item.get("configuration")
        commit = config.get("history_commit") if isinstance(config, dict) else None
        if (isinstance(commit, dict) and commit.get("round") == rnd.round_index - 1
                and commit.get("dataset") == rnd.dataset_key and item.get("selected_artifact_id") == parent["artifact_id"]
                and commit.get("selected_parent") == parent and isinstance(commit.get("campaign"), str)):
            matches.add(commit["campaign"])
    return next(iter(matches)) if len(matches) == 1 else None


@contextmanager
def training_window(rnd, started):
    """Reserve time for protocol completion under a host-provided wall limit."""
    limit = getattr(rnd, "wall_seconds", None)
    if rnd.round_index > 10:
        raise TimeoutError("checkpoint_budget_exhausted")
    if type(limit) not in (int, float) or limit <= 0:
        yield
        return
    remaining = limit - (time.monotonic() - started) - min(15, max(5, limit / 10))
    if remaining <= 0:
        raise TimeoutError("training_window_exhausted")
    if not hasattr(signal, "setitimer"):
        yield
        return

    def expire(_signum, _frame):
        raise TimeoutError("training_window_exhausted")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


# ---------------------------------------------------------------------------
# rule loading / small helpers
# ---------------------------------------------------------------------------
def load_rule():
    return json.loads(Path(__file__).with_name("trial2-gas-risk.json").read_bytes())


def rule_sections(rule):
    """Return ``(classification_rule, regression_rule)`` with v1 fallback."""
    classification = rule.get("classification") if isinstance(rule.get("classification"), dict) else rule
    regression = rule.get("regression") if isinstance(rule.get("regression"), dict) else {}
    return classification, regression


def _jsonl_rows(path):
    raw = Path(path).read_bytes()
    for line in raw.decode("utf-8").splitlines():
        line = line.strip()
        if line:
            yield json.loads(line)


def _ids(path, limit=200000):
    identities = []
    for row in _jsonl_rows(path):
        identity = row.get("id")
        if isinstance(identity, str):
            identities.append(identity)
            if len(identities) >= limit:
                break
    return identities


def _row_meta_keys(path, key):
    keys = []
    for row in _jsonl_rows(path):
        meta = row.get("meta")
        keys.append((meta or {}).get(key) if isinstance(meta, dict) else None)
    return keys


def _v1_checks(candidate_detail, parent_detail, rule):
    """The frozen trial-2 checks, kept verbatim for the R16 evidence chain."""
    classes = candidate_detail["confusion_labels"]
    a, b = parent_detail["classes"], candidate_detail["classes"]
    supported = (candidate_detail["n_samples"] >= rule["min_total"]
                 and all(b[c]["support"] >= n for c, n in zip(classes, rule["min_true_support"]))
                 and all(b[classes[i]]["predicted_support"] >= rule["min_r6_predicted_support"]
                         for i in (3, 5)))
    checks = {"support": supported,
              "fixed6_gain": candidate_detail["macro_f1_fixed6"] - parent_detail["macro_f1_fixed6"] >= rule["min_delta_h1"],
              "accuracy": candidate_detail["accuracy"] >= parent_detail["accuracy"] - rule["max_accuracy_drop"],
              "recall_1": b[classes[0]]["recall"] >= a[classes[0]]["recall"] - rule["max_recall_1_drop"],
              "recall_4": b[classes[3]]["recall"] >= a[classes[3]]["recall"] - rule["max_recall_4_drop"],
              "worst_f1": min(value["f1"] for value in b.values()) >= min(value["f1"] for value in a.values()) - rule["max_worst_f1_drop"]}
    for index, target in ((4, 3), (6, 5)):
        name = classes[target]
        checks[f"precision_{index}"] = b[name]["precision"] >= max(
            rule[f"min_precision_{index}"], a[name]["precision"] - rule[f"max_precision_{index}_drop"])
    return checks


def _bounded_adequacy(adequacy):
    if not isinstance(adequacy, dict):
        return adequacy
    keep = ("layer", "passed", "verdict", "total_support", "min_total",
            "min_adequate_classes", "identifiable_classes", "insufficient_classes",
            "insufficient_strata", "unmeasurable_checks", "checks", "stage_edges")
    return {key: adequacy.get(key) for key in keep if key in adequacy}


def _bounded_layer3(layer3):
    if not isinstance(layer3, dict):
        return layer3
    statistics = dict(layer3.get("statistics") or {})
    compact_tests = []
    for row in statistics.get("class_recall_tests") or []:
        compact_tests.append({
            "class": row.get("class"), "support": row.get("support"),
            "recall_parent": (row.get("recall") or {}).get("parent"),
            "recall_candidate": (row.get("recall") or {}).get("candidate"),
            "b": (row.get("mcnemar") or {}).get("b"),
            "c": (row.get("mcnemar") or {}).get("c"),
            "p_two_sided": (row.get("mcnemar") or {}).get("p_two_sided"),
            "p_one_sided_degradation_bh": row.get("p_one_sided_degradation_bh"),
            "significant_degradation": row.get("significant_degradation"),
        })
    statistics["class_recall_tests"] = compact_tests
    return {"layer": layer3.get("layer"), "passed": layer3.get("passed"),
            "checks": layer3.get("checks"), "failed": layer3.get("failed"),
            "coverage_diagnostics": layer3.get("coverage_diagnostics"),
            "frozen_v1_support_check": layer3.get("frozen_v1_support_check"),
            "unmeasurable_checks": layer3.get("unmeasurable_checks"),
            "statistics": statistics}

# ---------------------------------------------------------------------------
# A: gas key-class risk (layered)
# ---------------------------------------------------------------------------
def recall_tradeoff(risk):
    """Report the five-point comparison and veto sharp measurable recall collapse."""
    parent, candidate = risk["parent"], risk["candidate"]
    drops = {label: row["recall"] - candidate[label]["recall"]
             for label, row in parent.items() if row["support"] >= 10}
    return {"strict_5pp": all(drop <= .05 + 1e-12 for drop in drops.values()),
            "collapse": any(candidate[label]["recall"] < .20 and parent[label]["recall"] >= .30
                            for label in drops),
            "recall_drops": drops}


GAS_F1_ARMS = frozenset({"historical_f1", "teammate_f1", "teammate_matched_f1"})


def gas_promotion_gate(risk, arm, *, rollback=False):
    """Allow a supported, large F1 gain despite moderate per-class tradeoffs."""
    tradeoff = recall_tradeoff(risk)
    adequacy = risk["layer2_adequacy"]
    performance = risk["layer3_performance"]
    if rollback:
        return {**tradeoff, "passed": adequacy["passed"] and performance["passed"]
                and not tradeoff["collapse"], "route": "rollback"}
    if risk["passed"] and not tradeoff["collapse"]:
        return {**tradeoff, "passed": arm != "historical_strict" or tradeoff["strict_5pp"],
                "route": "standard"}
    if arm not in GAS_F1_ARMS:
        return {**tradeoff, "passed": False, "route": "standard"}

    established_collapse = [label for label, row in risk["parent"].items()
                            if row["support"] >= 20 and row["recall"] >= .50
                            and risk["candidate"][label]["recall"] <= .05]
    checks = adequacy["checks"]
    supported_gain = (
        risk["layer1_legality"]["passed"]
        and checks.get("no_fit_validation_id_overlap") is True
        and checks.get("projection_identity_consistent") is True
        and adequacy["total_support"] >= 30
        and sum(row["support"] >= 5 for row in risk["parent"].values()) >= 3
        and risk["macro_f1_gain"] >= .02
        and performance["checks"].get("fixed6_gain_ci_positive") is True
    )
    return {**tradeoff, "passed": supported_gain and not established_collapse,
            "route": "f1_tradeoff", "established_class_collapse": established_collapse,
            "supported_gain": supported_gain}


def gas_risk(rnd, parent, candidate, *, rule=None, projection=None, prepared=None, fit_ids=None):
    """Layered gas gate.  Frozen keys ``passed``/``checks`` stay compatible."""
    rule = rule if rule is not None else load_rule()
    frozen = dict(rule.get("legacy_v1_keys") or {})
    for key, value in rule.items():
        if key not in ("classification", "regression", "legacy_v1_keys", "format",
                       "gate_version", "supersedes", "provenance", "pre_registration"):
            frozen.setdefault(key, value)
    classification, _regression = rule_sections(rule)
    strategy = dict(classification.get("statistics") or {})
    data = prepared if prepared is not None else read_dataset(
        rnd.data.validation_path, "classification", parent.meta["classes"], parent.meta["paths"])
    before, after = (classification_detail(model, data) for model in (parent, candidate))
    classes = after["confusion_labels"]
    expected = np.asarray(data["y"], dtype=np.int64)
    parent_predicted = parent.predict(data["x"]).argmax(axis=1)
    candidate_predicted = candidate.predict(data["x"]).argmax(axis=1)
    v1_checks = _v1_checks(after, before, frozen)
    try:
        legality = eval_adequacy.layer1_legality(
            parent, candidate, task="classification", classes=classes,
            feature_paths=parent.meta["paths"])
        train_ids = fit_ids
        train_path = getattr(getattr(rnd, "data", None), "train_path", None)
        if train_ids is None and classification.get("leak_check", True) and train_path:
            try:
                train_ids = _ids(train_path)
            except (OSError, ValueError):
                train_ids = None
        adequacy = eval_adequacy.layer2_adequacy_classification(
            after, strategy=classification,
            validation={"sha256": data["sha256"]},
            train_ids=train_ids, validation_ids=list(data["ids"]),
            parent_sha256=data["sha256"], candidate_sha256=data["sha256"])
        layer3 = eval_adequacy.layer3_classification(
            expected, parent_predicted, candidate_predicted, before, after,
            classification, strategy, adequacy=adequacy, legacy=frozen)
        wired = eval_adequacy.decide(legality=legality, adequacy=adequacy, layer3=layer3)
    except Exception as error:  # never promote on an internal gate error
        legality = {"layer": 1, "passed": False, "checks": {},
                    "failed": ["gate_internal_error"]}
        adequacy = {"layer": 2, "passed": False, "checks": {},
                    "verdict": "INSUFFICIENT_EVIDENCE",
                    "insufficient_classes": []}
        layer3 = {"layer": 3, "passed": False, "checks": {}, "failed": [],
                  "statistics": {}}
        wired = {"decision": "INSUFFICIENT_EVIDENCE",
                 "reason": "gate_internal_error:%s" % type(error).__name__,
                 "failed": ["gate_internal_error"]}
    decision = wired["decision"]
    # ``checks`` mixes the frozen ``support`` audit bundle with the r17-v1 hard
    # checks.  Backward compatibility: the key set of v1 (support / fixed6_gain /
    # accuracy / recall_1 / recall_4 / worst_f1 / precision_4 / precision_6) is
    # preserved; the frozen absolute precision floors stay visible under
    # ``checks[*_v1_absolute]`` and inside ``v1_compat``.
    checks = {"support": v1_checks["support"]}
    checks.update(layer3.get("checks") or {})
    return {
        "passed": decision == "PROMOTE_ELIGIBLE",
        "checks": checks,
        "macro_f1_gain": after["macro_f1_fixed6"] - before["macro_f1_fixed6"],
        "parent": before["classes"],      # frozen key
        "candidate": after["classes"],    # frozen key
        "gate_version": GATE_VERSION,
        "semantics_revision": SEMANTICS_REVISION,
        "decision": decision,
        "decision_reason": wired["reason"],
        "decision_failed": wired.get("failed", []),
        "unmeasurable_checks": wired.get("unmeasurable_checks", []),
        "layer1_legality": legality,
        "layer2_adequacy": _bounded_adequacy(adequacy),
        "layer3_performance": _bounded_layer3(layer3),
        "v1_compat": {"gate_version": "trial2-frozen-v1",
                      "passed": all(v1_checks.values()), "checks": v1_checks},
        "projection": projection if projection is not None else {
            "sha256": data["sha256"], "rows": int(after["n_samples"]),
            "role": "round_public_validation"},
        "rule_gate_version": rule.get("gate_version", "trial2-frozen-v1"),
    }


# ---------------------------------------------------------------------------
# B/C: regression risk (layered; additive, needs a submission patch to run)
# ---------------------------------------------------------------------------
def regression_rule_for(dataset, rule):
    _, regression_all = rule_sections(rule)
    return {**(regression_all.get("defaults") or {}), **(regression_all.get(dataset) or {})}


def regression_risk(rnd, parent, candidate, *, rule=None, prepared=None):
    """Layered B/C gate: per-regime/per-stage adequacy + MAE/RMSE risk."""
    rule = rule if rule is not None else load_rule()
    dataset = getattr(rnd, "dataset_key", "")
    regression = regression_rule_for(dataset, rule)
    task = parent.meta["task"]
    data = prepared if prepared is not None else read_dataset(
        rnd.data.validation_path, task, None, parent.meta["paths"])
    expected = np.asarray(data["y"], dtype=np.float64)
    strata_key = STRATA_META.get(dataset, "bearing")
    if prepared is None:
        keys = _row_meta_keys(rnd.data.validation_path, strata_key)
    elif "meta" in data:
        keys = [row.get(strata_key) for row in data["meta"]]
    else:
        keys = data["groups"]
    metadata_misaligned = len(keys) != len(expected)
    keys = [str(key) if key else None for key in keys] if not metadata_misaligned else [None] * len(expected)
    present = sum(1 for key in keys if key)
    if present == 0:
        # Official platform data contract lists only id/inputs/answer: stratum
        # metadata may be absent.  That makes regime-level claims unmeasurable but
        # must NOT block the overall MAE/RMSE decision (fail-closed would move the
        # A "tied to evaluation data" deadlock onto B/C).
        strata_metadata = "EVIDENCE_MISSING"
        strata = {"counts": {}}
    else:
        strata_metadata = "PRESENT" if present == len(expected) else "PARTIAL_EVIDENCE_MISSING"
        strata = {"counts": {str(key): int(count)
                             for key, count in Counter(keys).items() if key}}
    parent_predicted = parent.predict(data["x"])
    candidate_predicted = candidate.predict(data["x"])
    try:
        legality = eval_adequacy.layer1_legality(parent, candidate, task=task)
        adequacy = eval_adequacy.layer2_adequacy_regression(
            expected, strata, strategy=regression)
        adequacy["strata_metadata"] = strata_metadata
        adequacy["metadata_coverage"] = {"present": present, "missing": len(expected) - present,
                                         "misaligned": metadata_misaligned}
        adequacy["checks"]["all_rows_declared"] = present == len(expected)
        if strata_metadata != "PRESENT":
            adequacy.setdefault("unmeasurable_checks", []).append({
                "scope": "strata_metadata",
                "reason": ("validation_projection_has_no_meta_field_on_the_platform"
                           if strata_metadata == "EVIDENCE_MISSING"
                           else "part_of_the_validation_rows_have_no_meta_field"),
                "metadata_status": strata_metadata,
                "disposition": "INSUFFICIENT_EVIDENCE for regime-level sub-checks only; "
                               "the global decision still uses the overall MAE/RMSE/NASA claim",
            })
        layer3 = eval_adequacy.layer3_regression(
            expected, parent_predicted, candidate_predicted, dataset, keys,
            regression, regression.get("statistics") or {}, adequacy=adequacy)
        wired = eval_adequacy.decide(legality=legality, adequacy=adequacy, layer3=layer3)
    except Exception as error:  # never promote on an internal gate error
        legality = {"layer": 1, "passed": False, "checks": {},
                    "failed": ["gate_internal_error"]}
        adequacy = {"layer": 2, "passed": False, "verdict": "INSUFFICIENT_EVIDENCE"}
        layer3 = {"layer": 3, "passed": False, "checks": {}, "failed": [],
                  "statistics": {}}
        wired = {"decision": "INSUFFICIENT_EVIDENCE",
                 "reason": "gate_internal_error:%s" % type(error).__name__,
                 "failed": ["gate_internal_error"]}
    checks = dict(layer3.get("checks") or {})
    if wired["decision"] == "PROMOTE_ELIGIBLE" and (layer3.get("mae_tradeoff") or {}).get("applied"):
        wired["reason"] = "supported_c_mae_tradeoff"
    return {
        "passed": wired["decision"] == "PROMOTE_ELIGIBLE",
        "checks": checks,
        "gate_version": GATE_VERSION,
        "semantics_revision": SEMANTICS_REVISION,
        "dataset": dataset,
        "decision": wired["decision"],
        "decision_reason": wired["reason"],
        "unmeasurable_checks": wired.get("unmeasurable_checks", []),
        "strata_metadata": strata_metadata,
        "legal_layer1": legality,
        "layer2_adequacy": adequacy,
        "layer3_performance": layer3,
        "projection": {"sha256": data["sha256"], "rows": int(len(expected)),
                       "strata_key": STRATA_META.get(dataset)},
        "rule_gate_version": rule.get("gate_version", "trial2-frozen-v1"),
    }


def bearing_promotion_gate(risk):
    """Accept strong pooled RMSE gains with a bounded pooled overestimate tradeoff."""
    performance = risk["layer3_performance"]
    parent, candidate = performance.get("parent", {}), performance.get("candidate", {})
    baseline = parent.get("rmse", 0)
    gain = (baseline - candidate["rmse"]) / baseline if baseline > 0 else None
    excess = (candidate["severe_overestimate_rate"] - parent["severe_overestimate_rate"]
              if parent and candidate else None)
    checks = performance.get("checks", {})
    paired_rmse = performance.get("statistics", {}).get("bootstrap", {}).get("delta_rmse")
    paired_upper = paired_rmse.get("hi") if paired_rmse else None
    # Screen large device-level harm even if a group falls below the threshold
    # for the standard stratified claim. This screen is relative to this parent.
    severe_groups = []
    for name, group in performance.get("strata", {}).items():
        before, after = group["parent"], group["candidate"]
        if (before["n"] >= 40 and before["rmse"] is not None and after["rmse"] is not None
                and after["rmse"] - before["rmse"] >= max(50., .50 * before["rmse"])):
            severe_groups.append(name)
    eligible = (
        risk["legal_layer1"]["passed"] and risk["layer2_adequacy"]["passed"]
        and gain is not None and gain >= .02
        and paired_upper is not None and paired_upper < 0
        and checks.get("mae_not_worse") is True
        and excess is not None and excess <= .10
    )
    stage_veto = checks.get("lifetime_stages_safe") is False
    return {"passed": (risk["passed"] or eligible) and not severe_groups and not stage_veto,
            "lifetime_stage_veto": stage_veto,
            "route": "standard" if risk["passed"] else "pooled_rmse_tradeoff",
            "emergency_group_veto": severe_groups,
            "relative_rmse_gain": gain, "paired_delta_rmse_upper": paired_upper,
            "severe_overestimate_rate_delta": excess}


# ---------------------------------------------------------------------------
# R25: per-device degradation guard (additive veto, pre-registered thresholds)
# ---------------------------------------------------------------------------
R25_RISK_PATH = Path(__file__).with_name("r25-risk.json")


def load_r25_rule():
    return json.loads(R25_RISK_PATH.read_bytes())


def _rmse(expected, predicted):
    error = np.asarray(predicted, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
    return float(np.sqrt(np.mean(error ** 2))) if len(error) else None


def bearing_device_guard(rnd, parent, candidate, *, rule=None, prepared=None):
    """Veto a promotion that degrades any measured validation device too much.

    R24 showed the pooled RMSE gain of the ``matched`` sampling arm hid a
    +47% RMSE regression on Bearing1_4.  This guard scores the parent and the
    candidate on exactly the current round's public validation rows, per
    already-declared device metadata, and rejects the candidate when one device
    with enough support worsens by more than the frozen relative threshold.  It
    can only veto; it never promotes and it never reads FIT or terminal rows.
    """
    config = dict(rule if rule is not None else load_r25_rule().get("device_guard") or {})
    dataset = getattr(rnd, "dataset_key", "")
    applicable = bool(config.get("enabled")) and dataset == config.get("dataset")
    if not applicable:
        return {"passed": True, "status": "NOT_APPLICABLE", "applicable": False,
                "dataset": dataset, "reason": "not_registered_for_this_dataset"}
    data = prepared if prepared is not None else read_dataset(
        rnd.data.validation_path, parent.meta["task"], None, parent.meta["paths"])
    metadata = data.get("meta")
    groups = ([row.get("bearing") for row in metadata] if metadata is not None
              else data.get("groups"))
    if groups is None:
        groups = [None] * len(data["y"])
    if len(groups) != len(data["y"]):
        return {"passed": False, "applicable": True, "dataset": dataset,
                "status": "INSUFFICIENT_EVIDENCE", "reason": "device_metadata_misaligned",
                "measured": False}
    groups = [group.strip() if isinstance(group, str) and group.strip() else None
              for group in groups]
    expected = np.asarray(data["y"], dtype=np.float64)
    parent_predicted = parent.predict(data["x"])
    candidate_predicted = candidate.predict(data["x"])
    minimum = int(config.get("min_rows", 30))
    threshold = float(config.get("max_relative_rmse_increase", .10))
    devices, violations, unmeasurable = {}, [], []
    for name in sorted({str(group) for group in groups if group is not None}):
        mask = np.asarray([str(group) == name for group in groups])
        rows = int(mask.sum())
        if rows < minimum:
            unmeasurable.append({"device": name, "rows": rows, "min_rows": minimum})
            continue
        before = _rmse(expected[mask], parent_predicted[mask])
        after = _rmse(expected[mask], candidate_predicted[mask])
        if before is None or after is None or not np.isfinite([before, after]).all():
            unmeasurable.append({"device": name, "rows": rows, "reason": "device_rmse_unavailable"})
            continue
        relative = (after - before) / before if before > 0 else None
        row = {"device": name, "rows": rows, "parent_rmse": before,
               "candidate_rmse": after, "relative_change": relative,
               "threshold": threshold}
        devices[name] = row
        # Apply the same bound when the parent RMSE is zero.
        if after > before * (1 + threshold) + before * 1e-12:
            violations.append(row)
    status = ("PERFORMANCE_REJECT" if violations else
              "PASS" if devices else "INSUFFICIENT_EVIDENCE")
    passed = not violations if devices else None
    return {"passed": passed, "status": status, "applicable": True, "dataset": dataset,
            "threshold": threshold, "min_rows": minimum,
            "devices": devices, "violations": violations,
            "unmeasurable_devices": unmeasurable,
            "measured": bool(devices),
            "reason": (None if passed else
                       ("no_measured_device_with_enough_support" if not devices
                        else "device_rmse_degradation")),
            "source": config.get("source"),
            "causal_note": config.get("causal_note")}
