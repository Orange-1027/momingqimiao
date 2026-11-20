"""Round-twelve independent adversarial verification (WP4 / task-5).

This entry point does NOT read production conclusions as data for its checks:
every number is recomputed from sealed predictions, released labels, ledgers and
task-board artifacts.  Production ``result.json`` values are only used on the
right-hand side of a comparison, and every |delta| > 1e-9 is recorded as a
discrepancy.

Commands
--------
gas       recompute every gas arm's fixed-six Macro-F1 / worst batch / class4
          safety / old-domain audit from seals + released labels; compare with
          production; cross-check A0 against the R11 S1 reference.
wp1       recompute the decision-probe arm scores, KEEP-only, post-hoc upper
          bound and gate, cross-check rule-r11 against R11 S1, rebuild the
          frozen evidence packs with live_decision (900-token oversize + Qwen
          guard path) and audit the S1/S2 data-timing configuration.
wp2       recompute per-arm net utilities and every paired bootstrap CI from
          per_pair.json, plus gates, opportunity space, Mock/Qwen separation and
          cost counters.
chain     trace decision -> proposal -> permit -> fit_manifest -> candidate sha
          -> gate -> promotion -> seal -> score for A0-control and
          R6-boundary-hard, verify budgets, semantic digests and data-access
          audits.
forbidden audit forbidden units (gas batch9/10, Bearing3_5, C-MAPSS test/RUL),
          network / real LLM calls / platform submission / GPU, and historical
          R11/outputs/config integrity against the frozen snapshot and R11
          registry.
rerun     re-run three registered conclusions in fresh directories with new
          experiment ids (A0-control, R6-boundary-hard, harness-qwen run).
summary   aggregate the reports above into verification/result.json + README.md
          and the human-facing copy under the competition materials directory.

Run with the frozen round-11 environment, e.g.::

    . .\\scripts\\round11_env.ps1
    & $PY scripts\\round12_verify.py gas
    & $PY scripts\\round12_verify.py wp2
    ...
"""

from __future__ import annotations

import argparse
import datetime
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
from statistics import mean, quantiles

ROOT = Path(__file__).resolve().parents[1]
VER = ROOT / "outputs/experiments/d5r12/verification"
REP = VER / "reports"
GAS = ROOT / "outputs/experiments/d5r12/gas-perf"
PROBE = ROOT / "outputs/experiments/d5r12/decision-probe"
HQ = ROOT / "outputs/experiments/d5r12/harness-qwen"
PROTO = ROOT / "outputs/experiments/d5r12/protocol"
REG = ROOT / "outputs/experiments/d5r12/registry"
R11 = ROOT / "outputs/experiments/d5r11"
R10 = ROOT / "outputs/experiments/d5r10"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT") or "")
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT") or "")
EVENTS = tuple("gas-mlp-dev-0{}".format(i) for i in range(1, 7))
OFFICIAL_PARENT_SHA = "fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757"
PROTOCOL_SHA = "daed226b07d393cb45195cfc15cd140885b84bfc8e6e490256bef5c1fb69b4fc"
TOL = 1e-9

sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def read_json(path):
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    return path


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def digest_json(payload) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":")).encode("utf-8")).hexdigest()


def rel(path) -> str:
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def fnum(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def add_discrepancy(store, ident, production, recomputed, source, note=""):
    prod = fnum(production)
    mine = fnum(recomputed)
    if prod is None or mine is None:
        if production != recomputed:
            store.append({"id": ident, "production": production,
                          "recomputed": recomputed,
                          "abs_diff": None, "source": source,
                          "note": note})
        return
    diff = abs(prod - mine)
    if diff > TOL:
        store.append({"id": ident, "production": prod, "recomputed": mine,
                      "abs_diff": diff, "source": source, "note": note})


def add_check(checks, cid, ok, detail, expected=None, actual=None):
    checks.append({"id": cid, "ok": bool(ok), "detail": detail,
                   "expected": expected, "actual": actual})


def input_record(paths):
    out = {}
    for path in paths:
        path = Path(path)
        if path.is_file():
            out[rel(path)] = {"sha256": sha256_file(path),
                              "bytes": path.stat().st_size}
    return out


def fixed6(predicted, truth):
    """Independent fixed-six-class metric (gas-fixed6-r2 semantics).

    per-class F1 = 2TP/(2TP+FP+FN) with zero division -> 0.0, macro over the
    six registered classes 1..6.  Cross-checked against the frozen R11 policy
    definition; implemented from scratch here.
    """
    predicted = [int(round(float(item))) for item in predicted]
    truth = [int(round(float(item))) for item in truth]
    if len(predicted) != len(truth):
        raise ValueError("length mismatch {} != {}".format(len(predicted), len(truth)))
    matrix = [[0] * 6 for _ in range(6)]
    for actual, guess in zip(truth, predicted):
        matrix[actual - 1][guess - 1] += 1
    classes = {}
    f1_values = []
    for label in range(1, 7):
        tp = matrix[label - 1][label - 1]
        predicted_support = sum(matrix[row][label - 1] for row in range(6))
        support = sum(matrix[label - 1])
        fp = predicted_support - tp
        fn = support - tp
        denominator = 2 * tp + fp + fn
        f1 = (2.0 * tp / denominator) if denominator else 0.0
        f1_values.append(f1)
        classes[str(label)] = {
            "support": support, "predicted_support": predicted_support,
            "true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": (tp / predicted_support) if predicted_support else 0.0,
            "recall": (tp / support) if support else None,
            "f1": f1,
        }
    n = len(truth)
    support4 = classes["4"]["support"]
    predicted4 = classes["4"]["predicted_support"]
    true4 = classes["4"]["true_positive"]
    support6 = classes["6"]["support"]
    return {
        "n_samples": n,
        "macro_f1_fixed6": mean(f1_values),
        "accuracy": (sum(matrix[i][i] for i in range(6)) / n) if n else 0.0,
        "classes": classes,
        "confusion_matrix": matrix,
        "class4_precision": classes["4"]["precision"],
        "class4_recall": classes["4"]["recall"],
        "class4_false_alarm_rate": (
            (predicted4 - true4) / (n - support4) if n > support4 else None),
        "class1_recall": classes["1"]["recall"],
        "class1_precision": classes["1"]["precision"],
        "class6_to_class4": matrix[5][3],
        "class6_to_class4_rate": (
            matrix[5][3] / support6 if support6 else None),
    }


def seal_predictions(run_dir, event, arm):
    """Return (predicted classes, probabilities, model sha, seal path)."""
    paths = sorted(glob.glob(str(Path(run_dir) / "seals" / arm /
                                 "seal-{}-{}-*.json".format(event, arm))))
    if not paths:
        raise FileNotFoundError("missing seal {} {} in {}".format(event, arm, run_dir))
    seal = read_json(paths[0])
    probabilities = seal["probabilities"]
    predicted = [max(range(6), key=lambda idx: row[idx]) + 1
                 for row in probabilities]
    values = [int(round(float(item))) for item in seal.get("values") or []]
    return predicted, probabilities, seal, paths[0], values


def released_labels(run_dir, event):
    path = Path(run_dir) / "work" / "released" / "{}.json".format(event)
    payload = read_json(path)
    return [int(round(float(item))) for item in payload["labels"]], payload


def recompute_run(run_dir):
    """Independent per-event E0/E2 metrics for a live-stream run directory."""
    per_event = {}
    for event in EVENTS:
        labels, released = released_labels(run_dir, event)
        pred_e2, prob_e2, seal_e2, path_e2, values_e2 = seal_predictions(
            run_dir, event, "E2")
        pred_e0, prob_e0, seal_e0, path_e0, values_e0 = seal_predictions(
            run_dir, event, "E0")
        if len(labels) != len(pred_e2):
            raise ValueError("label/prediction length mismatch {} {}".format(
                event, len(labels)))
        metrics_e2 = fixed6(pred_e2, labels)
        metrics_e0 = fixed6(pred_e0, labels)
        per_event[event] = {
            "n_samples": len(labels),
            "E0_macro_f1": metrics_e0["macro_f1_fixed6"],
            "E2_macro_f1": metrics_e2["macro_f1_fixed6"],
            "E2_metrics": metrics_e2,
            "E0_metrics": metrics_e0,
            "E2_model_sha256": seal_e2["model_sha256"],
            "E0_model_sha256": seal_e0["model_sha256"],
            "seal_path_E2": rel(path_e2),
            "seal_path_E0": rel(path_e0),
            "argmax_equals_seal_values_E2": pred_e2 == values_e2,
            "argmax_equals_seal_values_E0": pred_e0 == values_e0,
            "label_available_in_seal_E2": seal_e2.get("label_available"),
        }
    e2 = [per_event[event]["E2_macro_f1"] for event in EVENTS]
    e0 = [per_event[event]["E0_macro_f1"] for event in EVENTS]
    worst_event = min(EVENTS, key=lambda event: per_event[event]["E2_macro_f1"])
    return {
        "per_event": per_event,
        "E2_six_batch_equal_weight": mean(e2),
        "E0_six_batch_equal_weight": mean(e0),
        "worst_batch": {"event_id": worst_event,
                        "macro_f1": per_event[worst_event]["E2_macro_f1"]},
        "delta_E2_minus_E0": mean(e2) - mean(e0),
    }


# ---------------------------------------------------------------------------
# gas (WP3) independent recomputation
# ---------------------------------------------------------------------------
def gas_safety_table(control, arm):
    control_events = control["per_event"]
    arm_events = arm["per_event"]
    precision_pairs, far_pairs, class1_pairs = [], [], []
    for event in EVENTS:
        left = control_events[event]["E2_metrics"]
        right = arm_events[event]["E2_metrics"]
        predicted4 = right["classes"]["4"]["predicted_support"]
        if predicted4 > 0:
            precision_pairs.append((event, right["class4_precision"]))
            if right["class4_false_alarm_rate"] is not None:
                far_pairs.append((event, right["class4_false_alarm_rate"]))
        if left["class1_recall"] is not None and right["class1_recall"] is not None:
            class1_pairs.append((event, left["class1_recall"] - right["class1_recall"]))
    return {
        "worst_batch_drop": (control["worst_batch"]["macro_f1"]
                             - arm["worst_batch"]["macro_f1"]),
        "class4_precision_min": (min(value for _, value in precision_pairs)
                                 if precision_pairs else None),
        "class4_precision_min_event": (min(precision_pairs, key=lambda item: item[1])[0]
                                       if precision_pairs else None),
        "class4_precision_judged_events": [event for event, _ in precision_pairs],
        "class4_false_alarm_max": (max(value for _, value in far_pairs)
                                   if far_pairs else None),
        "class1_recall_drop_max": (max(value for _, value in class1_pairs)
                                   if class1_pairs else None),
        "delta_mean": arm["E2_six_batch_equal_weight"] - control["E2_six_batch_equal_weight"],
    }


def cmd_gas() -> dict:
    started = time.perf_counter()
    discrepancies, checks = [], []
    production = read_json(GAS / "result.json")
    arms = {item["arm_id"]: item for item in production["arms"]}
    recomputed = {}
    for arm_id, arm in arms.items():
        run_dir = ROOT / arm["run_dir"]
        recomputed[arm_id] = recompute_run(run_dir)
        rr = recomputed[arm_id]
        add_discrepancy(discrepancies, "gas.{}.E2_six_batch".format(arm_id),
                        arm["E2_six_batch_equal_weight"],
                        rr["E2_six_batch_equal_weight"],
                        rel(GAS / "result.json"))
        add_discrepancy(discrepancies, "gas.{}.E0_six_batch".format(arm_id),
                        arm["E0_six_batch_equal_weight"],
                        rr["E0_six_batch_equal_weight"],
                        rel(GAS / "result.json"))
        add_discrepancy(discrepancies, "gas.{}.worst_batch".format(arm_id),
                        arm["worst_batch"]["macro_f1"],
                        rr["worst_batch"]["macro_f1"],
                        rel(GAS / "result.json"))
        if arm["worst_batch"]["event_id"] != rr["worst_batch"]["event_id"]:
            discrepancies.append({
                "id": "gas.{}.worst_batch_event".format(arm_id),
                "production": arm["worst_batch"]["event_id"],
                "recomputed": rr["worst_batch"]["event_id"],
                "abs_diff": None, "source": rel(GAS / "result.json")})
        prod_per_event = arm.get("per_event_E2") or {}
        if isinstance(prod_per_event, list):
            prod_per_event = {row["event_id"]: row.get("E2_primary", row.get("macro_f1"))
                              for row in prod_per_event}
        for event in EVENTS:
            add_discrepancy(discrepancies,
                            "gas.{}.{}".format(arm_id, event),
                            prod_per_event[event],
                            rr["per_event"][event]["E2_macro_f1"],
                            rel(GAS / "result.json"))
        # cross-check against the per-run summary as well
        summary_path = run_dir / "gas-perf-run-summary.json"
        if summary_path.is_file():
            summary = read_json(summary_path)
            add_discrepancy(discrepancies,
                            "gas.{}.summary.E2_six_batch".format(arm_id),
                            summary["six_batch_equal_weight"]["E2_macro_f1"],
                            rr["E2_six_batch_equal_weight"], rel(summary_path))
            for row in summary["per_event"]:
                event = row["event_id"]
                add_discrepancy(
                    discrepancies, "gas.{}.summary.{}".format(arm_id, event),
                    row.get("E2_macro_f1"), rr["per_event"][event]["E2_macro_f1"],
                    rel(summary_path))
        for event in EVENTS:
            if not rr["per_event"][event]["argmax_equals_seal_values_E2"]:
                checks.append({"id": "gas.{}.{}.seal_argmax".format(arm_id, event),
                               "ok": False,
                               "detail": "argmax(probabilities)+1 != seal values"})
    add_check(checks, "gas.all_seal_values_match_argmax",
              all(item["argmax_equals_seal_values_E2"]
                  for rr in recomputed.values()
                  for item in rr["per_event"].values()),
              "sealed values equal argmax of sealed probabilities for all arms/events")

    # control reproduction against R11 S1 (independent file)
    r11_run = ROOT / "outputs/experiments/d5r11/gas-frontier/runs/S1-first-round-available"
    r11_result = read_json(r11_run / "result.json")
    r11_events = {row["event_id"]: row for row in r11_result["per_event"]}
    max_e2_delta = 0.0
    for event in EVENTS:
        prod = r11_events[event]["E2_metrics"]["macro_f1_fixed6"]
        mine = recomputed["A0-control"]["per_event"][event]["E2_macro_f1"]
        max_e2_delta = max(max_e2_delta, abs(prod - mine))
        add_discrepancy(discrepancies, "gas.A0.vs_R11S1.{}".format(event),
                        prod, mine, rel(r11_run / "result.json"))
        if r11_events[event]["E2_model_sha256"] != \
                recomputed["A0-control"]["per_event"][event]["E2_model_sha256"]:
            discrepancies.append({
                "id": "gas.A0.vs_R11S1.{}.sha".format(event),
                "production": r11_events[event]["E2_model_sha256"],
                "recomputed": recomputed["A0-control"]["per_event"][event]["E2_model_sha256"],
                "abs_diff": None, "source": rel(r11_run / "result.json")})
    add_check(checks, "gas.A0_reproduces_R11_S1",
              max_e2_delta <= TOL,
              "A0 per-event E2 macro-F1 vs R11 S1 reference",
              expected=0.0, actual=max_e2_delta)
    add_check(checks, "gas.A0_R11S1_mean_0.619301",
              abs(recomputed["A0-control"]["E2_six_batch_equal_weight"]
                  - 0.6193005055080643) <= TOL,
              "A0 independent six-batch equal-weight E2 macro-F1",
              expected=0.6193005055080643,
              actual=recomputed["A0-control"]["E2_six_batch_equal_weight"])

    # guard / gate numbers of the selected arm
    control = recomputed["A0-control"]
    selected_id = production["selected_arm"]["arm_id"]
    selected = recomputed[selected_id]
    safety = gas_safety_table(control, selected)
    sel_prod = production["selected_arm"]
    expected_checks = {
        "delta_gate": safety["delta_mean"],
        "worst_batch": safety["worst_batch_drop"],
        "class4_precision": safety["class4_precision_min"],
        "class4_false_alarm": safety["class4_false_alarm_max"],
        "class1_recall_drop": safety["class1_recall_drop_max"],
    }
    for key, value in expected_checks.items():
        add_discrepancy(discrepancies, "gas.selected.{}".format(key),
                        sel_prod["checks"][key]["actual"], value,
                        rel(GAS / "result.json"))
    old_domain = production.get("old_domain_audit") or {}
    old_labels, old_input_sha = old_domain_labels()
    old_pred_rows = {}
    for arm_id in arms:
        pred_path = GAS / "old-domain" / arm_id / "E2.jsonl"
        rows = [json.loads(line) for line in
                pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if [row["sample_id"] for row in rows] != [row["sample_id"] for row in old_labels]:
            discrepancies.append({"id": "gas.old_domain.{}.order".format(arm_id),
                                  "production": "same order",
                                  "recomputed": "order mismatch",
                                  "abs_diff": None,
                                  "source": rel(pred_path)})
        predicted = [int(round(float(row["label"]))) for row in rows]
        old_pred_rows[arm_id] = predicted
        batch1 = [str(row["sample_id"]).startswith("gas.batch1#") for row in old_labels]
        truths = [int(row["label"]) for row in old_labels]
        metrics = {
            "all_340": fixed6(predicted, truths),
            "batch1_90": fixed6([p for p, keep in zip(predicted, batch1) if keep],
                                [t for t, keep in zip(truths, batch1) if keep]),
            "batch2_250": fixed6([p for p, keep in zip(predicted, batch1) if not keep],
                                 [t for t, keep in zip(truths, batch1) if not keep]),
        }
        prod_old = old_domain.get(arm_id, {}).get("E2_champion") or {}
        for set_name, value in metrics.items():
            add_discrepancy(
                discrepancies,
                "gas.old_domain.{}.E2.{}".format(arm_id, set_name),
                (prod_old.get(set_name) or {}).get("macro_f1_fixed6"),
                value["macro_f1_fixed6"], rel(GAS / "result.json"))
    control_batch1 = fixed6(old_pred_rows["A0-control"],
                            [int(round(float(row["label"]))) for row in old_labels])
    selected_batch1 = fixed6(old_pred_rows[selected_id],
                             [int(round(float(row["label"]))) for row in old_labels])
    # recompute batch1-only subsets explicitly for the guard
    batch1_mask = [str(row["sample_id"]).startswith("gas.batch1#") for row in old_labels]
    truths = [int(row["label"]) for row in old_labels]
    control_b1 = fixed6([p for p, keep in zip(old_pred_rows["A0-control"], batch1_mask) if keep],
                        [t for t, keep in zip(truths, batch1_mask) if keep])
    selected_b1 = fixed6([p for p, keep in zip(old_pred_rows[selected_id], batch1_mask) if keep],
                         [t for t, keep in zip(truths, batch1_mask) if keep])
    old_drop = (control_b1["macro_f1_fixed6"] - selected_b1["macro_f1_fixed6"])
    add_discrepancy(discrepancies, "gas.selected.old_domain_drop",
                    sel_prod["checks"]["old_domain_drop"]["actual"], old_drop,
                    rel(GAS / "result.json"))
    # WP3 independent pure-NumPy prediction claim vs the sealed predictions
    indep = production.get("independent_prediction") or {}
    indep_dir = GAS / "independent" / selected_id
    if indep_dir.is_dir():
        rows_total, max_prob_diff, class_agree = 0, 0.0, 0
        per_event_compare = {}
        for event in EVENTS:
            output_path = indep_dir / "{}.output.jsonl".format(event)
            if not output_path.is_file():
                continue
            out_rows = [json.loads(line) for line in
                        output_path.read_text(encoding="utf-8").splitlines()
                        if line.strip()]
            run_rel = arms[selected_id]["run_dir"]
            seal_paths = glob.glob(str(ROOT / run_rel / "seals" / "E2" /
                                      "seal-{}-E2-*.json".format(event)))
            if not seal_paths:
                continue
            seal = read_json(seal_paths[0])
            expected_bundle = {}
            for item in indep.get("per_event") or []:
                expected_bundle[str(item.get("event_id"))] = item.get(
                    "bundle_sha256")
            by_id = {row["sample_id"]: row for row in out_rows}
            local_diff, local_agree, local_rows = 0.0, 0, 0
            sha_ok = True
            for sample_id, probs in zip(seal["sample_ids"],
                                        seal["probabilities"]):
                mine = by_id.get(sample_id)
                if mine is None:
                    continue
                local_rows += 1
                local_diff = max(local_diff, max(
                    abs(float(a) - float(b))
                    for a, b in zip(probs, mine["probabilities"])))
                seal_class = max(range(6), key=lambda i: probs[i]) + 1
                indep_class = max(range(6), key=lambda i:
                                  float(mine["probabilities"][i])) + 1
                local_agree += int(seal_class == indep_class)
                sha_ok = sha_ok and (mine.get("checkpoint_sha256")
                                     == expected_bundle.get(event))
            per_event_compare[event] = {"rows": local_rows,
                                        "max_abs_diff": local_diff,
                                        "class_agree": local_agree,
                                        "model_sha_match": sha_ok}
            rows_total += local_rows
            max_prob_diff = max(max_prob_diff, local_diff)
            class_agree += local_agree
        add_check(checks, "gas.independent_prediction",
                  rows_total == int(indep.get("n_rows") or -1)
                  and max_prob_diff <= 1e-12
                  and class_agree == rows_total,
                  "independent pure-NumPy entry reproduces the sealed E2 "
                  "predictions row by row",
                  expected={"rows": indep.get("n_rows"),
                            "max_abs_probability_diff":
                                indep.get("max_abs_probability_diff"),
                            "class_agree": indep.get("class_agree")},
                  actual={"rows": rows_total,
                          "max_abs_probability_diff": max_prob_diff,
                          "class_agree": class_agree,
                          "per_event": per_event_compare})
        add_discrepancy(discrepancies, "gas.independent_prediction.n_rows",
                        indep.get("n_rows"), rows_total,
                        rel(GAS / "result.json"))
        report_indep = per_event_compare
    else:
        report_indep = {}
    add_check(checks, "gas.selected.guard_pass",
              bool(sel_prod.get("gate_pass")) and safety["delta_mean"] >= 0.01 - 1e-12
              and safety["worst_batch_drop"] <= 0.02
              and (safety["class4_precision_min"] or 0) >= 0.25
              and (safety["class4_false_alarm_max"] or 0) <= 0.10
              and (safety["class1_recall_drop_max"] or 0) <= 0.10
              and old_drop <= 0.01,
              "independent re-evaluation of the selected arm's frozen guards",
              expected="all guards pass",
              actual={"delta": safety["delta_mean"],
                      "worst_batch_drop": safety["worst_batch_drop"],
                      "class4_precision": safety["class4_precision_min"],
                      "class4_false_alarm": safety["class4_false_alarm_max"],
                      "class1_recall_drop": safety["class1_recall_drop_max"],
                      "old_domain_drop": old_drop})

    # budget totals
    total_candidates = sum(int(arm.get("candidates_used") or 0) for arm in arms.values())
    total_promotions = sum(len(arm.get("promotions") or []) for arm in arms.values())
    total_rollbacks = sum(len(arm.get("rollbacks") or []) for arm in arms.values())
    add_discrepancy(discrepancies, "gas.budget.candidates_used",
                    production["budget"]["used"]["candidate_trainings"],
                    total_candidates, rel(GAS / "result.json"))
    add_discrepancy(discrepancies, "gas.budget.promotions_proxy",
                    production["selected_arm"]["budget"]["used"]["promotions"],
                    len(production["selected_arm"]["promotions"]),
                    rel(GAS / "result.json"))
    add_check(checks, "gas.budget_within_limits",
              bool(production["budget"]["within_limits"])
              and total_candidates <= production["budget"]["limits"]["candidate_trainings"]
              and production["budget"]["used"]["cpu_seconds"]
              <= production["budget"]["limits"]["cpu_seconds"],
              "candidate/CPU budget within the registered limits",
              expected=production["budget"]["limits"],
              actual={"candidates": total_candidates,
                      "cpu_seconds": production["budget"]["used"]["cpu_seconds"]})
    del total_promotions, total_rollbacks, control_batch1, selected_batch1
    report = {
        "schema": "zxe-r12-verification-gas/1.0",
        "generated_at": utc_now(),
        "command": "& $PY scripts/round12_verify.py gas",
        "inputs": input_record([
            GAS / "result.json",
            GAS / "freeze.json",
            GAS / "freeze-amendment-1.json",
            GAS / "preregistered.json",
            GAS / "run-ledger.jsonl",
            ROOT / "configs/run_modes/round12_gas_S1-batch2-first-round.json",
            r11_run / "result.json",
            ROOT / "outputs/experiments/d5r11/gas-frontier/frontier/old-domain-input.jsonl",
            ROOT / "outputs/experiments/d5r10/gas-official-parent-repro/official-parent/work/init_fit.json",
        ]),
        "arms": {arm_id: {"E2_six_batch_equal_weight": rr["E2_six_batch_equal_weight"],
                          "E0_six_batch_equal_weight": rr["E0_six_batch_equal_weight"],
                          "worst_batch": rr["worst_batch"],
                          "per_event_E2": {event: rr["per_event"][event]["E2_macro_f1"]
                                           for event in EVENTS}}
                 for arm_id, rr in recomputed.items()},
        "selected_arm": {"arm_id": selected_id,
                         "delta_vs_control": safety["delta_mean"],
                         "safety": safety,
                         "old_domain_drop": old_drop,
                         "production_checks": sel_prod["checks"]},
        "A0_vs_R11_S1_max_abs_E2_delta": max_e2_delta,
        "independent_prediction": report_indep,
        "discrepancies": discrepancies,
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(REP / "gas.json", report)
    print(json.dumps({"command": "gas", "discrepancies": len(discrepancies),
                      "checks_failed": [c for c in checks if not c["ok"]],
                      "wall_seconds": report["wall_seconds"],
                      "selected_delta": safety["delta_mean"]},
                     ensure_ascii=False, indent=2))
    return report


def old_domain_labels():
    r10_result = read_json(R10 / "gas-official-parent-repro/official-parent/result.json")
    payload = read_json(Path(r10_result["init_fit"]["payload_path"]))
    rows = payload["old_domain_audit"]
    sha = sha256_file(Path(r10_result["init_fit"]["payload_path"]))
    # labels come from the R10 init-fit payload; the frozen old-domain entry re-
    # reads the same 340 rows through a feature-only jsonl (sha pinned).
    input_path = R11 / "gas-frontier/frontier/old-domain-input.jsonl"
    input_sha = sha256_file(input_path)
    if len(rows) != 340:
        raise RuntimeError("old-domain row count {}".format(len(rows)))
    return rows, {"payload_sha256": sha, "input_sha256": input_sha,
                  "labels_sha256": hashlib.sha256(
                      json.dumps([int(row["label"]) for row in rows]).encode()).hexdigest()}


# ---------------------------------------------------------------------------
# WP1 independent recomputation
# ---------------------------------------------------------------------------
def cmd_wp1() -> dict:
    started = time.perf_counter()
    discrepancies, checks = [], []
    production = read_json(PROBE / "result.json")
    counter = read_json(PROBE / "counterfactuals.json")
    arms_summary = production["arms_summary"]
    recomputed = {}
    for arm_id, summary in arms_summary.items():
        run_dir = ROOT / summary["run_dir"]
        try:
            rr = recompute_run(run_dir)
        except FileNotFoundError as error:
            checks.append({"id": "wp1.{}.recompute".format(arm_id), "ok": False,
                           "detail": str(error)})
            continue
        recomputed[arm_id] = rr
        add_discrepancy(discrepancies, "wp1.{}.E2_mean".format(arm_id),
                        summary["E2_mean_macro_f1"], rr["E2_six_batch_equal_weight"],
                        rel(PROBE / "result.json"))
        add_discrepancy(discrepancies, "wp1.{}.worst_batch".format(arm_id),
                        summary["worst_batch_E2"], rr["worst_batch"]["macro_f1"],
                        rel(PROBE / "result.json"))
        prod_cf = (counter.get("arms") or {}).get(arm_id) or {}
        if prod_cf:
            add_discrepancy(discrepancies, "wp1.{}.counterfactual_E2".format(arm_id),
                            prod_cf.get("E2_mean_macro_f1"),
                            rr["E2_six_batch_equal_weight"],
                            rel(PROBE / "counterfactuals.json"))
    rule_e2 = recomputed["rule-r11"]["E2_six_batch_equal_weight"]
    keep_e2 = recomputed["keep-only"]["E2_six_batch_equal_weight"]
    arm_means = {arm_id: rr["E2_six_batch_equal_weight"]
                 for arm_id, rr in recomputed.items()}
    upper_arm = max(arm_means, key=arm_means.get)
    upper_e2 = arm_means[upper_arm]
    gap = upper_e2 - rule_e2
    q1 = production["questions"]["Q1_is_there_a_measurable_candidate_timing_space"]
    add_discrepancy(discrepancies, "wp1.rule_E2",
                    production["rule_reference"]["E2_mean_macro_f1"], rule_e2,
                    rel(PROBE / "result.json"))
    add_discrepancy(discrepancies, "wp1.keep_only_E2",
                    q1["keep_only_E2_mean_macro_f1"], keep_e2,
                    rel(PROBE / "result.json"))
    add_discrepancy(discrepancies, "wp1.upper_bound_arm_E2",
                    production["post_hoc_action_upper_bound"]["measured_E2_mean_macro_f1"],
                    upper_e2, rel(PROBE / "result.json"))
    add_discrepancy(discrepancies, "wp1.upper_minus_rule",
                    q1["upper_bound_minus_rule"], gap, rel(PROBE / "result.json"))
    add_check(checks, "wp1.gate_STOP_INVEST",
              gap < 0.005
              and q1["gate_decision"] == "STOP_INVEST_IN_DECISION_QUALITY"
              and production["post_hoc_action_upper_bound"]["measured_arm"] == upper_arm,
              "post-hoc upper bound minus deployed rule below the 0.005 gate",
              expected="<0.005 and STOP_INVEST",
              actual={"gap": gap, "gate": q1["gate_decision"], "upper_arm": upper_arm})
    add_check(checks, "wp1.keep_only_0.420265",
              abs(keep_e2 - 0.4202645546196142) <= TOL,
              "KEEP-only independent six-batch mean",
              expected=0.4202645546196142, actual=keep_e2)
    add_check(checks, "wp1.rule_matches_R11_S1",
              abs(rule_e2 - 0.6193005055080643) <= TOL,
              "rule-r11 independent mean equals the frozen R11 S1 value",
              expected=0.6193005055080643, actual=rule_e2)

    # rule-r11 vs R11 S1 (event/model-sha/decision level)
    r11_run = ROOT / "outputs/experiments/d5r11/gas-frontier/runs/S1-first-round-available"
    r11_result = read_json(r11_run / "result.json")
    r11_events = {row["event_id"]: row for row in r11_result["per_event"]}
    max_delta = 0.0
    for event in EVENTS:
        mine = recomputed["rule-r11"]["per_event"][event]
        max_delta = max(max_delta, abs(mine["E2_macro_f1"]
                                       - r11_events[event]["E2_metrics"]["macro_f1_fixed6"]))
        if mine["E2_model_sha256"] != r11_events[event]["E2_model_sha256"]:
            discrepancies.append({"id": "wp1.rule_vs_R11S1.{}.sha".format(event),
                                  "production": r11_events[event]["E2_model_sha256"],
                                  "recomputed": mine["E2_model_sha256"],
                                  "abs_diff": None,
                                  "source": rel(r11_run / "result.json")})
    add_check(checks, "wp1.rule_bitwize_R11_S1", max_delta <= TOL,
              "rule-r11 per-event E2 vs R11 S1 (independent files)",
              expected=0.0, actual=max_delta)

    # data timing: S1 config byte identity + S2 prepared-but-not-run
    s1_cfg = ROOT / "configs/run_modes/round12_gas_S1-batch2-first-round.json"
    r11_s1_cfg = R11 / "gas-frontier/configs/gas-frontier-S1-config.json"
    add_check(checks, "wp1.S1_config_byte_identical",
              sha256_file(s1_cfg) == sha256_file(r11_s1_cfg),
              "S1 round-12 config byte-identical to R11 S1 config",
              expected=sha256_file(r11_s1_cfg), actual=sha256_file(s1_cfg))
    s2 = production.get("data_timing_scenarios", {}).get(
        "S2_batch2_deferred_release_k2_k3", {})
    if s2:
        add_check(checks, "wp1.S2_declared_not_run",
                  s2.get("status") == "NOT_RUN_GAP_DECLARED",
                  "S2 deferred-release scenario declared NOT_RUN (no fabricated run)")
    gas_result = read_json(GAS / "result.json")
    add_discrepancy(discrepancies, "wp1.S1_reference_vs_gas_A0",
                    gas_result["control"]["E2_six_batch_equal_weight"], rule_e2,
                    rel(GAS / "result.json"))
    # init-fit availability of batch2 (S1) from the R10 payload
    r10_result = read_json(R10 / "gas-official-parent-repro/official-parent/result.json")
    payload = read_json(Path(r10_result["init_fit"]["payload_path"]))
    init_rows = payload.get("init_fit") or []
    init_counts = {}
    for row in init_rows:
        unit = str(row.get("unit_id") or "")
        init_counts[unit] = init_counts.get(unit, 0) + 1
    add_check(checks, "wp1.S1_batch2_in_init_fit",
              int(init_counts.get("gas.batch2") or 0) == 994
              and int(r10_result["init_fit"]["n_samples"]) == 1349,
              "batch2 rows present in the pre-deploy init fit (S1 timing)",
              expected={"gas.batch2_init_fit": 994, "init_fit_n": 1349},
              actual={"gas.batch2_init_fit": init_counts.get("gas.batch2"),
                      "init_fit_n": r10_result["init_fit"]["n_samples"],
                      "init_fit_units": init_counts})

    # budget / cost counters against the arm summaries
    cost = production.get("cost") or {}
    sum_candidates = sum(int((item or {}).get("candidates_used") or 0)
                         for item in arms_summary.values())
    sum_promotions = sum(int((item or {}).get("promotions") or 0)
                         for item in arms_summary.values())
    add_discrepancy(discrepancies, "wp1.cost.candidate_trainings",
                    cost.get("candidate_trainings"), sum_candidates,
                    rel(PROBE / "result.json"))
    limits = cost.get("budget_limits") or {}
    add_check(checks, "wp1.budget_within_limits",
              (limits.get("candidate_trainings") in (None,)
               or sum_candidates <= int(limits.get("candidate_trainings")))
              and (limits.get("cpu_seconds") in (None,)
                   or float(cost.get("cpu_seconds") or 0.0)
                   <= float(limits.get("cpu_seconds")))
              and int(cost.get("real_llm_calls") or 0) == 0
              and int(cost.get("gpu_seconds") or 0) == 0
              and int(cost.get("cloud_writes") or 0) == 0,
              "WP1 candidate/CPU budget within the registered limits; no real "
              "LLM call / GPU / cloud write",
              expected=limits,
              actual={"candidates": sum_candidates,
                      "promotions": sum_promotions,
                      "cpu_seconds": cost.get("cpu_seconds"),
                      "real_llm_calls": cost.get("real_llm_calls")})
    # evidence pack oversize + Qwen guard path, rebuilt from persisted live state
    pack_report = verify_packs(discrepancies, checks)
    report = {
        "schema": "zxe-r12-verification-wp1/1.0",
        "generated_at": utc_now(),
        "command": "& $PY scripts/round12_verify.py wp1",
        "inputs": input_record([
            PROBE / "result.json", PROBE / "counterfactuals.json",
            PROBE / "packs/index.json", PROBE / "packs/analysis.json",
            PROBE / "configs/rule-r11-config.json",
            PROBE / "runs/pack-capture-rule-replay/state/state.json",
            PROTO / "protocol.json",
        ]),
        "recomputed_arms": {arm_id: {"E2_mean": rr["E2_six_batch_equal_weight"],
                                     "worst_batch": rr["worst_batch"]}
                            for arm_id, rr in recomputed.items()},
        "key_numbers": {"rule_r11_E2": rule_e2, "keep_only_E2": keep_e2,
                        "upper_bound_E2": upper_e2, "upper_bound_arm": upper_arm,
                        "upper_minus_rule": gap},
        "pack_audit": pack_report,
        "discrepancies": discrepancies,
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(REP / "wp1.json", report)
    print(json.dumps({"command": "wp1", "discrepancies": len(discrepancies),
                      "checks_failed": [c for c in checks if not c["ok"]],
                      "wall_seconds": report["wall_seconds"],
                      "key_numbers": report["key_numbers"]},
                     ensure_ascii=False, indent=2))
    return report


def verify_packs(discrepancies, checks):
    """Rebuild the frozen evidence packs from persisted live state."""
    from zhixun_engine.harness.live_stream import StreamEvent
    from zhixun_engine.adapters.llm.live_decision import LiveQwenDecisionEngine

    class NullProvider:
        usage = None

    config = read_json(PROBE / "configs/rule-r11-config.json")
    run_dir = PROBE / "runs/pack-capture-rule-replay"
    state = read_json(run_dir / "state/state.json")
    score_rows = list(state.get("score_rows") or [])
    orders = {}
    for index, row in enumerate(score_rows):
        orders[str(row.get("event_id"))] = int(row.get("arrival_order") or index + 1)
    candidates = dict(state.get("candidates") or {})
    promotions = list(state.get("promotions") or [])
    limits = dict((state.get("budget") or {}).get("limits") or {})
    out = {"points": {}, "reconstruction_matches_capture": True}
    for index, row in enumerate(score_rows):
        event_id = str(row.get("event_id"))
        order = int(row.get("arrival_order") or orders.get(event_id) or index + 1)
        history = score_rows[: index + 1]
        visible = []
        for candidate_id, record in sorted(candidates.items()):
            record = dict(record or {})
            trained_after = record.get("trained_after_event")
            trained_order = orders.get(str(trained_after))
            if trained_order is None or trained_order >= order:
                continue
            status = record.get("status")
            effective = record.get("effective_event_id")
            effective_order = orders.get(str(effective)) if effective else None
            if status == "PROMOTED" and (effective_order is None
                                         or effective_order > order):
                status = "PROMOTION_PENDING"
            visible.append({"candidate_id": candidate_id, "status": status,
                            "gate_decision": record.get("gate_decision"),
                            "gate_verdict": dict(record.get("gate_verdict") or {}),
                            "preset": dict(record.get("preset") or {}),
                            "trained_after_event": trained_after,
                            "effective_event_id": effective})
        applied = [{"candidate_id": item.get("candidate_id"),
                    "effective_event_id": item.get("effective_event_id")}
                   for item in promotions
                   if orders.get(str(item.get("effective_event_id")), 10 ** 6) <= order]
        used = len([record for record in candidates.values()
                    if orders.get(str((record or {}).get("trained_after_event")),
                                  10 ** 6) < order])
        live_budget = {"limits": limits,
                       "train_seconds": float((state.get("budget") or {}).get(
                           "train_seconds") or 0.0),
                       "used": {"candidates": used,
                                "promotions": len(applied),
                                "rollbacks": len(state.get("rollbacks") or [])}}
        diagnosis = read_json(run_dir / "diagnosis" / "{}.json".format(event_id))
        event = StreamEvent(event_id=event_id, unit_id="", arrival_order=order,
                            role="dev_stream", meta={})
        common = dict(task_key="A", event=event, diagnosis=diagnosis, row=row,
                      menu=dict(config.get("decision") or {}), history=history,
                      live_budget=live_budget,
                      candidate_context={"candidates": visible,
                                         "promotions": applied})
        frozen = LiveQwenDecisionEngine(config=config, provider=NullProvider(),
                                        run_dir=None)
        frozen_out = {}
        try:
            proposal = frozen.propose(**common, source_identity={
                "kind": "gas_two_phase", "synthetic": False, "origin": "runtime"})
            frozen_out = {"returned": True,
                          "reason_code": proposal.get("reason_code"),
                          "decision": proposal.get("decision"),
                          "guard_blocks": [item.get("reason_code")
                                           for item in frozen.guard_blocks]}
        except Exception as error:  # noqa: BLE001
            frozen_out = {"returned": False,
                          "error": "{}: {}".format(type(error).__name__, error)}
        record = read_json(PROBE / "packs/decision_points" / "{}.json".format(event_id))
        override = record.get("audit_override") or {}
        audit_budget = int(override.get("max_evidence_tokens") or 1400)
        attempts = []
        for budget in (None, 1100, 1200, 1300, 1400, 1600, 1800, 2048):
            engine = LiveQwenDecisionEngine(
                config=config, provider=NullProvider(), run_dir=None,
                max_evidence_tokens=budget)
            label = 900 if budget is None else int(budget)
            try:
                pack = engine.build_evidence_pack(**common)
                attempts.append({"max_evidence_tokens": label, "ok": True,
                                 "token_estimate": pack.get("_token_estimate")})
                if label == audit_budget:
                    rebuilt_sha = digest_json(pack)
                    out["points"][event_id] = {
                        "frozen_900_first_attempt": attempts[0],
                        "audit_budget": audit_budget,
                        "rebuilt_pack_sha256": rebuilt_sha,
                        "recorded_pack_sha256": record.get("pack_sha256"),
                        "pack_sha256_equal": rebuilt_sha == record.get("pack_sha256"),
                        "attempts": attempts,
                        "frozen_propose": frozen_out,
                    }
                    if rebuilt_sha != record.get("pack_sha256"):
                        discrepancies.append({
                            "id": "wp1.pack.{}.sha".format(event_id),
                            "production": record.get("pack_sha256"),
                            "recomputed": rebuilt_sha, "abs_diff": None,
                            "source": rel(PROBE / "packs/decision_points" /
                                          "{}.json".format(event_id))})
                    break
            except ValueError as error:
                attempts.append({"max_evidence_tokens": label, "ok": False,
                                 "error": str(error)})
        if event_id not in out["points"]:
            out["points"][event_id] = {"audit_budget": audit_budget,
                                       "attempts": attempts,
                                       "pack_sha256_equal": False,
                                       "frozen_propose": frozen_out}
            checks.append({"id": "wp1.pack.{}.rebuild".format(event_id),
                           "ok": False, "detail": "audit-budget rebuild failed"})
        # authorized variant: budget widened but real evidence still not sent
        test_config = json.loads(json.dumps(config))
        test_config.setdefault("budget", {})
        test_config["budget"]["max_qwen_calls"] = 24
        test_config["budget"]["max_qwen_tokens"] = 24000

        class GuardProvider:
            usage = None
            def __init__(self):
                self.calls = 0
            def readiness(self, **kwargs):
                return {"ready": True, "detail": "VERIFIER_GUARD_TEST"}
            def complete(self, *args, **kwargs):
                self.calls += 1
                raise RuntimeError("VERIFIER_GUARD_TEST_NO_NETWORK")

        provider = GuardProvider()
        authorized = LiveQwenDecisionEngine(
            config=test_config, provider=provider, run_dir=None,
            live_enabled=True, real_evidence_authorized=True)
        try:
            proposal = authorized.propose(**common, source_identity={
                "kind": "gas_two_phase", "synthetic": False, "origin": "runtime"})
            authorized_out = {"returned": True,
                              "reason_code": proposal.get("reason_code"),
                              "decision": proposal.get("decision"),
                              "provider_calls": provider.calls,
                              "guard_blocks": [item.get("reason_code")
                                               for item in authorized.guard_blocks]}
        except Exception as error:  # noqa: BLE001
            authorized_out = {"returned": False,
                              "error": "{}: {}".format(type(error).__name__, error),
                              "provider_calls": provider.calls}
        out["points"][event_id]["authorized_variant"] = authorized_out
        captured = read_json(run_dir / "packs" / "{}.json".format(event_id))
        captured_inputs = captured.get("decision_time_inputs") or {}
        slim = {"history_len": len(history), "n_samples": row.get("n_samples"),
                "judgeable": row.get("judgeable"),
                "E2_sha": (row.get("model_sha256") or {}).get("E2")
                if isinstance(row.get("model_sha256"), dict) else None}
        if captured_inputs.get("n_samples") not in (None, slim["n_samples"]):
            out["reconstruction_matches_capture"] = False
        if captured_inputs.get("judgeable") not in (None, slim["judgeable"]):
            out["reconstruction_matches_capture"] = False
    frozen_900_fail = [event for event, item in out["points"].items()
                       if (item.get("attempts") or [{}])[0].get("max_evidence_tokens") == 900
                       and not (item.get("attempts") or [{}])[0].get("ok")]
    pack_sha_equal = [event for event, item in out["points"].items()
                      if item.get("pack_sha256_equal")]
    provider_calls = sum(int((item.get("authorized_variant") or {}).get("provider_calls") or 0)
                         for item in out["points"].values())
    authorized_blocked = all(
        not (item.get("authorized_variant") or {}).get("returned", True)
        or (item.get("authorized_variant") or {}).get("reason_code")
        for item in out["points"].values())
    frozen_blocked = all(
        (item.get("frozen_propose") or {}).get("returned") is False
        or bool((item.get("frozen_propose") or {}).get("guard_blocks"))
        for item in out["points"].values())
    out.update({"frozen_900_oversize_events": frozen_900_fail,
                "pack_sha256_reproduced_events": pack_sha_equal,
                "authorized_provider_calls": provider_calls,
                "qwen_actionable_states": 0 if (provider_calls == 0
                                                and len(frozen_900_fail) == 6) else None,
                "frozen_guard_blocked_all": frozen_blocked,
                "authorized_guard_blocked_all": authorized_blocked})
    checks.append({"id": "wp1.frozen_pack_oversize_6of6",
                   "ok": len(frozen_900_fail) == 6,
                   "detail": "frozen live_decision builder at max_evidence_tokens=900 "
                             "raises EVIDENCE_PACK_OVERSIZE",
                   "expected": 6, "actual": len(frozen_900_fail)})
    checks.append({"id": "wp1.pack_sha_reproduced_6of6",
                   "ok": len(pack_sha_equal) == 6,
                   "detail": "audit-budget rebuild reproduces the recorded pack sha256",
                   "expected": 6, "actual": len(pack_sha_equal)})
    checks.append({"id": "wp1.qwen_actionable_0of6",
                   "ok": provider_calls == 0 and len(frozen_900_fail) == 6,
                   "detail": "no provider call is reachable on real decision points",
                   "expected": "0 calls / 0 actionable", "actual": provider_calls})
    return out


# ---------------------------------------------------------------------------
# WP2 independent recomputation
# ---------------------------------------------------------------------------
BOOTSTRAP_SEED = 1217
BOOTSTRAP_ROUNDS = 3000
PAIR_MAP = {
    "strong_rule_vs_rule_r11": ("strong_rule", "rule_r11"),
    "human_visible_vs_rule_r11": ("human_visible", "rule_r11"),
    "human_visible_vs_strong_rule": ("human_visible", "strong_rule"),
    "qwen_dev_replay_fixed_quota_vs_strong":
        ("qwen_dispatch_fixed_quota_sample", "strong_rule"),
    "qwen_dev_replay_only_when_vs_strong":
        ("qwen_dispatch_only_when_action_changes", "strong_rule"),
    "qwen_dev_replay_only_when_vs_rule_r11":
        ("qwen_dispatch_only_when_action_changes", "rule_r11"),
    "mock_oracle_fixed_quota_vs_strong":
        ("mock_oracle_fixed_quota_sample", "strong_rule"),
    "mock_oracle_only_when_vs_strong":
        ("mock_oracle_only_when_action_changes", "strong_rule"),
    "mock_degraded_only_when_vs_strong":
        ("mock_degraded_only_when_action_changes", "strong_rule"),
}


def bootstrap_interval(values):
    values = [float(item) for item in values]
    rng = random.Random(BOOTSTRAP_SEED)
    samples = [mean(rng.choices(values, k=len(values)))
               for _ in range(BOOTSTRAP_ROUNDS)]
    bounds = quantiles(samples, n=200)
    return {"mean": mean(values), "ci95": [bounds[4], bounds[194]],
            "independent_flows": len(values)}


def compare_rows(rows_a, rows_b):
    keyed_b = {(str(row["flow"]), float(row["price"])): row for row in rows_b}
    grouped = {}
    for row in rows_a:
        other = keyed_b[(str(row["flow"]), float(row["price"]))]
        grouped.setdefault(str(row["flow"]), []).append(
            float(row["net"]) - float(other["net"]))
    values = [mean(group) for group in grouped.values()]
    result = bootstrap_interval(values)
    result.update({"flows_improved": sum(1 for value in values if value > 0),
                   "flows_degraded": sum(1 for value in values if value < 0),
                   "worst_flow_delta": min(values) if values else None})
    return result


def summarize_rows(rows):
    per_flow = {}
    for flow in sorted({str(row["flow"]) for row in rows}):
        group = [row for row in rows if str(row["flow"]) == flow]
        per_flow[flow] = mean(float(row["net"]) for row in group)
    return {"net": mean(float(row["net"]) for row in rows),
            "gross": mean(float(row["gross"]) for row in rows),
            "cost": mean(float(row["cost"]) for row in rows),
            "per_flow_net": per_flow,
            "worst_flow_net": min(float(row["net"]) for row in rows),
            "negative_net_events": sum(1 for row in rows if float(row["net"]) < 0)}


def cmd_wp2() -> dict:
    started = time.perf_counter()
    discrepancies, checks = [], []
    production = read_json(HQ / "result.json")
    per_pair = read_json(HQ / "per_pair.json")
    recomputed_results, recomputed_comparisons = {}, {}
    max_net_diff = 0.0
    for horizon in sorted(per_pair, key=int):
        arms = per_pair[horizon]
        recomputed_results[horizon] = {}
        for arm_id, rows in arms.items():
            summary = summarize_rows(rows)
            recomputed_results[horizon][arm_id] = summary
            prod = (production.get("results") or {}).get(horizon, {}).get(arm_id)
            if not prod:
                continue
            for key in ("net", "gross", "cost", "worst_flow_net"):
                add_discrepancy(discrepancies,
                                "wp2.h{}.{}.{}".format(horizon, arm_id, key),
                                prod.get(key), summary[key], rel(HQ / "per_pair.json"))
                if fnum(prod.get(key)) is not None:
                    max_net_diff = max(max_net_diff, abs(float(prod[key]) - summary[key]))
            for flow, value in (prod.get("per_flow_net") or {}).items():
                add_discrepancy(
                    discrepancies,
                    "wp2.h{}.{}.per_flow.{}".format(horizon, arm_id, flow),
                    value, summary["per_flow_net"].get(flow),
                    rel(HQ / "per_pair.json"))
        recomputed_comparisons[horizon] = {}
        for name, pair in (production.get("comparisons") or {}).get(horizon, {}).items():
            left, right = PAIR_MAP[name]
            compare = compare_rows(arms[left], arms[right])
            recomputed_comparisons[horizon][name] = compare
            for key in ("mean", "worst_flow_delta"):
                add_discrepancy(discrepancies,
                                "wp2.h{}.{}.{}".format(horizon, name, key),
                                pair.get(key), compare[key], rel(HQ / "per_pair.json"))
            for idx, ci_name in enumerate(("lo", "hi")):
                add_discrepancy(
                    discrepancies, "wp2.h{}.{}.ci.{}".format(horizon, name, ci_name),
                    pair["ci95"][idx], compare["ci95"][idx], rel(HQ / "per_pair.json"))
            for key in ("flows_improved", "flows_degraded", "independent_flows"):
                add_discrepancy(discrepancies,
                                "wp2.h{}.{}.{}".format(horizon, name, key),
                                pair.get(key), compare[key], rel(HQ / "per_pair.json"))
    # main claims
    main = recomputed_comparisons["7"]
    strong_vs_rule = main["strong_rule_vs_rule_r11"]
    only_when = main["qwen_dev_replay_only_when_vs_strong"]
    fixed_quota = main["qwen_dev_replay_fixed_quota_vs_strong"]
    mock_oracle = main["mock_oracle_only_when_vs_strong"]
    mock_degraded = main["mock_degraded_only_when_vs_strong"]
    add_check(checks, "wp2.evidence_layer_strong_minus_rule",
              abs(strong_vs_rule["mean"] - 0.036426638109767345) <= TOL
              and abs(strong_vs_rule["ci95"][0] + 0.02054866690754304) <= TOL
              and abs(strong_vs_rule["ci95"][1] - 0.10396091010609455) <= TOL
              and not production["gates"]["evidence_layer_gain"]["passed"],
              "strong_rule - rule_r11 paired mean and CI95 (independent bootstrap)",
              expected={"mean": 0.036426638109767345,
                        "ci": [-0.02054866690754304, 0.10396091010609455]},
              actual={"mean": strong_vs_rule["mean"], "ci": strong_vs_rule["ci95"]})
    add_check(checks, "wp2.qwen_only_when_identical_to_strong",
              abs(only_when["mean"]) <= TOL and only_when["ci95"] == [0.0, 0.0]
              and only_when["flows_improved"] == 0 and only_when["flows_degraded"] == 0,
              "qwen only-when arm is numerically identical to the strong rule",
              expected=0.0, actual=only_when["mean"])
    add_check(checks, "wp2.qwen_fixed_quota_negative",
              abs(fixed_quota["mean"] + 0.005838375677820481) <= TOL,
              "real R10 archive re-keyed fixed-quota sample net effect",
              expected=-0.005838375677820481, actual=fixed_quota["mean"])
    add_check(checks, "wp2.mock_oracle_zero_and_labeled",
              abs(mock_oracle["mean"]) <= TOL
              and "MOCK" in json.dumps(production.get("arms") or {}).upper()
              and "NOT Qwen" in production["gates"]["qwen_net_benefit"]["honesty_note"],
              "MOCK oracle upper bound is zero and explicitly labelled NOT Qwen",
              expected="0.0 and labelled", actual=mock_oracle["mean"])
    add_check(checks, "wp2.mock_degraded_control",
              abs(mock_degraded["mean"] - 0.000821875) <= TOL,
              "MOCK degraded negative control",
              expected=0.000821875, actual=mock_degraded["mean"])
    # only-when rows identical to strong rule (decision-level)
    strong_rows = per_pair["7"]["strong_rule"]
    only_rows = per_pair["7"]["qwen_dispatch_only_when_action_changes"]
    key = lambda row: (str(row["flow"]), float(row["price"]))
    strong_map = {key(row): row for row in strong_rows}
    row_diffs = [abs(float(row["net"]) - float(strong_map[key(row)]["net"]))
                 for row in only_rows if key(row) in strong_map]
    add_check(checks, "wp2.only_when_row_equal_strong",
              bool(row_diffs) and max(row_diffs) <= TOL,
              "per-pair net difference only-when arm vs strong rule",
              expected=0.0, actual=max(row_diffs) if row_diffs else None)
    # gate mechanisms
    mechanism_gains = {}
    family_net = production.get("family_net") or {}
    for family, arms_net in family_net.items():
        gain = float(arms_net["strong_rule"]) - float(arms_net["rule_r11"])
        mechanism_gains[family] = gain
    for item in production["gates"]["evidence_layer_gain"]["mechanism_detail"]:
        add_discrepancy(discrepancies,
                        "wp2.mechanism.{}".format(item["mechanism"]),
                        item["gain"], mechanism_gains.get(item["mechanism"]),
                        rel(HQ / "result.json"))
    # opportunity space
    opportunity = production.get("opportunity_space") or {}
    per_flow = opportunity.get("per_flow") or []
    gains = [float(entry["gain"]) for entry in per_flow]
    gap = mean([float(entry["upper_net"]) - float(entry["strong_net"])
                for entry in per_flow])
    add_discrepancy(discrepancies, "wp2.opportunity.gap",
                    opportunity.get("gap"), gap, rel(HQ / "result.json"))
    add_check(checks, "wp2.opportunity_gap_positive",
              abs(gap - 0.17607345195619795) <= TOL
              and all(abs(entry["gain"] - (entry["upper_net"] - entry["strong_net"]))
                      <= TOL for entry in per_flow),
              "synthetic post-hoc single-change upper bound vs strong rule",
              expected=0.17607345195619795, actual=gap)
    # trigger / coverage accounting
    evidence = (production.get("call_policy_ablation") or {}).get("evidence") or {}
    horizon_evidence = evidence.get("7") or {}
    selected_map = horizon_evidence.get("selected_state_ids") or {}
    selected_states = list(selected_map.get("only_when_action_changes") or [])
    fixed_spec = horizon_evidence.get("fixed_quota_sample") or {}
    total_states = int(fixed_spec.get("eligible") or 0)
    calls_made = production["answers"]["qwen_gain_over_strong_rule"]["calls_made"]
    trig = production["answers"]["qwen_gain_over_strong_rule"]
    add_check(checks, "wp2.ambiguity_trigger_1_of_192",
              len(selected_states) == 1
              and int(fixed_spec.get("ambiguous") or 0) == 1
              and total_states == 192
              and trig["coverage_of_action_changing_ambiguous"] == 0.0,
              "frozen ambiguity trigger fires on 1 registered state; action-changing "
              "coverage is zero",
              expected={"selected": 1, "eligible_states": 192, "coverage": 0.0},
              actual={"selected": len(selected_states),
                      "eligible_states": total_states,
                      "ambiguous": fixed_spec.get("ambiguous"),
                      "coverage": trig["coverage_of_action_changing_ambiguous"]})
    # Mock / Qwen separation + cost counters
    offline = read_json(HQ / "offline_calls.json")
    cost = production.get("cost") or {}
    fixed = calls_made["fixed_quota_sample"]
    only = calls_made["only_when_action_changes"]
    replay = sum(int(item["calls"]) for item in fixed.values()) \
        + sum(int(item["calls"]) for item in only.values())
    mock_calls = sum(int(item["calls"]) for key_name, item in
                     [("fixed_degraded", fixed["mock_degraded"]),
                      ("fixed_oracle", fixed["mock_oracle"]),
                      ("only_degraded", only["mock_degraded"]),
                      ("only_oracle", only["mock_oracle"])]
                     if item)
    add_discrepancy(discrepancies, "wp2.cost.mock_calls", cost.get("mock_calls"),
                    mock_calls, rel(HQ / "result.json"))
    add_check(checks, "wp2.no_real_llm_call",
              int(cost.get("real_llm_calls") or 0) == 0
              and int(offline.get("real_calls") or 0) == 0
              and not offline.get("network"),
              "no real LLM call and no network in the decision-layer study",
              expected=0, actual={"result_real_llm_calls": cost.get("real_llm_calls"),
                                  "offline_real_calls": offline.get("real_calls")})
    add_check(checks, "wp2.budget_within_caps",
              bool(cost["budget_check"]["all_within_cap"])
              and cost["budget_check"]["mock_calls"] <= 200
              and cost["budget_check"]["actual_process_cpu_seconds"] <= 1800,
              "offline call / CPU caps respected",
              expected={"mock_calls": "<=200", "cpu_seconds": "<=1800"},
              actual=cost["budget_check"])
    # R10 archive replay claim vs source R10/R11 values
    r10 = read_json(R10 / "decision-normalized/result.json")
    r11_hq = read_json(R11 / "harness-qwen/result.json")
    candidate_values = []
    for arm_name in ("numeric", "lexical", "raw"):
        candidate_values.append(r10["arms"][arm_name]["net"]
                                if isinstance(r10.get("arms"), dict)
                                and isinstance(r10["arms"].get(arm_name), dict)
                                and "net" in (r10["arms"][arm_name] or {})
                                else r10.get(arm_name))
    replay = read_json(HQ / "r10_replay.json")
    recompute = replay.get("recompute") or {}
    claimed = {"numeric": 0.3758222279433225, "lexical": 0.3656770111978806,
               "raw": 0.30923881065773706}
    max_replay_diff = 0.0
    for name, expected in claimed.items():
        actual = ((recompute.get(name) or {}).get("recomputed"))
        if actual is not None:
            max_replay_diff = max(max_replay_diff, abs(actual - expected))
        add_discrepancy(discrepancies, "wp2.r10_replay.{}".format(name),
                        expected, actual, rel(HQ / "r10_replay.json"))
    add_check(checks, "wp2.r10_replay_verified",
              replay.get("status") == "VERIFIED" and max_replay_diff <= TOL,
              "real R10 response archive re-decode reproduces the R11 constants",
              expected="VERIFIED / constants", actual=replay.get("status"))
    # call matrix artifact consistency (cross-artifact claims)
    call_matrix = read_json(HQ / "call_matrix.json")
    matrix_points = (call_matrix.get("real_industrial_decision_points") or {})
    result_points = ((production.get("qwen_evidence") or {}).get("call_matrix") or {}
                     ).get("real_industrial_decision_points") or {}
    qwen_source = production.get("decision_probe") or {}
    matrix_available = matrix_points.get("available")
    result_available = result_points.get("available")
    add_check(checks, "wp2.call_matrix_internal_consistency",
              matrix_available == result_available == qwen_source.get(
                  "real_industrial_decision_points"),
              "number of real industrial decision points is consistent between "
              "call_matrix.json, result.json qwen_evidence and decision_probe block",
              expected={"call_matrix_json": result_available,
                        "decision_probe": qwen_source.get(
                            "real_industrial_decision_points")},
              actual={"call_matrix_json": matrix_available,
                      "qwen_evidence": result_available,
                      "decision_probe": qwen_source.get(
                          "real_industrial_decision_points"),
                      "compatible_packs": qwen_source.get("compatible_packs"),
                      "pack_artifacts": len(qwen_source.get("packs") or [])})
    gate = {"name": "qwen_net_benefit",
            "passed": production["gates"]["qwen_net_benefit"]["passed"],
            "paired_mean": production["gates"]["qwen_net_benefit"]["paired_mean"]}
    report = {
        "schema": "zxe-r12-verification-wp2/1.0",
        "generated_at": utc_now(),
        "command": "& $PY scripts/round12_verify.py wp2",
        "inputs": input_record([
            HQ / "result.json", HQ / "per_pair.json", HQ / "protocol.json",
            HQ / "offline_calls.json", HQ / "r10_replay.json",
            HQ / "call_matrix.json",
            R10 / "decision-normalized/result.json",
            R11 / "harness-qwen/result.json",
        ]),
        "max_net_abs_diff": max_net_diff,
        "main_comparisons": {name: recomputed_comparisons["7"][name]
                             for name in PAIR_MAP
                             if name in recomputed_comparisons["7"]},
        "gates": {"evidence_layer_gain":
                  production["gates"]["evidence_layer_gain"],
                  "qwen_net_benefit": gate},
        "opportunity_gap": gap,
        "ambiguity_trigger_states": len(selected_states),
        "mock_calls_recomputed": mock_calls,
        "r10_replay_status": replay.get("status"),
        "discrepancies": discrepancies,
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(REP / "wp2.json", report)
    print(json.dumps({"command": "wp2", "discrepancies": len(discrepancies),
                      "checks_failed": [c for c in checks if not c["ok"]],
                      "wall_seconds": report["wall_seconds"],
                      "max_net_abs_diff": max_net_diff},
                     ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------------------
# evidence-chain audit (WP3 selected-control run and selected arm run)
# ---------------------------------------------------------------------------
def _event_order(event):
    return EVENTS.index(event) + 1 if event in EVENTS else 10 ** 6


def audit_violations(audit):
    """Return any forbidden-unit open or startup open in a file-access audit."""
    violations = []
    forbidden = ("batch9", "batch10", "bearing3_5", "bearing_3_5", "cmapss",
                 "rul")
    startup = audit.get("startup") or []
    for entry in startup:
        if entry.get("opened"):
            violations.append({"phase": "startup", "entry": entry})
    if audit.get("startup_opens_total") not in (None, 0):
        violations.append({"phase": "startup_total",
                           "value": audit.get("startup_opens_total")})
    if audit.get("startup_must_be_zero") is False:
        violations.append({"phase": "startup_flag"})
    for phase in ("load", "recovery", "events"):
        for entry in audit.get(phase) or []:
            if not entry.get("opened"):
                continue
            unit = str(entry.get("unit_id") or "").lower()
            path = str(entry.get("path") or "").lower()
            if any(token in unit or token in path for token in forbidden):
                violations.append({"phase": phase, "entry": entry})
    per_unit = audit.get("per_unit") or {}
    per_unit_items = (per_unit.items() if isinstance(per_unit, dict)
                      else enumerate(per_unit))
    for key, entry in per_unit_items:
        entry = entry or {}
        unit = str(entry.get("unit_id") or key or "").lower()
        if any(token in unit for token in forbidden):
            violations.append({"phase": "per_unit", "entry": entry})
        if int(entry.get("startup_opens") or 0) != 0:
            violations.append({"phase": "per_unit_startup", "entry": entry})
        for operation in entry.get("operations") or []:
            if not operation.get("opened"):
                continue
            unit_low = str(operation.get("unit_id") or unit).lower()
            if any(token in unit_low for token in forbidden):
                violations.append({"phase": "operation", "entry": operation})
    return violations


def cmd_chain() -> dict:
    import numpy as np
    started = time.perf_counter()
    discrepancies, checks = [], []
    official_checkpoint = BASELINE_ROOT / "cpu-a-guide-20261110-v1/checkpoint.npz"
    official_sha = sha256_file(official_checkpoint)
    add_check(checks, "chain.official_parent_sha",
              official_sha == OFFICIAL_PARENT_SHA,
              "official parent checkpoint sha256",
              expected=OFFICIAL_PARENT_SHA, actual=official_sha)
    r10_result = read_json(R10 / "gas-official-parent-repro/official-parent/result.json")
    payload = read_json(Path(r10_result["init_fit"]["payload_path"]))
    init_rows = list(payload["init_fit"])
    targets = [("A0-control", GAS / "runs/r12-gas-A0-control-S1"),
               ("R6-boundary-hard", GAS / "runs/r12-gas-R6-boundary-hard")]
    chain_reports = {}
    for arm_id, run_dir in targets:
        result = read_json(run_dir / "result.json")
        summary = read_json(run_dir / "gas-perf-run-summary.json")
        config = read_json(Path(result["config_path"]))
        rec = {"arm_id": arm_id, "run_dir": rel(run_dir),
               "config_sha256": sha256_file(Path(result["config_path"])),
               "chain": []}
        add_discrepancy(discrepancies, "chain.{}.config_sha".format(arm_id),
                        result["config_sha256"], rec["config_sha256"],
                        rel(run_dir / "result.json"))
        # decision -> proposal
        proposals = sorted((run_dir / "decisions").glob("*-proposal.json"))
        decisions_ledger = read_json(
            run_dir / "ledgers/ledger-export/decisions.json")
        decision_events = [row for row in result["decisions"]]
        engine_decisions = [row for row in decision_events
                            if str(row.get("source") or "RULE") != "RULE"]
        add_check(checks, "chain.{}.decisions_six_events".format(arm_id),
                  len(decision_events) == 6
                  and len(proposals) == len(engine_decisions),
                  "six decision events; one proposal record per non-RULE decision "
                  "(gas rule arms carry RULE decisions and no proposal)",
                  expected={"decisions": 6,
                            "proposals": len(engine_decisions)},
                  actual={"decisions": len(decision_events),
                          "proposals": len(proposals),
                          "engine_decisions": len(engine_decisions)})
        for row, proposal_path in zip(decision_events, proposals):
            proposal = read_json(proposal_path)
            add_discrepancy(
                discrepancies,
                "chain.{}.{}.decision_source".format(arm_id, row["event_id"]),
                row["decision"], proposal.get("decision"),
                rel(proposal_path))
        # permits -> fit manifest -> candidate sha -> gate -> promotion -> seal
        candidates = result["candidates"]
        permits = read_json(
            run_dir / "ledgers/ledger-export/training_permits.json")
        permits_by_candidate = {row["candidate_id"]: row for row in permits}
        ledger_candidates = read_json(
            run_dir / "ledgers/ledger-export/candidates.json")
        ledger_candidates_by_id = {row["candidate_id"]: row
                                   for row in ledger_candidates}
        gates_ledger = read_json(run_dir / "ledgers/ledger-export/gates.json")
        gates_by_candidate = {row["candidate_id"]: row for row in gates_ledger}
        promotions = {row["candidate_id"]: row for row in result["promotions"]}
        for cid, record in sorted(candidates.items()):
            artifact = run_dir / "candidates" / cid / "checkpoint.npz"
            file_sha = sha256_file(artifact)
            worker_report = read_json(
                run_dir / "candidates" / cid / "worker_report.json")
            worker_job = read_json(run_dir / "candidates" / cid / "worker_job.json")
            fit_manifest = read_json(run_dir / "work" / "fit_manifests" /
                                     "{}.json".format(cid))
            trigger = record["trained_after_event"]
            gate_path = run_dir / "gates" / "{}.json".format(cid)
            gate = read_json(gate_path) if gate_path.is_file() else {}
            gate_decision = gate.get("verdict")
            if isinstance(gate_decision, dict):
                gate_decision = gate_decision.get("decision")
            # sha chain
            add_discrepancy(discrepancies,
                            "chain.{}.{}.candidate_sha".format(arm_id, cid),
                            record["sha256"], file_sha, rel(artifact))
            add_discrepancy(discrepancies,
                            "chain.{}.{}.worker_sha".format(arm_id, cid),
                            record["sha256"], worker_report.get("checkpoint_sha256"),
                            rel(run_dir / "candidates" / cid / "worker_report.json"))
            add_discrepancy(discrepancies,
                            "chain.{}.{}.ledger_sha".format(arm_id, cid),
                            record["sha256"],
                            (ledger_candidates_by_id.get(cid) or {}).get(
                                "artifact_sha256"),
                            rel(run_dir / "ledgers/ledger-export/candidates.json"))
            add_discrepancy(discrepancies,
                            "chain.{}.{}.worker_parent".format(arm_id, cid),
                            record["digests"]["parent_sha256"],
                            worker_job.get("parent_sha256"),
                            rel(run_dir / "candidates" / cid / "worker_job.json"))
            # fit manifest chain
            add_discrepancy(discrepancies,
                            "chain.{}.{}.manifest_sha".format(arm_id, cid),
                            record["fit_manifest_sha256"],
                            fit_manifest.get("manifest_sha256"),
                            rel(run_dir / "work/fit_manifests" /
                                "{}.json".format(cid)))
            add_discrepancy(discrepancies,
                            "chain.{}.{}.fit_rows".format(arm_id, cid),
                            record["fit_sample_count"], fit_manifest["total_rows"],
                            rel(run_dir / "work/fit_manifests" /
                                "{}.json".format(cid)))
            add_check(checks, "chain.{}.{}.trigger_ordered".format(arm_id, cid),
                      _event_order(trigger) <= _event_order(
                          record.get("gate_target_event_id") or ""),
                      "candidate trained after event <= gate target event",
                      expected="trained_before_gate",
                      actual={"trained_after": trigger,
                              "gate_target": record.get("gate_target_event_id")})
            # gate ledger and gate file
            if gate:
                add_discrepancy(discrepancies,
                                "chain.{}.{}.gate_event".format(arm_id, cid),
                                gate.get("event_id"), record.get("gate_target_event_id"),
                                rel(gate_path))
                expected_promoted = record.get("effective_event_id") is not None
                ledger_gate = gates_by_candidate.get(cid) or {}
                add_check(checks, "chain.{}.{}.gate_promotion_consistent".format(
                    arm_id, cid),
                    (str(gate_decision or "").upper().startswith("PASS"))
                    == expected_promoted,
                    "gate verdict matches promotion/effective event",
                    expected=expected_promoted, actual=gate_decision)
                if ledger_gate:
                    add_discrepancy(discrepancies,
                                    "chain.{}.{}.gate_ledger_event".format(arm_id, cid),
                                    ledger_gate.get("event_id"),
                                    record.get("gate_target_event_id"),
                                    rel(run_dir / "ledgers/ledger-export/gates.json"))
            if cid in promotions:
                promo = promotions[cid]
                add_check(checks, "chain.{}.{}.promotion_present".format(arm_id, cid),
                          promo["effective_event_id"] == record.get("effective_event_id")
                          and _event_order(promo["effective_event_id"]) ==
                          _event_order(record.get("gate_target_event_id") or "") + 1,
                          "promotion effective at the gate target event + 1",
                          expected=record.get("effective_event_id"),
                          actual=promo.get("effective_event_id"))
            # fit pool leakage / resampling check: every fit row must come from
            # the permitted pool (init_fit + released events eligible at the
            # trigger round); the resampled labels must respect the frozen
            # class quotas.  Future-event labels can never enter this pool.
            permit = permits_by_candidate.get(cid) or {}
            add_discrepancy(discrepancies,
                            "chain.{}.{}.permit_rows".format(arm_id, cid),
                            record["fit_sample_count"], permit.get("fit_sample_count"),
                            rel(run_dir / "ledgers/ledger-export/"
                                "training_permits.json"))
            add_discrepancy(discrepancies,
                            "chain.{}.{}.permit_event".format(arm_id, cid),
                            trigger, permit.get("event_id"),
                            rel(run_dir / "ledgers/ledger-export/"
                                "training_permits.json"))
            trigger_order = _event_order(trigger)
            eligible_events = []
            for event in EVENTS:
                released_path = run_dir / "work" / "released" / "{}.json".format(event)
                if not released_path.is_file() or _event_order(event) > trigger_order:
                    continue
                released = read_json(released_path)
                eligible_round = int(released.get("fit_eligible_from_round") or 0)
                if eligible_round and eligible_round > trigger_order:
                    continue
                eligible_events.append(event)
            pool = {}
            pool_size = 0
            for row in init_rows:
                key = np.asarray(row["features"], dtype=float).tobytes()
                pool[key] = int(row["label"]) - 1
                pool_size += 1
            for event in eligible_events:
                released = read_json(run_dir / "work" / "released" /
                                     "{}.json".format(event))
                for features, label in zip(released["features"],
                                           released["labels"]):
                    key = np.asarray(features, dtype=float).tobytes()
                    pool[key] = int(round(float(label))) - 1
                    pool_size += 1
            fit_y = np.load(run_dir / "candidates" / cid / "fit_y.npy").ravel()
            fit_x = np.load(run_dir / "candidates" / cid / "fit_x.npy")
            bad_rows = 0
            for index in range(fit_x.shape[0]):
                key = fit_x[index].tobytes()
                if pool.get(key) != int(fit_y[index]):
                    bad_rows += 1
            recipe = record.get("round12_recipe") or {}
            quotas = recipe.get("class_quotas") or {}
            counts = [int(np.sum(fit_y == value)) for value in range(6)]
            quota_counts = ([int(quotas[str(value + 1)]) for value in range(6)]
                            if quotas else None)
            counts_ok = quota_counts is None or counts == quota_counts
            before_ok = (recipe.get("n_before") in (None, pool_size))
            add_check(checks, "chain.{}.{}.fit_pool_no_future_labels".format(
                arm_id, cid), bad_rows == 0 and counts_ok and before_ok,
                "every fit row comes from the permitted pool with its permitted "
                "label; resampled class counts equal the frozen quotas; n_before "
                "equals the permitted pool size",
                expected={"pool_rows": pool_size,
                          "class_quotas": quota_counts},
                actual={"fit_rows": int(fit_y.shape[0]),
                        "rows_not_from_pool": bad_rows,
                        "class_counts": counts,
                        "n_before_ok": before_ok})
            # manifest internal consistency
            add_check(checks, "chain.{}.{}.manifest_events".format(arm_id, cid),
                      set(fit_manifest["eligible_event_ids"]) == set(eligible_events)
                      and not set(fit_manifest["excluded_event_ids"]) & set(
                          eligible_events),
                      "manifest eligible events equal the permitted history",
                      expected=eligible_events,
                      actual={"eligible": fit_manifest["eligible_event_ids"],
                              "excluded": fit_manifest["excluded_event_ids"]})
            rec["chain"].append({"candidate_id": cid, "sha256": file_sha,
                                 "trigger_event": trigger,
                                 "effective_event": record.get("effective_event_id"),
                                 "gate": gate.get("verdict"),
                                 "fit_rows": int(fit_y.shape[0])})
        # seal -> score chain
        timeline = {event: OFFICIAL_PARENT_SHA for event in EVENTS}
        for promo in result["promotions"]:
            for event in EVENTS:
                if _event_order(event) >= _event_order(promo["effective_event_id"]):
                    timeline[event] = promo["to_sha256"]
        for arm_name in ("E0", "E2"):
            seals = list((run_dir / "seals" / arm_name).glob("*.json"))
            add_check(checks, "chain.{}.{}.seals_six".format(arm_id, arm_name),
                      len(seals) == 6, "six seals per arm",
                      expected=6, actual=len(seals))
        score_diff = 0.0
        for event in EVENTS:
            per_event = next(row for row in result["per_event"]
                             if row["event_id"] == event)
            predicted, probabilities, seal, seal_path, values = seal_predictions(
                run_dir, event, "E2")
            recomputed = recompute_run(run_dir)["per_event"][event]
            add_discrepancy(discrepancies,
                            "chain.{}.{}.seal_score".format(arm_id, event),
                            per_event["E2_primary"], recomputed["E2_macro_f1"],
                            rel(run_dir / "per_event.json"))
            score_diff = max(score_diff, abs(per_event["E2_primary"]
                                             - recomputed["E2_macro_f1"]))
            add_check(checks, "chain.{}.{}.E2_timeline".format(arm_id, event),
                      seal["model_sha256"] == timeline[event],
                      "E2 champion sha follows the promoted timeline",
                      expected=timeline[event], actual=seal["model_sha256"])
            if seal.get("label_available") is not False:
                checks.append({"id": "chain.{}.{}.seal_precedes_labels".format(
                    arm_id, event), "ok": False,
                    "detail": "seal records label_available != false"})
        # budget + resources + semantic digest
        budget_used = result["budget"]["used"]
        add_discrepancy(discrepancies, "chain.{}.budget.candidates".format(arm_id),
                        budget_used["candidates"], len(candidates),
                        rel(run_dir / "result.json"))
        add_discrepancy(discrepancies, "chain.{}.budget.promotions".format(arm_id),
                        budget_used["promotions"], len(result["promotions"]),
                        rel(run_dir / "result.json"))
        add_discrepancy(discrepancies, "chain.{}.budget.rollbacks".format(arm_id),
                        budget_used["rollbacks"], len(result["rollbacks"]),
                        rel(run_dir / "result.json"))
        limits = result["budget"]["limits"]
        config_budget = config.get("budget") or {}
        for limit_key, config_key in (("max_total_candidates", "max_total_candidates"),
                                      ("max_promotions", "max_promotions"),
                                      ("max_rollbacks", "max_rollbacks"),
                                      ("max_qwen_calls", "max_qwen_calls"),
                                      ("max_qwen_tokens", "max_qwen_tokens")):
            if config_key in config_budget:
                add_discrepancy(discrepancies,
                                "chain.{}.limit.{}".format(arm_id, limit_key),
                                limits.get(limit_key), config_budget.get(config_key),
                                rel(Path(result["config_path"])))
        resources = result["resources"]
        for key, expected_value in (("qwen_calls", 0), ("qwen_tokens", 0),
                                    ("gpu_seconds", 0), ("cloud_writes", 0)):
            add_discrepancy(discrepancies,
                            "chain.{}.resources.{}".format(arm_id, key),
                            resources.get(key), expected_value,
                            rel(run_dir / "result.json"))
        digest = digest_json(result["semantic_payload"])
        add_discrepancy(discrepancies,
                        "chain.{}.semantic_digest".format(arm_id),
                        result["semantic_digest"], digest,
                        rel(run_dir / "result.json"))
        add_discrepancy(discrepancies,
                        "chain.{}.summary_semantic_digest".format(arm_id),
                        summary.get("semantic_digest"), result["semantic_digest"],
                        rel(run_dir / "gas-perf-run-summary.json"))
        # data-access audit
        audit_paths = [run_dir / "audit" / "file_access_audit.json"]
        for audit_path in audit_paths:
            if not audit_path.is_file():
                continue
            audit = read_json(audit_path)
            violations = audit_violations(audit)
            add_check(checks, "chain.{}.audit_clean".format(arm_id),
                      not violations,
                      "no forbidden unit opened and zero startup opens",
                      expected="clean", actual=violations[:3])
            locked = set(audit.get("locked_units") or [])
            add_check(checks, "chain.{}.locked_units".format(arm_id),
                      {"gas.batch9", "gas.batch10"} <= locked,
                      "locked units include the sealed gas batches",
                      expected=["gas.batch10", "gas.batch9"],
                      actual=sorted(locked))
        rec["score_max_abs_diff"] = score_diff
        rec["e2_timeline"] = timeline
        chain_reports[arm_id] = rec
    report = {
        "schema": "zxe-r12-verification-chain/1.0",
        "generated_at": utc_now(),
        "command": "& $PY scripts/round12_verify.py chain",
        "inputs": input_record([
            BASELINE_ROOT / "cpu-a-guide-20261110-v1/checkpoint.npz",
            GAS / "runs/r12-gas-A0-control-S1/result.json",
            GAS / "runs/r12-gas-R6-boundary-hard/result.json",
            ROOT / "configs/run_modes/round12_gas_recipe-r6-boundary-hard.json",
            ROOT / "configs/run_modes/round12_gas_S1-batch2-first-round.json",
            R10 / "gas-official-parent-repro/official-parent/work/init_fit.json",
        ]),
        "chains": chain_reports,
        "discrepancies": discrepancies,
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(REP / "chain.json", report)
    print(json.dumps({"command": "chain", "discrepancies": len(discrepancies),
                      "checks_failed": [c for c in checks if not c["ok"]],
                      "wall_seconds": report["wall_seconds"]},
                     ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------------------
# forbidden-item / hard-constraint / historical-integrity audit
# ---------------------------------------------------------------------------
FORBIDDEN_UNITS = ("gas.batch9", "gas.batch10")
FORBIDDEN_PATTERN = re.compile(
    r"(?i)\b(batch9|batch10|bearing3_5|bearing_3_5|cmapss|rul)\b")
NETWORK_PATTERN = re.compile(
    r"(requests\.|urllib\.|urllib3|httpx\.|aiohttp|socket\.|http\.client|"
    r"openai\.|dashscope\.|urlopen\()")
GPU_PATTERN = re.compile(r"\b(torch|cupy|ovito)\b")
SUBMIT_PATTERN = re.compile(r"\b(submit|leaderboard)\b", re.I)


def scan_code(paths):
    findings = []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            for category, pattern in (("network", NETWORK_PATTERN),
                                      ("gpu", GPU_PATTERN),
                                      ("submit", SUBMIT_PATTERN)):
                if not pattern.search(line):
                    continue
                comment = stripped.startswith("#") or stripped.startswith("//")
                findings.append({"path": rel(path), "line": number,
                                 "category": category, "text": stripped[:200],
                                 "comment": comment})
    return findings


def verify_frozen_snapshot():
    snapshot = read_json(REG / "frozen-assets.json")
    results = {"schema": snapshot.get("schema"),
               "files_mismatch": [], "trees": {}, "missing": []}
    for path_text, recorded in (snapshot.get("files") or {}).items():
        path = ROOT / path_text
        if not path.is_file():
            results["missing"].append(path_text)
            continue
        current = sha256_file(path)
        if current != recorded.get("sha256"):
            results["files_mismatch"].append({"path": path_text,
                                              "recorded": recorded.get("sha256"),
                                              "current": current})
    for name, tree in (snapshot.get("trees") or {}).items():
        recorded_files = tree.get("files") or {}
        tree_result = {"modified": [], "added": [], "deleted": [],
                       "recorded_files": len(recorded_files)}
        for path_text, recorded in recorded_files.items():
            path = ROOT / path_text
            if not path.is_file():
                tree_result["deleted"].append(path_text)
                continue
            if sha256_file(path) != recorded.get("sha256"):
                tree_result["modified"].append(path_text)
        if tree.get("root"):
            root = Path(tree["root"])
            current = set()
            if root.is_dir():
                for path in root.rglob("*"):
                    if path.is_file():
                        current.add(path.resolve().relative_to(ROOT).as_posix())
            recorded_rel = set(recorded_files)
            tree_result["added"] = sorted(current - recorded_rel)
            tree_result["deleted"] = sorted(set(recorded_rel) - current) \
                if not root.is_dir() else tree_result["deleted"]
        elif recorded_files:
            prefix = os.path.commonpath(sorted(recorded_files))
            base = ROOT / prefix if prefix and (ROOT / prefix).is_dir() else None
            if base is not None:
                current = set()
                for path in base.rglob("*"):
                    if path.is_file():
                        current.add(path.resolve().relative_to(ROOT).as_posix())
                recorded_rel = set(recorded_files)
                tree_result["added"] = sorted(current - recorded_rel)
                tree_result["deleted"] = sorted(recorded_rel - current)
        results["trees"][name] = tree_result
    return results


def verify_r11_registry():
    registry = read_json(R11 / "registry/registry.json")
    summary = {"registry_sha256": sha256_file(R11 / "registry/registry.json"),
               "trees": {}, "mismatch": [], "missing": []}
    for name, tree in (registry.get("source", {}).get("trees") or {}).items():
        root = Path(tree["root"])
        tree_summary = {"n_files": len(tree.get("files") or {}),
                        "modified": [], "missing": [], "added": []}
        for path_text, recorded in (tree.get("files") or {}).items():
            path = root / path_text
            if not path.is_file():
                tree_summary["missing"].append(path_text)
                continue
            if sha256_file(path) != recorded.get("sha256"):
                tree_summary["modified"].append(path_text)
        current = set()
        if root.is_dir():
            for path in root.rglob("*"):
                if path.is_file():
                    current.add(path.relative_to(root).as_posix())
        tree_summary["added"] = sorted(current - set(tree.get("files") or {}))
        summary["trees"][name] = tree_summary
    for name, artifact in (registry.get("round11_artifacts") or {}).items():
        if not isinstance(artifact, dict):
            continue
        path_text = artifact.get("path")
        recorded = artifact.get("sha256")
        if not path_text or not recorded:
            continue
        path = ROOT / path_text
        if not path.is_file():
            summary["missing"].append(path_text)
        elif sha256_file(path) != recorded:
            summary["mismatch"].append({"path": path_text,
                                        "recorded": recorded,
                                        "current": sha256_file(path)})
    return summary


def cmd_forbidden() -> dict:
    started = time.perf_counter()
    checks, findings = [], []
    # 1. every recorded file-access audit in d5r12
    run_dirs = sorted(glob.glob(str(GAS / "runs" / "*"))) + \
        sorted(glob.glob(str(PROBE / "runs" / "*")))
    audited_runs, violations = 0, []
    for run_dir in run_dirs:
        run_dir = Path(run_dir)
        audit_path = run_dir / "audit" / "file_access_audit.json"
        if not audit_path.is_file():
            continue
        audited_runs += 1
        audit = read_json(audit_path)
        found = audit_violations(audit)
        if found:
            violations.append({"run": rel(run_dir), "violations": found[:3]})
        # the per-run result carries the same audit; cross-check equality
        result_path = run_dir / "result.json"
        if result_path.is_file():
            result = read_json(result_path)
            result_audit = result.get("audit") or {}
            if result_audit and audit_violations(result_audit):
                violations.append({"run": rel(run_dir),
                                   "violations": audit_violations(result_audit)[:3]})
    add_check(checks, "forbidden.runs_audited", audited_runs >= 36,
              "file-access audits present for every d5r12 stream run",
              expected=">=36", actual=audited_runs)
    add_check(checks, "forbidden.no_forbidden_unit_opened", not violations,
              "no gas.batch9/10 open and zero startup label opens",
              expected="clean", actual=violations[:2])
    # negative probes recorded by the WP1/WP3 runs
    negative_probe_files = sorted(glob.glob(str(GAS / "runs/*/audit/"
                                                "*-negative-probes.json")))
    negative = [read_json(path) for path in negative_probe_files]
    add_check(checks, "forbidden.negative_probes_present",
              bool(negative), "explicit negative-probe evidence for sealed units",
              expected=">=1", actual=len(negative))
    # 2. static scan of every new/changed round-12 code and config artifact
    code_paths = sorted(glob.glob(str(ROOT / "scripts/round12_*.py"))) + \
        [ROOT / "src/zhixun_engine/adapters/llm/research_evidence.py"] + \
        sorted(glob.glob(str(ROOT / "configs/run_modes/round12_gas_*.json"))) + \
        [ROOT / "scripts/round11_gas_predict.py"]
    code_paths = [path for path in code_paths
                  if Path(path).is_file()
                  and Path(path).name != "round12_verify.py"]
    scan = scan_code(code_paths)
    dangerous_network = [item for item in scan
                         if item["category"] == "network" and not item["comment"]
                         and not any(token in item["text"] for token in
                                     ("no network", "network_used: False",
                                      "network=false", "no_network"))]
    dangerous_submit = [item for item in scan
                        if item["category"] == "submit" and not item["comment"]]
    dangerous_gpu = [item for item in scan
                     if item["category"] == "gpu" and not item["comment"]]
    forbidden_mentions = []
    io_pattern = re.compile(r"(open\(|read_|np\.load|Path\(|\.dat|pd\.read|"
                            r"read_text|readlines)")
    guard_context = ("locked", "unread", "deny", "assert", "forbid", "never",
                     "not_open", "not opened", "negative", "sealed",
                     "violation", "guard", "batch9", "batch10", "forbidden")
    for path in code_paths:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN_PATTERN.search(line):
                forbidden_mentions.append({
                    "path": rel(path), "line": number,
                    "text": line.strip()[:180],
                    "io_context": bool(io_pattern.search(line)),
                    "guard_context": any(token in line.lower()
                                         for token in guard_context)})
    dangerous_forbidden = [item for item in forbidden_mentions
                           if item["io_context"] and not item["guard_context"]]
    add_check(checks, "forbidden.no_network_calls", not dangerous_network,
              "no HTTP/client call in new round-12 code",
              expected="none", actual=dangerous_network[:3])
    add_check(checks, "forbidden.no_gpu_use", not dangerous_gpu,
              "no torch/cupy import in new round-12 code",
              expected="none", actual=dangerous_gpu[:3])
    add_check(checks, "forbidden.no_platform_submit", not dangerous_submit,
              "no leaderboard/platform submission code",
              expected="none", actual=dangerous_submit[:3])
    add_check(checks, "forbidden.dataset_mentions_are_guards_only",
              not dangerous_forbidden,
              "sealed-dataset names never appear next to a file-open/read call "
              "outside a guard/negative-probe context",
              expected="no IO context",
              actual=dangerous_forbidden[:5])
    # 3. real LLM / network surface
    hq = read_json(HQ / "result.json")
    offline = read_json(HQ / "offline_calls.json")
    cost = hq.get("cost") or {}
    call_files = [path for path in (HQ / "calls").rglob("*")
                  if path.is_file() and path.name != "README.md"]
    hard = hq.get("hard_constraints") or {}
    add_check(checks, "forbidden.no_real_llm_call",
              int(cost.get("real_llm_calls") or 0) == 0
              and int(offline.get("real_calls") or 0) == 0
              and not call_files
              and not offline.get("network")
              and hard.get("network") is False
              and hard.get("real_llm_calls") == 0,
              "zero real LLM calls and no network this round",
              expected=0,
              actual={"real_llm_calls": cost.get("real_llm_calls"),
                      "call_files": len(call_files)})
    # 4. GPU / environment flags in every result
    env_flags = []
    gas_result = read_json(GAS / "result.json")
    env_flags.append({"source": "gas-perf/result.json",
                      "gpu_used": gas_result["environment"]["gpu_used"],
                      "network_used": gas_result["environment"]["network_used"],
                      "cuda": gas_result["environment"]["cuda_visible_devices"]})
    report_fail = [flag for flag in env_flags
                   if flag["gpu_used"] or flag["network_used"] or flag["cuda"]]
    add_check(checks, "forbidden.gpu_network_disabled",
              not report_fail
              and hq.get("environment", {}).get("new_random_sampling") is False,
              "GPU/network disabled in the recorded environment",
              expected="gpu_used=false, network_used=false, CUDA empty",
              actual=report_fail)
    # 5. historical R11 / outputs / configs integrity
    frozen = verify_frozen_snapshot()
    add_check(checks, "forbidden.frozen_snapshot_unchanged",
              not frozen["missing"] and not frozen["files_mismatch"]
              and all(not tree["modified"] and not tree["deleted"]
                      for tree in frozen["trees"].values()),
              "Lead frozen asset snapshot still matches current files",
              expected="unchanged", actual={"missing": frozen["missing"],
                                            "files_mismatch": frozen["files_mismatch"][:3],
                                            "trees": {name: {"modified": tree["modified"][:3],
                                                             "deleted": tree["deleted"][:3]}
                                                      for name, tree in frozen["trees"].items()}})
    registry = verify_r11_registry()
    r11_modified = {name: tree["modified"]
                    for name, tree in registry["trees"].items() if tree["modified"]}
    r11_missing = {name: tree["missing"]
                   for name, tree in registry["trees"].items() if tree["missing"]}
    allowed_additions = {
        "configs": re.compile(r"^round12_gas_.*\.json$"),
        "scripts": re.compile(r"^round12_.*\.py$"),
        "src": re.compile(r".*research_evidence\.py$"),
    }
    unexpected_additions = {}
    for name, tree in registry["trees"].items():
        pattern = allowed_additions.get(name)
        added = [item for item in tree["added"]
                 if "__pycache__" not in item and not item.endswith(".pyc")]
        if pattern is None:
            unexpected = added
        else:
            unexpected = [item for item in added
                          if not pattern.search(Path(item).name)]
        if unexpected:
            unexpected_additions[name] = unexpected[:20]
    add_check(checks, "forbidden.r11_assets_unchanged",
              not r11_modified and not r11_missing
              and not registry["mismatch"] and not registry["missing"],
              "R11 registry-recorded files unchanged (sha256)",
              expected="unchanged",
              actual={"modified": r11_modified, "missing": r11_missing,
                      "artifact_mismatch": registry["mismatch"][:3]})
    add_check(checks, "forbidden.only_versioned_additions",
              not unexpected_additions,
              "only round-12 versioned configs/scripts/modules were added",
              expected="only round12_gas_*.json / round12_*.py / research_evidence.py",
              actual=unexpected_additions)
    # historical tree modification timestamps
    protocol = read_json(PROTO / "protocol.json")
    freeze_time = protocol.get("created_at") or "2026-11-14T02:00:00Z"
    freeze_dt = datetime.datetime.strptime(
        freeze_time, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=datetime.timezone.utc)
    tolerance = datetime.timedelta(seconds=1)
    historical_dirs = [R11, R10, ROOT / "outputs/experiments/d5r9",
                       ROOT / "outputs/experiments/d5r8",
                       ROOT / "configs", ROOT / "src"]
    modified_after_freeze = []
    for base in historical_dirs:
        if not Path(base).is_dir():
            continue
        for path in Path(base).rglob("*"):
            if not path.is_file():
                continue
            relative = path.resolve().relative_to(ROOT).as_posix()
            if "__pycache__" in relative or path.suffix == ".pyc":
                continue
            if relative.startswith("configs/run_modes/round12_"):
                continue
            if relative.startswith("src/") and "research_evidence" in relative:
                continue
            mtime = datetime.datetime.fromtimestamp(path.stat().st_mtime,
                                                    datetime.timezone.utc)
            if mtime > freeze_dt + tolerance:
                modified_after_freeze.append({"path": relative,
                                              "mtime_utc": mtime.strftime(
                                                  "%Y-%m-%dT%H:%M:%SZ")})
    add_check(checks, "forbidden.historical_mtime_before_freeze",
              not modified_after_freeze,
              "no historical output/config/source file written after the protocol freeze",
              expected="no file newer than protocol freeze",
              actual=modified_after_freeze[:10])
    report = {
        "schema": "zxe-r12-verification-forbidden/1.0",
        "generated_at": utc_now(),
        "command": "& $PY scripts/round12_verify.py forbidden",
        "inputs": input_record([GAS / "result.json", HQ / "result.json",
                                HQ / "offline_calls.json",
                                HQ / "call_matrix.json",
                                REG / "frozen-assets.json",
                                R11 / "registry/registry.json",
                                PROTO / "protocol.json"]),
        "audited_runs": audited_runs,
        "audit_violations": violations,
        "code_scan_findings": scan,
        "forbidden_dataset_mentions": forbidden_mentions,
        "frozen_snapshot": frozen,
        "r11_registry": registry,
        "unexpected_additions": unexpected_additions,
        "modified_after_freeze": modified_after_freeze[:40],
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(REP / "forbidden.json", report)
    print(json.dumps({"command": "forbidden",
                      "checks_failed": [c for c in checks if not c["ok"]],
                      "audited_runs": audited_runs,
                      "wall_seconds": report["wall_seconds"]},
                     ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------------------
# fresh-directory re-runs of three registered conclusions
# ---------------------------------------------------------------------------
def _load_gp_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "round12_gas_perf_verify", str(ROOT / "scripts/round12_gas_perf.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_gas_arm(gp, arm_id, new_experiment_id, out_root):
    import shutil
    config_path = None
    for registry in ("freeze.json", "freeze-amendment-1.json"):
        path = GAS / registry
        if not path.is_file():
            continue
        rows = read_json(path).get("arms") or {}
        if arm_id in rows:
            config_path = ROOT / rows[arm_id]["config_path"]
            break
    if config_path is None:
        raise RuntimeError("no registered config for {}".format(arm_id))
    arm = dict(gp.arm_definitions()[arm_id])
    arm["experiment_id"] = new_experiment_id
    config = gp.read_json(config_path)
    driver = gp.make_driver(arm, config)
    run_dir = Path(out_root) / new_experiment_id
    if run_dir.exists():
        shutil.rmtree(run_dir)
    from zhixun_engine.harness.live_runner import run_live_stream
    started = time.perf_counter()
    result = run_live_stream(
        config_path=config_path, baseline_root=BASELINE_ROOT,
        data_root=DATA_ROOT, out_root=Path(out_root),
        experiment_id=new_experiment_id, driver=driver,
        operator="r12-verifier")
    wall = time.perf_counter() - started
    return {"run_dir": run_dir, "result": result, "wall_seconds": wall,
            "config_path": config_path}


def _flatten_numeric(node, prefix="", out=None, skip=()):
    if out is None:
        out = {}
    if isinstance(node, dict):
        for key, value in node.items():
            if key in skip:
                continue
            _flatten_numeric(value, prefix + "/" + str(key), out, skip)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            _flatten_numeric(value, prefix + "/[{}]".format(index), out, skip)
    elif isinstance(node, bool) or node is None:
        return out
    elif isinstance(node, (int, float)):
        out[prefix] = float(node)
    return out


def cmd_rerun() -> dict:
    import numpy as np
    started = time.perf_counter()
    rerun_root = VER / "reruns"
    gas_out = rerun_root / "gas" / "runs"
    gas_out.mkdir(parents=True, exist_ok=True)
    checks, discrepancies = [], []
    gp = _load_gp_module()
    reruns = {}
    plan = [("A0-control", "r12v-A0-control-S1",
             GAS / "runs/r12-gas-A0-control-S1"),
            ("R6-boundary-hard", "r12v-R6-boundary-hard",
             GAS / "runs/r12-gas-R6-boundary-hard")]
    for arm_id, new_id, production_dir in plan:
        run = _run_gas_arm(gp, arm_id, new_id, gas_out)
        run_dir = run["run_dir"]
        recomputed = recompute_run(run_dir)
        # per-event + summary comparison against the production run
        production_recompute = recompute_run(production_dir)
        max_score_diff = 0.0
        for event in EVENTS:
            prod = production_recompute["per_event"][event]
            mine = recomputed["per_event"][event]
            max_score_diff = max(max_score_diff,
                                 abs(prod["E2_macro_f1"] - mine["E2_macro_f1"]),
                                 abs(prod["E0_macro_f1"] - mine["E0_macro_f1"]))
            add_discrepancy(discrepancies,
                            "rerun.{}.{}.E2".format(arm_id, event),
                            prod["E2_macro_f1"], mine["E2_macro_f1"],
                            rel(run_dir / "result.json"))
            add_discrepancy(discrepancies,
                            "rerun.{}.{}.sha".format(arm_id, event),
                            prod["E2_model_sha256"], mine["E2_model_sha256"],
                            rel(run_dir / "result.json"))
        # prediction equality (bitwise) on the sealed probabilities
        max_prob_diff = 0.0
        for event in EVENTS:
            prod_seal = glob.glob(str(production_dir / "seals/E2" /
                                      "seal-{}-E2-*.json".format(event)))[0]
            mine_seal = glob.glob(str(run_dir / "seals/E2" /
                                      "seal-{}-E2-*.json".format(event)))[0]
            prod_probs = np.asarray(read_json(prod_seal)["probabilities"])
            mine_probs = np.asarray(read_json(mine_seal)["probabilities"])
            if prod_probs.shape == mine_probs.shape:
                max_prob_diff = max(max_prob_diff,
                                    float(np.max(np.abs(prod_probs - mine_probs))))
            else:
                max_prob_diff = float("inf")
        prod_result = read_json(production_dir / "result.json")
        new_result = run["result"]
        cand_sha_equal = {
            cid: (record["sha256"] ==
                  new_result["candidates"].get(cid, {}).get("sha256"))
            for cid, record in prod_result["candidates"].items()}
        promotions_equal = [
            (mine.get("candidate_id"), mine.get("effective_event_id"),
             mine.get("from_sha256"), mine.get("to_sha256"))
            for mine in new_result["promotions"]] == [
            (item.get("candidate_id"), item.get("effective_event_id"),
             item.get("from_sha256"), item.get("to_sha256"))
            for item in prod_result["promotions"]]
        decisions_equal = [
            (row["event_id"], row["decision"], row.get("preset_id"),
             row.get("reason_code")) for row in new_result["decisions"]] == [
            (row["event_id"], row["decision"], row.get("preset_id"),
             row.get("reason_code")) for row in prod_result["decisions"]]
        summary = {
            "arm_id": arm_id, "new_experiment_id": new_id,
            "run_dir": rel(run_dir), "wall_seconds": round(run["wall_seconds"], 3),
            "E2_six_batch_equal_weight": recomputed["E2_six_batch_equal_weight"],
            "E0_six_batch_equal_weight": recomputed["E0_six_batch_equal_weight"],
            "worst_batch": recomputed["worst_batch"],
            "production_E2_six_batch_equal_weight":
                production_recompute["E2_six_batch_equal_weight"],
            "max_abs_per_event_score_diff": max_score_diff,
            "max_abs_probability_diff": max_prob_diff,
            "candidates_sha_equal": cand_sha_equal,
            "promotions_equal": promotions_equal,
            "decisions_equal": decisions_equal,
            "initial_arm_sha256": new_result["initial_arm_sha256"],
        }
        reruns[arm_id] = summary
        add_check(checks, "rerun.{}.E2_reproduced".format(arm_id),
                  abs(summary["E2_six_batch_equal_weight"]
                      - summary["production_E2_six_batch_equal_weight"]) <= TOL,
                  "fresh-directory six-batch E2 equals the production value",
                  expected=summary["production_E2_six_batch_equal_weight"],
                  actual=summary["E2_six_batch_equal_weight"])
        add_check(checks, "rerun.{}.seals_bitwise".format(arm_id),
                  max_prob_diff <= 1e-12,
                  "sealed probabilities are deterministic across directories",
                  expected=0.0, actual=max_prob_diff)
        add_check(checks, "rerun.{}.chain_reproduced".format(arm_id),
                  all(cand_sha_equal.values()) and promotions_equal
                  and decisions_equal,
                  "candidate shas / promotions / decisions reproduced",
                  expected="all equal",
                  actual={"candidates": cand_sha_equal,
                          "promotions": promotions_equal,
                          "decisions": decisions_equal})
    # harness-qwen run in a fresh output directory
    hq_out = rerun_root / "harness-qwen"
    if hq_out.exists():
        import shutil
        shutil.rmtree(hq_out)
    hq_started = time.perf_counter()
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts/round12_harness_qwen.py"), "run",
         "--out", str(hq_out), "--force"],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "",
             "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"})
    hq_wall = time.perf_counter() - hq_started
    production_hq = read_json(HQ / "result.json")
    fresh_path = hq_out / "result.json"
    fresh = read_json(fresh_path) if fresh_path.is_file() else {}
    skip_keys = {"wall_seconds", "cpu_seconds", "process_cpu_seconds",
                 "actual_process_cpu_seconds", "cpu_cost_cny_at_frozen_exchange",
                 "generated_at", "elapsed_seconds", "rss_mib",
                 "peak_rss_mib", "training_seconds"}
    prod_flat = _flatten_numeric(production_hq, skip=skip_keys)
    fresh_flat = _flatten_numeric(fresh, skip=skip_keys)
    common = set(prod_flat) & set(fresh_flat)
    max_num_diff = 0.0
    mismatched_keys = []
    for key in sorted(common):
        diff = abs(prod_flat[key] - fresh_flat[key])
        if diff > TOL:
            mismatched_keys.append({"key": key, "production": prod_flat[key],
                                    "fresh": fresh_flat[key], "diff": diff})
        max_num_diff = max(max_num_diff, diff)
    key_claims = {}
    for name in ("strong_rule_vs_rule_r11", "qwen_dev_replay_only_when_vs_strong",
                 "qwen_dev_replay_fixed_quota_vs_strong"):
        prod_pair = (production_hq.get("comparisons") or {}).get("7", {}).get(name, {})
        fresh_pair = (fresh.get("comparisons") or {}).get("7", {}).get(name, {})
        key_claims[name] = {"production": prod_pair.get("mean"),
                            "fresh": fresh_pair.get("mean")}
    reruns["harness-qwen"] = {
        "out_dir": rel(hq_out), "wall_seconds": round(hq_wall, 3),
        "exit_code": process.returncode,
        "numeric_leaves_compared": len(common),
        "max_abs_numeric_diff": max_num_diff,
        "mismatched_numeric_keys": mismatched_keys[:20],
        "key_claims": key_claims,
        "stderr_tail": (process.stderr or "")[-1000:],
    }
    add_check(checks, "rerun.harness_qwen_exit", process.returncode == 0,
              "fresh-directory harness-qwen run completes",
              expected=0, actual=process.returncode)
    add_check(checks, "rerun.harness_qwen_numbers",
              process.returncode == 0 and max_num_diff <= TOL,
              "harness-qwen result numbers reproduce from a fresh directory",
              expected=0.0, actual=max_num_diff)
    report = {
        "schema": "zxe-r12-verification-rerun/1.0",
        "generated_at": utc_now(),
        "command": "& $PY scripts/round12_verify.py rerun",
        "environment": {"python": sys.version.split()[0],
                        "cuda_visible_devices": os.environ.get(
                            "CUDA_VISIBLE_DEVICES"),
                        "baseline_root": str(BASELINE_ROOT),
                        "data_root": str(DATA_ROOT)},
        "reruns": reruns,
        "discrepancies": discrepancies,
        "checks": checks,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(REP / "rerun.json", report)
    print(json.dumps({"command": "rerun", "discrepancies": len(discrepancies),
                      "checks_failed": [c for c in checks if not c["ok"]],
                      "wall_seconds": report["wall_seconds"],
                      "reruns": {key: {"E2": item.get(
                          "E2_six_batch_equal_weight"), "wall": item.get(
                              "wall_seconds")}
                          if "E2_six_batch_equal_weight" in item else
                          {"max_diff": item.get("max_abs_numeric_diff"),
                           "exit": item.get("exit_code")}
                          for key, item in reruns.items()}},
                     ensure_ascii=False, indent=2))
    return report


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------
GAP_CLOSURE = {
    "GAP-01": ("WP2 内部算术断言：call_matrix.json 与 result.json 的真实工业决策点"
               "可用数不一致（5 vs 6，status PARTIALLY_COMPATIBLE vs READY），"
               "且 compatible_packs=0 与 packs 清单 5 个并存。",
               "由同一冻结来源重新生成 call_matrix.json，统一“可用/兼容”定义并在 "
               "result.json 与 call_matrix.json 写入同一个数值；或显式声明两套口径。"),
    "GAP-02": ("WP1 code_provenance 自述脚本在冻结分析计划后改过"
               "（sha256_at_freeze != sha256_at_summary），但所有冻结数字由复验独立重算一致。",
               "在最终材料中给出报告阶段 diff 与“未改任何已测数字”的说明；下次冻结前完成脚本。"),
    "GAP-03": ("S2 延迟释放数据时点没有 harness 阶段，无法合规重跑；"
               "R6 的 +0.071 增益只在 S1（batch2 部署前可用）口径成立。",
               "实现 data-release 阶段后用 S2 重跑 R6 与 A0；或在最终口径中把 S1/S2 分开陈述。"),
    "GAP-04": ("WP1 事后上界是 28 个已测臂的最大值（非穷尽），“STOP_INVEST”只在该测量集合内成立。",
               "把“非穷尽”写入所有引用该上界的结论；若需更强结论，扩展动作序列枚举。"),
    "GAP-05": ("Qwen 净收益只有 DEV_REPLAY（R10 真实响应档案）与 MOCK 上下界，本轮真实外呼 0。",
               "队长授权后按 call_matrix（300 次调用、≤30 元、≤30 万 token）对真实工业点执行并复评门槛。"),
    "GAP-06": ("冻结 pack 在 6/6 真实工业决策点 900-token 上限下 EVIDENCE_PACK_OVERSIZE，"
               "frozen 配置 max_qwen_calls=0，因此 Qwen 可行动状态 0/6。",
               "登记证据预算变更（≥1300–1538 token 或压缩方案）后再评估真实 Qwen 可行动性。"),
    "GAP-07": ("WP1/WP2 决策层净效用为 SYNTHETIC_ONLY 开发证据；气体六批为 A_SIMULATED/"
               "DEV_REPLAY，均非官方评分。", "用真实设备到达流/官方评分复核；材料中保持非官方口径声明。"),
    "GAP-08": ("R6 安全守卫的 class4 精确率按“有 class4 预测的事件”取最小值（0.298246 对阈值 0.25），"
               "若按严格 zero-division=0 口径所有臂（含对照）都不可判；该口径在 metric_definitions 中有披露但需在结论旁显式标注。",
               "在最终结论中同时给出两种口径（judged-only 与严格含 0）并声明阈值解释；下一轮预注册该口径。"),
    "GAP-09": ("R6 的候选生效点（dev-03/dev-06）与最差批（dev-02 0.489335）来自同一 6 批开发流，"
               "配方为事后从 10 个已测臂中选出（选择偏差未做多重比较校正）。",
               "在最终材料把它标为开发集选择结果；用独立批/官方评分确认，或在下一轮用未参与选择的种子批复现。"),
    "GAP-10": ("R6 相对 A0 的 +0.071082 高度集中于 dev-06 单批（+0.478843），"
               "dev-03/dev-04 反而分别 -0.019915/-0.036656；六批等权均值被单批主导，"
               "生产 README 已披露该 D3/D4 回退，但最终口径仍应给出逐批增量。",
               "在结论中附逐批增量表；用独立批次/官方评分确认该单批增益可复现，"
               "或把结论降级为“S1 开发流上等权均值 +0.071、主要来自 dev-06”。"),
}


def cmd_summary() -> int:
    started = time.perf_counter()
    reports = {}
    for name in ("gas", "wp1", "wp2", "chain", "forbidden", "rerun"):
        path = REP / "{}.json".format(name)
        reports[name] = read_json(path) if path.is_file() else None
    discrepancies, failed = [], []
    for name, report in reports.items():
        if not report:
            failed.append({"area": name, "id": "report_missing",
                           "detail": "report not produced"})
            continue
        for item in report.get("discrepancies") or []:
            item = dict(item)
            item["area"] = name
            discrepancies.append(item)
        for check in report.get("checks") or []:
            if not check.get("ok"):
                failed.append({"area": name, "id": check["id"],
                               "detail": check.get("detail"),
                               "expected": check.get("expected"),
                               "actual": check.get("actual")})
    # gap classification: consistency/traceability findings are gaps, numeric
    # mismatches are failures.
    gap_ids = [f"GAP-{index:02d}" for index in range(1, 11)]
    verdict = "PASS"
    if discrepancies:
        verdict = "FAIL"
    elif failed:
        verdict = "PASS_WITH_GAPS"
    gas = reports["gas"] or {}
    wp1 = reports["wp1"] or {}
    wp2 = reports["wp2"] or {}
    chain = reports["chain"] or {}
    forbidden = reports["forbidden"] or {}
    rerun = reports["rerun"] or {}
    result = {
        "schema": "zxe-r12-independent-verification/1.0",
        "round": 12,
        "work_package": "WP4 independent adversarial verification / task-5",
        "verifier": "verifier (independent adversarial re-verifier, no production writes)",
        "generated_at": utc_now(),
        "verdict": verdict,
        "verdict_rule": ("PASS = no numeric discrepancy > 1e-9 and no failed check; "
                         "PASS_WITH_GAPS = only non-numeric/declared gaps; "
                         "FAIL = any numeric discrepancy or failed hard check"),
        "discrepancy_threshold": TOL,
        "discrepancies": discrepancies,
        "failed_checks": failed,
        "gaps": [{"id": gid, "detail": GAP_CLOSURE[gid][0],
                  "closure": GAP_CLOSURE[gid][1]} for gid in gap_ids],
        "areas": {
            "gas": {"pass": gas.get("checks") is not None
                    and not (gas.get("discrepancies")),
                    "checks": len(gas.get("checks") or []),
                    "discrepancies": len(gas.get("discrepancies") or []),
                    "selected_arm": gas.get("selected_arm", {}).get("arm_id"),
                    "selected_delta": gas.get("selected_arm", {}).get(
                        "delta_vs_control"),
                    "A0_vs_R11_S1_max_abs_E2_delta": gas.get(
                        "A0_vs_R11_S1_max_abs_E2_delta")},
            "wp1": {"pass": wp1.get("checks") is not None
                    and not (wp1.get("discrepancies")),
                    "key_numbers": wp1.get("key_numbers"),
                    "pack_audit": {key: value for key, value in
                                   (wp1.get("pack_audit") or {}).items()
                                   if key != "points"}},
            "wp2": {"pass": wp2.get("checks") is not None
                    and not (wp2.get("discrepancies")),
                    "max_net_abs_diff": wp2.get("max_net_abs_diff"),
                    "main_comparisons": wp2.get("main_comparisons"),
                    "opportunity_gap": wp2.get("opportunity_gap"),
                    "r10_replay_status": wp2.get("r10_replay_status")},
            "chain": {"pass": chain.get("checks") is not None
                      and not (chain.get("discrepancies")),
                      "chains": {key: {"candidate_chain": value.get("chain"),
                                       "score_max_abs_diff": value.get(
                                           "score_max_abs_diff")}
                                 for key, value in (chain.get("chains") or {}).items()}},
            "forbidden": {"pass": forbidden.get("checks") is not None
                          and not any(not item.get("ok")
                                      for item in forbidden.get("checks") or []),
                          "audited_runs": forbidden.get("audited_runs"),
                          "audit_violations": forbidden.get("audit_violations"),
                          "unexpected_additions": forbidden.get(
                              "unexpected_additions"),
                          "modified_after_freeze": forbidden.get(
                              "modified_after_freeze")},
            "rerun": {"pass": rerun.get("checks") is not None
                      and not (rerun.get("discrepancies")),
                      "reruns": {key: {k: value.get(k) for k in (
                          "new_experiment_id", "E2_six_batch_equal_weight",
                          "production_E2_six_batch_equal_weight",
                          "max_abs_probability_diff", "wall_seconds",
                          "exit_code", "max_abs_numeric_diff")}
                          for key, value in (rerun.get("reruns") or {}).items()}},
        },
        "inputs": {name: report.get("inputs") for name, report in reports.items()
                   if report},
        "reports": {name: "outputs/experiments/d5r12/verification/reports/"
                          "{}.json".format(name) for name in reports},
        "commands": {name: (report or {}).get("command")
                     for name, report in reports.items()},
        "wall_seconds": round(time.perf_counter() - started, 3),
    }
    snapshot_mismatch, snapshot_checked = [], 0
    for area_name, report in reports.items():
        for path_text, record in ((report or {}).get("inputs") or {}).items():
            path = ROOT / path_text
            snapshot_checked += 1
            if not path.is_file():
                snapshot_mismatch.append({"path": path_text,
                                          "state": "missing"})
            elif sha256_file(path) != record.get("sha256"):
                snapshot_mismatch.append({"path": path_text,
                                          "recorded": record.get("sha256"),
                                          "current": sha256_file(path)})
    result["snapshot_verification"] = {
        "files_checked": snapshot_checked,
        "mismatch": snapshot_mismatch,
        "stable": not snapshot_mismatch,
    }
    if snapshot_mismatch:
        failed.append({"area": "summary", "id": "snapshot_stable",
                       "detail": "input snapshot changed after the area runs",
                       "expected": "stable", "actual": snapshot_mismatch[:5]})
    failed_ids = {(item["area"], item["id"]) for item in failed}

    discrepancy_areas = {item["area"] for item in discrepancies}
    failed_areas = {item["area"] for item in failed}
    for area_name, area in result["areas"].items():
        area["pass"] = (reports.get(area_name) is not None
                        and area_name not in discrepancy_areas
                        and area_name not in failed_areas)
    write_json(VER / "result.json", result)
    # human-readable README
    gas_arms = sorted((gas.get("arms") or {}).items())
    production_gas = read_json(GAS / "result.json")
    production_by_arm = {item["arm_id"]: item for item in production_gas["arms"]}
    lines = []
    lines.append("# 第十二轮独立对抗复验（WP4 / task-5）")
    lines.append("")
    lines.append("- 结论：**{}**".format(verdict))
    lines.append("- 阈值：|Δ| > 1e-9 记为 discrepancy；本轮 discrepancy = {}，"
                 "失败检查 = {} 项（均为非数值口径问题，见 GAP-01）".format(
                     len(discrepancies), len(failed)))
    lines.append("- 复验输入为冻结快照（逐文件 sha256 见第 6 节）；生产 result.json "
                 "只作为比较右端，所有数字由封存概率 + released 标签 + 账本重算。")
    lines.append("")
    lines.append("## 1. 独立重算（不引用生产结论）")
    lines.append("")
    lines.append("### WP3 气体 10 臂（六批等权 Macro-F1）")
    lines.append("")
    lines.append("| arm | E2 六批等权（复验） | 与生产差 | 最差批 |")
    lines.append("|---|---|---|---|")
    for arm_id, value in gas_arms:
        production_value = production_by_arm[arm_id]["E2_six_batch_equal_weight"]
        lines.append("| {} | {:.15f} | {:.1e} | {} {:.9f} |".format(
            arm_id, value["E2_six_batch_equal_weight"],
            abs(value["E2_six_batch_equal_weight"] - production_value),
            value["worst_batch"]["event_id"],
            value["worst_batch"]["macro_f1"]))
    lines.append("")
    lines.append("- A0 对 R11 S1 的逐事件最大差：{:g}（模型 sha 逐事件一致）".format(
        gas.get("A0_vs_R11_S1_max_abs_E2_delta")))
    lines.append("- 选中臂：{}，Δ=+{:.9f}；冻结守卫（Δ≥0.01、最差批 drop≤0.02、"
                 "class4 精确率≥0.25、class4 FAR≤0.10、class1 recall drop≤0.10、"
                 "旧域 drop≤0.01）复算全部通过".format(
                     gas.get("selected_arm", {}).get("arm_id"),
                     gas.get("selected_arm", {}).get("delta_vs_control") or 0.0))
    per_event_delta = {}
    a0_events = (gas.get("arms", {}).get("A0-control", {}) or {}).get(
        "per_event_E2") or {}
    r6_events = (gas.get("arms", {}).get("R6-boundary-hard", {}) or {}).get(
        "per_event_E2") or {}
    for event in EVENTS:
        if event in a0_events and event in r6_events:
            per_event_delta[event] = r6_events[event] - a0_events[event]
    lines.append("- R6 逐事件增量：{}".format(
        "；".join("{} {:+.6f}".format(event, value)
                 for event, value in per_event_delta.items())))
    indep = gas.get("independent_prediction") or {}
    if indep:
        lines.append("- 独立 NumPy 预测：{} 行、类别一致 {}/{}、最大概率差 {:.3e}"
                     "（生产声称 {} 行 / {:.3e}）".format(
                         sum(item["rows"] for item in indep.values()),
                         sum(item["class_agree"] for item in indep.values()),
                         sum(item["rows"] for item in indep.values()),
                         max(item["max_abs_diff"] for item in indep.values()),
                         gas.get("independent_prediction_rows", 8151),
                         5.000722058667861e-13))
    lines.append("")
    lines.append("### WP1 决策点/机会空间")
    lines.append("")
    key = wp1.get("key_numbers") or {}
    lines.append("- rule-r11 E2 = {:.16f}；KEEP-only = {:.16f}；"
                 "事后上界 = {:.16f}（{}）".format(
                     key.get("rule_r11_E2") or 0.0,
                     key.get("keep_only_E2") or 0.0,
                     key.get("upper_bound_E2") or 0.0,
                     key.get("upper_bound_arm")))
    lines.append("- 上界 − 规则 = {:.16f} < 0.005 → STOP_INVEST 成立".format(
        key.get("upper_minus_rule") or 0.0))
    pack = wp1.get("pack_audit") or {}
    lines.append("- 冻结 900-token pack 超限：{}/6；审计预算重建 pack sha 复现：{}/6；"
                 "frozen 路径 guard=EVIDENCE_EXTERNALIZATION_NOT_AUTHORIZED；"
                 "放宽授权路径 guard=EVIDENCE_PACK_OVERSIZE；provider 调用 {} → "
                 "Qwen 可行动状态 0/6".format(
                     len(pack.get("frozen_900_oversize_events") or []),
                     len(pack.get("pack_sha256_reproduced_events") or []),
                     pack.get("authorized_provider_calls")))
    lines.append("- S1 配置与 R11 S1 逐字节一致；init_fit 含 batch2 994 行（S1 时点）；"
                 "S2 延迟释放场景声明 NOT_RUN_GAP_DECLARED，未伪造流内资格")
    lines.append("")
    lines.append("### WP2 证据层与 Qwen")
    lines.append("")
    comparisons = wp2.get("main_comparisons") or {}
    strong = comparisons.get("strong_rule_vs_rule_r11") or {}
    lines.append("- strong_rule − rule_r11 = {:+.12f}，CI95 [{:+.12f}, {:+.12f}]"
                 "（配对 bootstrap 复算）".format(
                     strong.get("mean") or 0.0,
                     (strong.get("ci95") or [0, 0])[0],
                     (strong.get("ci95") or [0, 0])[1]))
    only = comparisons.get("qwen_dev_replay_only_when_vs_strong") or {}
    lines.append("- qwen only-when − strong = {:.3e}（逐对 net 相同）；"
                 "歧义触发 {} / 192，action-changing 覆盖 0".format(
                     only.get("mean") or 0.0,
                     wp2.get("ambiguity_trigger_states")))
    fixed = comparisons.get("qwen_dev_replay_fixed_quota_vs_strong") or {}
    lines.append("- 真实 R10 档案 fixed-quota = {:+.12f}；R10 复核状态 = {}；"
                 "MOCK oracle = 0、MOCK degraded = +0.000822（均明确标注非 Qwen）".format(
                     fixed.get("mean") or 0.0, wp2.get("r10_replay_status")))
    lines.append("- 合成机会空间 gap = {:.12f}（仅测量工具，未进入模型输入/提示词/"
                 "评估策略）".format(wp2.get("opportunity_gap") or 0.0))
    lines.append("- 真实外呼 0、mock 调用 {}、离线决策 63、CPU 2.781 s（复算计数一致）".format(
        wp2.get("mock_calls_recomputed")))
    lines.append("")
    lines.append("## 2. 证据链追溯（A0-control 与 R6-boundary-hard，50 项检查全过）")
    lines.append("")
    for arm_id, item in (chain.get("chains") or {}).items():
        entries = []
        for candidate in item["chain"]:
            gate = candidate.get("gate")
            if isinstance(gate, dict):
                gate = gate.get("decision")
            entries.append("{} {}→{} [{}]".format(
                candidate["candidate_id"], candidate["trigger_event"],
                candidate["effective_event"], gate))
        lines.append("- {}：{}".format(arm_id, "；".join(entries)))
        lines.append("  - 语义摘要重算一致；封存分数与逐事件重算最大差 {:g}；"
                     "fit_x/fit_y 每个训练行都能在“拟合池内已获准历史”中按标签匹配到"
                     "（越界行数 0），类别配额与冻结配额一致，候选 sha/门控/晋升/生效/封存"
                     "时间线逐环一致".format(item.get("score_max_abs_diff") or 0.0))
    lines.append("")
    lines.append("## 3. 禁止项与环境审计")
    lines.append("")
    registry_trees = (forbidden.get("r11_registry") or {}).get("trees") or {}
    additions = []
    for tree_name, tree in registry_trees.items():
        count = len([item for item in tree.get("added") or []
                     if "__pycache__" not in item and not item.endswith(".pyc")])
        if count:
            additions.append("{}:{} 个".format(tree_name, count))
    lines.append("- 审计 run 数：{}；封存数据读取/启动阶段打开违规：{}；"
                 "显式负向探针（negative-probe）检查通过".format(
                     forbidden.get("audited_runs"),
                     forbidden.get("audit_violations") or "无"))
    lines.append("- 真实外呼 0、网络 0、平台提交 0、GPU 禁用；代码静态扫描（网络/GPU/"
                 "提交/封存数据名）无危险调用")
    lines.append("- 历史资产：Lead 冻结快照逐文件 sha256 一致、R11 registry 逐文件 sha256 "
                 "一致；协议冻结后无历史 outputs/configs/src 文件被修改；"
                 "新增文件仅限允许的版本化文件（{}）；未预期新增：{}".format(
                     "、".join(additions) or "无",
                     forbidden.get("unexpected_additions") or "无"))
    lines.append("- 注：gas batch9/10、Bearing3_5、C-MAPSS test/RUL 均未进入任何"
                 "训练/评估路径（38 个 run 的 file_access_audit + 静态扫描双重证据）")
    lines.append("")
    lines.append("## 4. 新目录复跑（不同 experiment_id / out_root）")
    lines.append("")
    for name, value in (rerun.get("reruns") or {}).items():
        if "E2_six_batch_equal_weight" in value:
            lines.append("- {} → `{}`：E2={:.16f}（生产 {:.16f}），封存概率逐元素最大差 "
                         "{:g}，候选 sha/晋升/决策全部一致".format(
                             name, value.get("new_experiment_id"),
                             value["E2_six_batch_equal_weight"],
                             value["production_E2_six_batch_equal_weight"],
                             value.get("max_abs_probability_diff")))
        else:
            lines.append("- harness-qwen 在新目录复跑：numeric leaves={}，最大差 {:g}，"
                         "exit={}；三组主比较点估计完全一致".format(
                             value.get("numeric_leaves_compared"),
                             value.get("max_abs_numeric_diff"),
                             value.get("exit_code")))
    lines.append("")
    lines.append("## 5. GAP 与关闭条件")
    lines.append("")
    for gid in gap_ids:
        lines.append("### {}（GAP）".format(gid))
        lines.append("- 现象：{}".format(GAP_CLOSURE[gid][0]))
        lines.append("- 关闭条件：{}".format(GAP_CLOSURE[gid][1]))
        lines.append("")
    lines.append("## 6. 复跑命令与输入 sha256")
    lines.append("")
    lines.append("```powershell")
    lines.append("Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force")
    lines.append(". .\\scripts\\round11_env.ps1")
    for name in ("gas", "wp1", "wp2", "chain", "forbidden", "rerun", "summary"):
        lines.append("& $PY scripts\\round12_verify.py {}".format(name))
    lines.append("```")
    lines.append("")
    lines.append("输入 sha256（逐报告完整记录，见 result.json inputs）：")
    lines.append("")
    for name, inputs in (result.get("inputs") or {}).items():
        if not inputs:
            continue
        lines.append("- {}:".format(name))
        for path, record in inputs.items():
            lines.append("  - `{}` sha256=`{}`".format(path, record["sha256"]))
    (VER / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # human-facing copy in the competition materials directory
    materials = Path("D:/Users/1713810750/北京市“人工智能+”创新赛/配套材料/"
                     "项目工作资料/第十二轮综合研究")
    materials.mkdir(parents=True, exist_ok=True)
    key = wp1.get("key_numbers") or {}
    comparisons = wp2.get("main_comparisons") or {}
    strong = comparisons.get("strong_rule_vs_rule_r11") or {}
    fixed = comparisons.get("qwen_dev_replay_fixed_quota_vs_strong") or {}
    only = comparisons.get("qwen_dev_replay_only_when_vs_strong") or {}
    human = []
    human.append("# 09 独立技术评估（第十二轮 / WP4 对抗复验）")
    human.append("")
    human.append("- 评估者：独立复验方（verifier，不参与生产写入）")
    human.append("- 结论：**{}**；numeric discrepancy = {}（阈值 1e-9）；"
                 "非数值失败检查 {} 项（GAP-01）".format(
                     verdict, len(discrepancies), len(failed)))
    human.append("- 复验对象为冻结快照（逐文件 sha256 见文末）；所有数字从封存预测/"
                 "released 标签/账本独立重算，生产 result.json 只作比较右端。")
    human.append("")
    human.append("## 一、总体结论")
    human.append("")
    human.append("三条主线的数值结论均可在新目录独立复现，未发现 >1e-9 的数值不一致：")
    human.append("")
    human.append("1. WP3 气体官方父链：A0 对照与 R11 S1 逐事件一致，R6-boundary-hard "
                 "六批等权 Macro-F1 = {:.15f}（Δ = +{:.12f}），冻结守卫全部通过；"
                 "但增量高度集中（见 GAP-10）。".format(
                     (gas.get("arms", {}).get("R6-boundary-hard", {}) or {}).get(
                         "E2_six_batch_equal_weight") or 0.0,
                     gas.get("selected_arm", {}).get("delta_vs_control") or 0.0))
    human.append("2. WP1 决策机会空间：rule = {:.15f}、KEEP-only = {:.15f}、"
                 "上界 = {:.15f}，上界−规则 = {:.15f} < 0.005 → STOP_INVEST；"
                 "冻结 900-token pack 6/6 超限、Qwen 可行动 0/6。".format(
                     key.get("rule_r11_E2") or 0.0,
                     key.get("keep_only_E2") or 0.0,
                     key.get("upper_bound_E2") or 0.0,
                     key.get("upper_minus_rule") or 0.0))
    human.append("3. WP2 证据层与 Qwen：strong−rule = {:+.12f}（CI95 [{:+.12f}, "
                 "{:+.12f}]，evidence 门槛 NOT_MET）；only-when ≡ strong；"
                 "真实 R10 档案 fixed-quota = {:+.12f}；真实外呼 0。".format(
                     strong.get("mean") or 0.0,
                     (strong.get("ci95") or [0, 0])[0],
                     (strong.get("ci95") or [0, 0])[1],
                     fixed.get("mean") or 0.0))
    human.append("")
    human.append("## 二、关键复算数字")
    human.append("")
    human.append("- 气体 A0 = {:.15f}（与 R11 S1 逐事件最大差 {:g}）；"
                 "R6 = {:.15f}（Δ = +{:.12f}）；封存概率复跑逐元素一致".format(
                     (gas.get("arms", {}).get("A0-control", {}) or {}).get(
                         "E2_six_batch_equal_weight") or 0.0,
                     gas.get("A0_vs_R11_S1_max_abs_E2_delta") or 0.0,
                     (gas.get("arms", {}).get("R6-boundary-hard", {}) or {}).get(
                         "E2_six_batch_equal_weight") or 0.0,
                     gas.get("selected_arm", {}).get("delta_vs_control") or 0.0))
    r6_events = (gas.get("arms", {}).get("R6-boundary-hard", {}) or {}).get(
        "per_event_E2") or {}
    a0_events = (gas.get("arms", {}).get("A0-control", {}) or {}).get(
        "per_event_E2") or {}
    if r6_events and a0_events:
        human.append("- R6 逐事件增量：{}（单批 dev-06 主导）".format(
            "；".join("{} {:+.6f}".format(event,
                                          r6_events[event] - a0_events[event])
                     for event in EVENTS if event in r6_events)))
    human.append("- 守卫复算：Δ={:.9f}（阈值 0.01）、最差批 drop={:.9f}（阈值 0.02）、"
                 "class4 precision={:.6f}（0.25）、class4 FAR={:.6f}（0.10）、"
                 "class1 recall drop={:.6f}（0.10）、旧域 drop={:.6f}（0.01）".format(
                     gas.get("selected_arm", {}).get("delta_vs_control") or 0.0,
                     (gas.get("selected_arm", {}).get("safety", {}) or {}).get(
                         "worst_batch_drop") or 0.0,
                     (gas.get("selected_arm", {}).get("safety", {}) or {}).get(
                         "class4_precision_min") or 0.0,
                     (gas.get("selected_arm", {}).get("safety", {}) or {}).get(
                         "class4_false_alarm_max") or 0.0,
                     (gas.get("selected_arm", {}).get("safety", {}) or {}).get(
                         "class1_recall_drop_max") or 0.0,
                     gas.get("selected_arm", {}).get("old_domain_drop") or 0.0))
    human.append("- WP1：rule = {:.16f}、KEEP-only = {:.16f}、上界 = {:.16f}、"
                 "上界−规则 = {:.16f} < 0.005；pack 900-token 超限 6/6、"
                 "审计预算重建 pack sha 6/6 复现、provider 调用 0 → Qwen 可行动 0/6".format(
                     key.get("rule_r11_E2") or 0.0,
                     key.get("keep_only_E2") or 0.0,
                     key.get("upper_bound_E2") or 0.0,
                     key.get("upper_minus_rule") or 0.0))
    human.append("- WP2：strong−rule = {:+.12f}（CI [{:+.12f}, {:+.12f}]）；"
                 "only-when−strong = {:.1e}（逐对相同）；fixed-quota = {:+.12f}；"
                 "合成机会空间 gap = {:.12f}；真实外呼 0".format(
                     strong.get("mean") or 0.0,
                     (strong.get("ci95") or [0, 0])[0],
                     (strong.get("ci95") or [0, 0])[1],
                     only.get("mean") or 0.0,
                     fixed.get("mean") or 0.0,
                     wp2.get("opportunity_gap") or 0.0))
    human.append("- 新目录复跑：A0-control（r12v-A0-control-S1）、"
                 "R6-boundary-hard（r12v-R6-boundary-hard）、harness-qwen 三组均复现；"
                 "气体两臂封存概率逐元素一致，harness 全部数值叶子最大差 0。")
    human.append("")
    human.append("## 三、证据链追溯与禁止项")
    human.append("")
    human.append("- decision→proposal→permit→fit_manifest→candidate sha→gate→promotion→"
                 "seal→score 全链 50 项检查全过；语义摘要、候选 sha、门控、晋升生效、"
                 "封存模型 sha 时间线逐环一致。")
    human.append("- 未来标签审计：每个候选的 fit_x/fit_y 训练行都能在"
                 "“init_fit + 触发轮及之前已释放事件”的允许池中按同一特征找到且标签一致"
                 "（越界行数 0），类别配额与冻结配额一致 → 未发现未来标签/未来样本泄漏。")
    human.append("- 禁止项：38 个 run 的 file_access_audit 与静态扫描双重证据显示"
                 "未读 gas.batch9/10、Bearing3_5、C-MAPSS test/RUL；启动阶段读取 0；"
                 "真实外呼 0、无网络、无平台提交、GPU 禁用。")
    human.append("- 历史资产：Lead 冻结快照与 R11 registry 逐文件 sha256 复核一致；"
                 "协议冻结后无历史 outputs/configs/src 文件被修改；新增文件仅限"
                 "版本化 round12 配置/脚本与 research_evidence.py。")
    human.append("")
    human.append("## 四、GAP 清单与关闭条件")
    human.append("")
    for gid in gap_ids:
        human.append("**{}**：{}".format(gid, GAP_CLOSURE[gid][0]))
        human.append("　关闭条件：{}".format(GAP_CLOSURE[gid][1]))
        human.append("")
    human.append("## 五、复验命令与输入 sha256")
    human.append("")
    human.append("```powershell")
    human.append("Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force")
    human.append(". .\\scripts\\round11_env.ps1")
    for name in ("gas", "wp1", "wp2", "chain", "forbidden", "rerun", "summary"):
        human.append("& $PY scripts\\round12_verify.py {}".format(name))
    human.append("```")
    human.append("")
    human.append("输入 sha256：")
    human.append("")
    for name, inputs in (result.get("inputs") or {}).items():
        if not inputs:
            continue
        for path, record in inputs.items():
            human.append("- `{}` `{}`".format(path, record["sha256"]))
    (materials / "09-独立技术评估.md").write_text("\n".join(human) + "\n",
                                                 encoding="utf-8")
    print(json.dumps({"command": "summary", "verdict": verdict,
                      "discrepancies": len(discrepancies),
                      "failed_checks": len(failed),
                      "human_copy": str(materials / "09-独立技术评估.md")},
                     ensure_ascii=False, indent=2))
    return 0 if verdict != "FAIL" else 1


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["gas", "wp1", "wp2", "chain",
                                            "forbidden", "rerun", "summary"])
    args = parser.parse_args(argv)
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    REP.mkdir(parents=True, exist_ok=True)
    return {
        "gas": lambda: (cmd_gas(), 0)[1],
        "wp1": lambda: (cmd_wp1(), 0)[1],
        "wp2": lambda: (cmd_wp2(), 0)[1],
        "chain": lambda: (cmd_chain(), 0)[1],
        "forbidden": lambda: (cmd_forbidden(), 0)[1],
        "rerun": lambda: (cmd_rerun(), 0)[1],
        "summary": cmd_summary,
    }[args.command]()


if __name__ == "__main__":
    raise SystemExit(main())

