"""R28 acceptance recomputation for the final A/B/C ten-round simulation (read-only).

The script never trains, selects, promotes or tunes anything.  It reads the
machine-written final-run records, recomputes the independent audit numbers with
the frozen R26 identity, and compares them with the R27-accepted baseline and a
pre-registered acceptance spec.  It also verifies the Qwen record set and the
structural run contract (10 rounds, A_SIMULATED, locked terminal never scored,
selected checkpoint present, aux declarations recorded).

Usage:
    python scripts/r28_acceptance.py \
        --run-root outputs/experiments/r28-final-20261124 \
        --qwen-dir outputs/experiments/r28-qwen/final \
        --spec outputs/experiments/r28-final-20261124/acceptance-spec.json \
        --output outputs/experiments/r28-final-20261124
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]
from r26_independent_audit import audit_task  # noqa: E402

R27_BASELINE = {
    "A": {"primary": 0.9638660172037695},
    "B": {"primary": 636.5991808182206, "device_equal_mean_rmse": 416.80869225841815,
          "severe_overestimate_rate": 0.2537224538415724},
    "C": {"primary": 50.969998115584175, "nasa_score": 3785660200.5594893,
          "severe_overestimate_rate": 0.3345158597662771, "mae": 38.06446919974758,
          "device_equal_mean_rmse": 48.6289381001157},
}
SCOPE = "A_SIMULATED"
TASK_BY_DATASET = {"A": "classification", "B": "regression", "C": "regression"}


def sha(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_json(path):
    return json.loads(Path(path).read_bytes())


def git_state():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    try:
        tags = subprocess.check_output(["git", "tag", "--points-at", "HEAD"], cwd=ROOT,
                                       text=True).strip().splitlines()
    except subprocess.CalledProcessError:
        tags = []
    return {"head": head, "tags_at_head": tags}


def structural_checks(task, folder, config, completed, rows):
    problems = []
    if config.get("scope") != SCOPE:
        problems.append("scope_not_A_SIMULATED")
    if config.get("locked_terminal") != "NEVER_OPEN":
        problems.append("locked_terminal_not_NEVER_OPEN")
    if len(rows) != 10:
        problems.append("round_count_%d" % len(rows))
    if completed.get("rounds") != 10:
        problems.append("completed_rounds_not_10")
    if completed.get("terminal_rows_scored") not in (0, None):
        problems.append("terminal_rows_scored")
    if completed.get("scope") not in (None, SCOPE):
        problems.append("completed_scope")
    if not (folder / "selected.npz").is_file():
        problems.append("missing_selected_checkpoint")
    for row in rows:
        decision = row.get("decision") or {}
        experiment = decision.get("experiment") or {}
        if experiment.get("selection_action") not in ("KEEP", "PROMOTE", "ROLLBACK", "WAIT"):
            problems.append("round_%s_bad_selection_action" % row.get("round"))
        if experiment.get("training_action") not in ("TRAIN", "WAIT", "KEEP"):
            problems.append("round_%s_bad_training_action" % row.get("round"))
        aux = decision.get("r27") or decision.get("r27_decision") or {}
        if aux.get("attached") and not isinstance(aux.get("weight"), (int, float)):
            problems.append("round_%s_attached_without_weight" % (row.get("round"),))
    return problems


def audit_run(task, folder):
    rows = [json.loads(line) for line in (folder / "rounds.jsonl").read_bytes().splitlines()
            if line.strip()]
    config = load_json(folder / "frozen-config.json")
    completed = load_json(folder / "completed.json")
    audit = audit_task(task, folder)
    problems = structural_checks(task, folder, config, completed, rows)
    aux_rounds = []
    for row in rows:
        decision = row.get("decision") or {}
        aux = decision.get("r27") or decision.get("r27_decision")
        if isinstance(aux, dict):
            aux_rounds.append({
                "round": row.get("round"),
                "enabled": bool(aux.get("enabled")),
                "attached": bool(aux.get("attached")),
                "family": aux.get("family"),
                "weight": aux.get("weight"),
                "reason": aux.get("reason"),
                "attached_this_round": bool((row.get("decision") or {}).get("r27_aux")),
            })
    trained = [row for row in rows if row.get("candidate_request")]
    return {
        "task": task,
        "folder": str(folder),
        "config": {key: config.get(key) for key in
                   ("experiment", "task", "policy", "guard", "r27_mode", "r27_family")},
        "delivered_defaults": config.get("r27_delivered_defaults"),
        "extra_flags": {key: config.get(key) for key in
                        ("r27_start_round", "r27_params", "r27_blend_space")},
        "selected_sha256": completed.get("selected_sha256") or sha(folder / "selected.npz"),
        "trained_rounds": len(trained),
        "audit": audit,
        "aux_rounds": aux_rounds,
        "completed": {key: completed.get(key) for key in
                      ("rounds", "scope", "wall_seconds", "cpu_seconds", "terminal_rows_scored")},
        "structural_problems": problems,
    }


def compare(task, run, spec):
    audit = run["audit"]
    baseline = R27_BASELINE[task]
    rules = spec["tasks"][task]
    checks = []

    def add(name, value, ok, detail=None):
        checks.append({"check": name, "value": value, "ok": bool(ok), "detail": detail})

    aux_rounds = run.get("aux_rounds") or []
    attached = [item for item in aux_rounds if item.get("attached")]
    families = {item.get("family") for item in aux_rounds}
    required_family = rules.get("required_family")
    if required_family:
        add("required_family_attached", len(attached),
            required_family in families and len(attached) >= 1,
            "expected family %s attached in at least one round" % required_family)
    if rules.get("forbid_family_attach"):
        add("no_family_attached", len(attached), len(attached) == 0,
            "A keeps the pure MLP baseline; no nested family may attach")

    if task == "A":
        add("macro_f1_not_worse", audit.get("primary"),
            audit.get("primary") is not None
            and audit["primary"] >= baseline["primary"] + rules["min_delta"], 
            "baseline %.6f, min_delta %.6f" % (baseline["primary"], rules["min_delta"]))
        add("worst_batch_f1_not_worse", audit.get("worst_batch_f1"),
            audit.get("worst_batch_f1") is not None
            and audit["worst_batch_f1"] >= rules.get("baseline_worst_batch_f1", -1) - 1e-12,
            "baseline_worst_batch_f1 %s" % rules.get("baseline_worst_batch_f1"))
        add("min_class_recall_not_worse", audit.get("min_class_recall"),
            audit.get("min_class_recall") is not None
            and audit["min_class_recall"] >= rules.get("baseline_min_class_recall", -1) - 0.02,
            "baseline_min_class_recall %s" % rules.get("baseline_min_class_recall"))
    else:
        primary = audit.get("primary")
        improvement = None if not primary else (baseline["primary"] - primary) / baseline["primary"]
        add("rmse_improvement", improvement,
            improvement is not None and improvement >= rules["min_relative_gain"],
            "baseline %.6f, required >= %.4f" % (baseline["primary"], rules["min_relative_gain"]))
        if "device_equal_mean_rmse" in baseline:
            add("device_equal_mean_rmse_not_worse", audit.get("device_equal_mean_rmse"),
                audit.get("device_equal_mean_rmse") is not None
                and audit["device_equal_mean_rmse"] <= baseline["device_equal_mean_rmse"] *
                (1 + rules.get("max_device_equal_worse", 0.0)),
                "baseline %.6f" % baseline["device_equal_mean_rmse"])
        add("severe_overestimate_not_worse", audit.get("severe_overestimate_rate"),
            audit.get("severe_overestimate_rate") is not None
            and audit["severe_overestimate_rate"] <= baseline["severe_overestimate_rate"] +
            rules.get("max_severe_abs_worse", 0.0),
            "baseline %.6f" % baseline["severe_overestimate_rate"])
        if task == "B":
            strata = audit.get("groups") or {}
            for device, ceiling in rules.get("protected_devices", {}).items():
                value = (strata.get(device) or {}).get("rmse")
                add("protected_%s" % device, value,
                    value is not None and value <= ceiling,
                    "ceiling %.6f (R27 %.6f * %.3f)" % (
                        ceiling, baseline.get("device_rmse", {}).get(device, float("nan")),
                        rules.get("protected_tolerance", 1.0)))
            bins = audit.get("rul_bins") or {}
            for name, ceiling in rules.get("protected_bins", {}).items():
                value = (bins.get(name) or {}).get("rmse")
                add("protected_bin_%s" % name, value, value is not None and value <= ceiling,
                    "ceiling %.6f" % ceiling)
        if task == "C":
            add("nasa_not_worse", audit.get("nasa_score"),
                audit.get("nasa_score") is not None
                and audit["nasa_score"] <= baseline["nasa_score"] *
                (1 + rules.get("max_nasa_worse", 0.0)),
                "baseline %.6e" % baseline["nasa_score"])
            add("mae_not_worse", audit.get("mae"),
                audit.get("mae") is not None
                and audit["mae"] <= baseline["mae"] * (1 + rules.get("max_mae_worse", 0.0)),
                "baseline %.6f" % baseline["mae"])
            strata = audit.get("groups") or {}
            for fd, ceiling in rules.get("protected_fds", {}).items():
                value = (strata.get(fd) or {}).get("rmse")
                add("protected_%s" % fd, value, value is not None and value <= ceiling,
                    "ceiling %.6f" % ceiling)
    return {"checks": checks, "passed": all(item["ok"] for item in checks)}


def qwen_checks(folder):
    result = {"dir": str(folder), "problems": []}
    if not folder.is_dir():
        result["problems"].append("qwen_dir_missing")
        return result
    manifest = load_json(folder / "manifest.json")
    verification = load_json(folder / "fields-verification.json")
    records = [json.loads(line) for line in (folder / "records.jsonl").read_bytes().splitlines()
               if line.strip()]
    usage = manifest.get("usage") or {}
    result.update({
        "model_id": manifest.get("model_id"),
        "calls": usage.get("calls", manifest.get("calls")),
        "complete_records": usage.get("complete_records", manifest.get("complete_records")),
        "failed_records": usage.get("failed_records", manifest.get("failed_records")),
        "usage": usage,
        "complete": manifest.get("complete"),
        "all_passed": verification.get("all_passed"),
        "fields_present_count": verification.get("fields_present_count"),
        "confidence_present_count": verification.get("confidence_present_count"),
        "action_consistent_count": verification.get("action_consistent_count"),
        "records": len(records),
        "isolation": (manifest.get("isolation") or {}),
    })
    if result["model_id"] != "Qwen/Qwen3.8-27B":
        result["problems"].append("model_id_not_Qwen3.8-27B")
    if result["calls"] != 30 or result["complete_records"] != 30 or result["failed_records"] != 0:
        result["problems"].append("calls_not_30_complete")
    if result["all_passed"] is not True:
        result["problems"].append("fields_verification_failed")
    fields = result["fields_present_count"] or {}
    if (not isinstance(fields, dict) or any(value != 30 for value in fields.values())
            or len(fields) != 3):
        result["problems"].append("fields_count_not_30")
    if result["confidence_present_count"] != 30:
        result["problems"].append("confidence_count_not_30")
    if result["action_consistent_count"] != 30:
        result["problems"].append("action_consistency_not_30")
    isolation = result["isolation"]
    if not (isolation.get("qwen_decides_training_action") is False
            and isolation.get("qwen_decides_promotion") is False
            and isolation.get("actions_copied_from_real_record") is True):
        result["problems"].append("isolation_contract_violated")
    return result


def main(args):
    root = args.run_root
    spec = load_json(args.spec)
    runs = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (folder / "rounds.jsonl").exists() or not (folder / "completed.json").exists():
            continue
        config = load_json(folder / "frozen-config.json")
        task = config["task"]
        key = "%s-%s" % (config["experiment"], task)
        runs[key] = audit_run(task, folder)
        runs[key]["acceptance"] = compare(task, runs[key], spec)
    qwen = qwen_checks(args.qwen_dir)
    result = {
        "schema": "zhixun.r28-acceptance/1",
        "scope": SCOPE,
        "git": git_state(),
        "r27_baseline": R27_BASELINE,
        "runs": runs,
        "qwen": qwen,
    }
    ok = all(run["acceptance"]["passed"] and not run["structural_problems"]
             for run in runs.values()) and not qwen["problems"]
    result["verdict"] = "PASS" if ok else "CONDITIONAL_OR_FAIL"
    target = Path(args.output) / "acceptance.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"verdict": result["verdict"],
                      "runs": {key: {"passed": value["acceptance"]["passed"],
                                     "primary": value["audit"].get("primary")}
                               for key, value in runs.items()},
                      "qwen_problems": qwen["problems"]}, ensure_ascii=False, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--qwen-dir", required=True, type=Path)
    parser.add_argument("--spec", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    sys.exit(main(parser.parse_args()))
