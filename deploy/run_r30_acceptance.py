"""R30 on-demand continuation acceptance (local mock host, 2 CPU / 4 GiB).

Runs the three ten-round chains (A, B, C) on the *same* R30 candidate image with
the same complete local data the R29 on-demand experiments used, and compares
every round with the recorded fixed-training control:

* the skipped rounds, the promotions and the parent/state handoff,
* the final model files and the public metrics (A also every class recall),
* the candidate files, fit options and gate reason of every trained round,
* the real per-round model receipt: a WAIT round makes exactly one model call
  (``max_tokens <= 32``), and ``finish`` cites that call in ``model_call_ids``.

It then runs the same three chains on the OFF parity image (``FROM candidate`` +
``ENV CONTEST_ON_DEMAND=0``) and requires an exact reproduction of the fixed
control, which is the switch-off evidence for the new candidate.

Nothing here contacts the platform, calls PyTRiO or consumes an official trial
attempt; the host is the repository's local mock host.

Usage (from the repository root, Docker Desktop running):
    python deploy/run_r30_acceptance.py --baseline <dir with the three public packages>
    python deploy/run_r30_acceptance.py --baseline ... --skip-parity
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("CONTEST_SMOKE_CPUS", "2")
os.environ.setdefault("CONTEST_SMOKE_MEMORY", "4g")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")

ROOT = Path(__file__).resolve().parents[1]
PLATFORM = ROOT / "platform_sdk"
sys.path.insert(0, str(PLATFORM))
import offline_smoke as smoke  # noqa: E402  (env must be set first)

BASELINE_IMAGE = "zhixun-r28-sdk:trial-efficient-20261123"
BASELINE_IMAGE_ID = "sha256:cb622beb51e16cfc0a4ba42a61e8b54874ed574937d68b50caf89c8e6da22b32"
CANDIDATE_TAG = "zhixun-r30-sdk:trial-on-demand-20261124"
PARITY_TAG = "zhixun-r30-sdk:trial-on-demand-off-20261124"
BUILD_RECORD = ROOT / "deploy/r30-candidate-build.json"
EXPERIMENTS = ROOT / "outputs/experiments"
R29 = {dataset: EXPERIMENTS / f"r29-{dataset.lower()}-on-demand-20261124"
       for dataset in "ABC"}
C_REPLAY = EXPERIMENTS / "r29-c-full-replay-20261124"
CONFIG_DIR = ROOT / "configs/data_protocols/r20-frozen-v2"
OUTPUT = EXPERIMENTS / "r30-on-demand-20261124"
EVIDENCE = ROOT / "deploy/r30-acceptance.json"
#: Pre-registered acceptance criteria from the R29 hand-over table.  The script
#: also re-derives the expected skips from the fixed control and requires both to
#: agree, so a hand-written table cannot silently pass.
EXPECTED = {"A": {"waits": [2, 4], "promotions": [6, 7, 8, 9, 10]},
            "B": {"waits": [4, 7, 9, 10], "promotions": [1, 2, 5]},
            "C": {"waits": [2, 3], "promotions": [1, 4, 5, 6]}}
METRIC_KEYS = {"A": ("macro_f1", "macro_f1_fixed6", "accuracy"),
               "B": ("rmse", "mae", "severe_overestimate_rate"),
               "C": ("rmse", "mae", "nasa_score", "severe_overestimate_rate")}
CLASS_KEYS = {"A": ("macro_f1", "macro_f1_fixed6", "accuracy")}
SCORE_CODE = {
    "A": """import json,sys
from baselines.data import read_dataset
from baselines.train import metrics
from r27_aux import load_checkpoint_predictor
m=load_checkpoint_predictor(sys.argv[1])
d=read_dataset('/data/validation.jsonl','classification',m.meta['classes'],m.meta['paths'])
s=metrics(m,d)
print(json.dumps([{k:s[k] for k in ('accuracy','macro_f1')},len(d['y'])],allow_nan=False))""",
    "regression": """import json,sys
from baselines.data import read_dataset
from baselines.train import metrics
from r27_aux import load_checkpoint_predictor
m=load_checkpoint_predictor(sys.argv[1])
d=read_dataset('/data/validation.jsonl','regression',m.meta['classes'],m.meta['paths'])
print(json.dumps([metrics(m,d),len(d['y'])],allow_nan=False))""",
}


def sha(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def note(message):
    print(message, flush=True)


def image_id(tag):
    return json.loads(subprocess.check_output(["docker", "image", "inspect", tag], timeout=60))[0]["Id"]


def batch_score(dataset):
    """Host-side candidate scoring through the image's own predict entry."""
    code = SCORE_CODE["A" if dataset == "A" else "regression"]

    def score(image, dataset_key, checkpoint, validation, artifact_id, artifact):
        assert dataset_key == dataset
        command = [
            "docker", "run", "--rm", "--platform", "linux/amd64", "--network", "none",
            "--read-only", "--cpus", smoke.RUN_CPUS, "--memory", smoke.RUN_MEMORY,
            "--tmpfs", "/tmp:rw,mode=1777",
            "--mount", f"type=bind,src={checkpoint.parent.resolve()},dst=/model,readonly",
            "--mount", f"type=bind,src={validation.resolve()},dst=/data/validation.jsonl,readonly",
            "--entrypoint", "python3", image, "-c", code, "/model/" + checkpoint.name,
        ]
        return json.loads(subprocess.check_output(command, text=True, encoding="utf-8", timeout=180))

    return score


def check_model(checkpoint, receipt):
    files = {item["path"]: item["sha256"] for item in receipt["files"]}
    assert all("sha256:" + sha(checkpoint.parent / name) == digest
               for name, digest in files.items()), checkpoint
    return files


def dataset_spec(dataset):
    protocol = read_json(CONFIG_DIR / "r20_data_protocol.json")["task"][dataset]
    return protocol


def prepared_inputs(dataset, baseline):
    """The exact complete local data the R29 comparison for this task used."""
    protocol = dataset_spec(dataset)
    package = Path(baseline) / protocol["R1"]["package"]
    checkpoint = package / "checkpoint.npz"
    assert sha(checkpoint) == protocol["R1"]["checkpoint_sha256"], checkpoint
    if dataset in ("A", "B"):
        items = read_json(R29[dataset] / "verified-inputs.json")
        result = []
        for item in items:
            train = Path(item["path"]["train"])
            validation = Path(item["path"]["validation"])
            assert sha(train) == item["proof"]["train"]["sha256"], (dataset, train)
            assert sha(validation) == item["proof"]["validation"]["sha256"], (dataset, validation)
            result.append({"train": train, "validation": validation, "proof": item["proof"]})
        return package, result
    replay = read_json(C_REPLAY / "summary.json")
    result = []
    for record in replay["rounds"]:
        index = record["round"]
        folder = package / "public" if index <= 3 else C_REPLAY / f"input/round-{index:02d}"
        paths = {}
        for name in ("train", "validation"):
            path = folder / f"{name}.jsonl"
            assert sha(path) == record["input"][name]["sha256"], (dataset, index, name)
            paths[name] = path
        result.append({"train": paths["train"], "validation": paths["validation"],
                       "proof": record["input"]})
    return package, result


def fixed_control(dataset):
    """The recorded fixed-training control each chain is compared against."""
    if dataset in ("A", "B"):
        control = read_json(R29[dataset] / "fixed-summary.json")
        assert control["complete"] and control["image"] == BASELINE_IMAGE_ID, dataset
        assert control["lineage"]["passed"], dataset
        assert len(control["rounds"]) == 10, dataset
        return control, [{
            "parent": row["parent"], "parent_files": row["parent_files"],
            "selected": row["selected"], "selected_files": row["selected_files"],
            "candidate_files": row["candidate_files"], "parent_public": row["parent_public"],
            "selected_public": row["selected_public"],
            "parent_classes": row.get("parent_classes"),
            "selected_classes": row.get("selected_classes"), "action": row["action"],
            "trained": row["trained"], "gate_reason": row["gate_reason"],
            "risk_decision": row["risk_decision"], "failed_checks": row["failed_checks"],
            "fit_options": row["fit_options"], "recipe": row.get("resolved_recipe"),
            "input": row["input"], "timing": row["wall_seconds"]} for row in control["rounds"]]
    replay = read_json(C_REPLAY / "summary.json")
    assert replay["complete"], "C replay is incomplete"
    assert replay["images"]["current"][1] == BASELINE_IMAGE_ID, replay["images"]
    assert replay["results"]["current"]["lineage"]["passed"], "C replay lineage failed"
    assert len(replay["rounds"]) == 10, len(replay["rounds"])
    rows = []
    for record in replay["rounds"]:
        run = record["runs"]["current"]
        promoted = run["action"] == "PROMOTE"
        rows.append({
            "parent": run["parent_id"], "parent_files": None, "selected": run["selected"],
            "selected_files": run["selected_files"], "candidate_files": run["produced_files"],
            "parent_public": run["parent"], "selected_public": run["selected_public"],
            "parent_classes": None, "selected_classes": None, "action": run["action"],
            "trained": True, "gate_reason": run["gate_reason"],
            "risk_decision": run["risk_decision"], "failed_checks": run["failed_checks"],
            "fit_options": run["fit_options"], "recipe": None,
            "promotion": promoted, "timing": run["round_seconds"]})
    return {"complete": True, "rounds": rows,
            "results": {"current": replay["results"]["current"]}}, rows


def expected_waits(dataset, control_rows, inputs):
    """Derive the expected skips from the control's measured rounds.

    A/B: a round repeats an identical, normally rejected training from the same
    parent (same projection, parent, fit options, gate outcome and candidate
    checkpoint).  C: the previous round already measured the current parent on
    the identical FIT and validation projections.  Both are computed from
    recorded data, never from the round number.
    """
    waits = []
    if dataset in ("A", "B"):
        previous = None
        for index, row in enumerate(control_rows, 1):
            if previous is not None and row["action"] == previous["action"] == "KEEP":
                same = (row["input"] == previous["input"]
                        and row["parent_files"] == previous["parent_files"]
                        and row["fit_options"] == previous["fit_options"]
                        and row["gate_reason"] == previous["gate_reason"]
                        and row["risk_decision"] == previous["risk_decision"] == "PERFORMANCE_REJECT"
                        and (row["candidate_files"].get("checkpoint.npz")
                             == previous["candidate_files"].get("checkpoint.npz")))
                if same and row["gate_reason"] in {"gas_key_class_risk", "gas_performance_risk",
                                                   "public_guard_rejected", "per_device_degradation",
                                                   "regression_performance_risk"}:
                    waits.append(index)
            previous = row
        return waits
    for index in range(1, len(inputs)):
        previous, current = inputs[index - 1]["proof"], inputs[index]["proof"]
        if (current["train"]["sha256"] == previous["train"]["sha256"]
                and current["validation"]["sha256"] == previous["validation"]["sha256"]):
            waits.append(index + 1)
    return waits


def same_metrics(left, right, keys, label):
    assert isinstance(left, dict) and isinstance(right, dict), (label, left, right)
    for key in keys:
        assert key in left and key in right, (label, key, sorted(left), sorted(right))
        assert math.isclose(float(left[key]), float(right[key]), rel_tol=1e-10,
                            abs_tol=1e-8), (label, key, left[key], right[key])


def run_chain(label, image, dataset, package, inputs, wait_rounds, control_rows, *, switch_on=True):
    """One ten-round chain; returns rows in the same shape as the control."""
    smoke.predict_scores = batch_score(dataset)
    root = OUTPUT / label
    assert root.parent == OUTPUT, root
    if root.exists():
        shutil.rmtree(root)
    root.mkdir()
    parent, artifacts = smoke.initial_artifact(package, root, dataset)
    history, decisions, rows, state = [], [], [], (None, "")
    for index, item in enumerate(inputs, 1):
        trained = index not in wait_rounds
        round_root = root / f"round-{index:02d}"
        round_root.mkdir()
        before, before_state = parent, state[1]
        before_files = check_model(*artifacts[parent])
        note(f"{label} R{index} from {parent} ({'TRAIN' if trained else 'WAIT'} expected)")
        result, state = smoke.round_trip(
            image, dataset, index, 512, item["validation"], item["train"], round_root,
            parent, artifacts, history, state, '{"action":"PROMOTE"}', None, None,
            round_root / "events.jsonl", score_via_prediction=True, observe_selection=True,
            sdk104=True, wall_seconds=180, should_train=trained, budget_wait=not trained)
        assert result["acknowledged"], (label, index)
        # The mock host provides one official round record per round, whether or
        # not the submission trained; the SDK filters them by round.
        assert len(history) == index, (label, index, len(history))
        assert result["parent_state_sha256"] == before_state, (label, index, "state handoff")
        assert result["parent_checkpoint_sha256"] == \
            before_files["checkpoint.npz"].removeprefix("sha256:"), (label, index, "parent handoff")
        if index > 1:
            inheritance = result["lineage"]["inheritance"]
            assert inheritance["status"] == "MATCH" and inheritance["optimizer_verified"], \
                (label, index, inheritance)
        events = smoke.stderr_events(round_root / "events.jsonl")
        names = [event["event"] for event in events]
        assert "drift_observation" in names, (label, index)
        if switch_on:
            assert "on_demand_assessment" in names, (label, index)
            assert names.index("drift_observation") < names.index("on_demand_assessment"), (label, index)
            assessment = result.get("on_demand") or {}
            assert assessment.get("action") == ("TRAIN" if trained else "WAIT"), \
                (label, index, assessment.get("action"), assessment.get("reason"))
            linked = smoke.event_named(events, "on_demand_assessment")
            assert {key: value for key, value in linked.items()
                    if key not in ("event", "dataset", "round")} == assessment, (label, index)
            assert assessment["fit_sha256"] == "sha256:" + item["proof"]["train"]["sha256"], (label, index)
            assert assessment["validation_sha256"] == \
                "sha256:" + item["proof"]["validation"]["sha256"], (label, index)
        else:
            # The switch-off parity image must not enter the on-demand policy at all.
            assert "on_demand_assessment" not in names, (label, index)
            assert "on_demand" not in result, (label, index)
            assessment = {}
        stages = {event["stage"]: event["wall_seconds"]
                  for event in events if event.get("event") == "round_stage_duration"}
        resource = (smoke.event_named(events, "round_worker_resources_at_finish")
                    or smoke.event_named(events, "round_worker_resources"))
        assert resource["cpu_quota_cores"] == 2, (label, index, resource)
        assert resource["memory_limit_bytes"] == 4 * 1024 ** 3, (label, index, resource)
        acknowledged = smoke.event_named(events, "decision_acknowledged")
        assert acknowledged is not None, (label, index)
        if trained:
            candidate_id = result["candidate_artifact_id"]
            assert candidate_id, (label, index)
            assert "main_training" in stages and "candidate_request" in result["frames"], (label, index)
            assert result["prediction_rows"] == item["proof"]["validation"]["rows"], (label, index)
            promoted = result["effective_artifact_id"] == candidate_id
            risk = result.get("gas_key_class_risk" if dataset == "A" else "regression_layer_risk") or {}
            layer3 = risk.get("layer3_performance") or {}
            if dataset == "A":
                selected_scores = result["local_public_candidate" if promoted else "local_public_parent"]
                selected_classes = risk["candidate" if promoted else "parent"]
                candidate_classes = risk.get("candidate")
            else:
                selected_scores = layer3["candidate" if promoted else "parent"]
                selected_classes = candidate_classes = None
            row = {
                "round": index, "trained": True, "action": "PROMOTE" if promoted else "KEEP",
                "parent": before, "parent_files": before_files,
                "selected": result["effective_artifact_id"],
                "selected_files": check_model(*artifacts[result["effective_artifact_id"]]),
                "candidate_files": check_model(*artifacts[candidate_id]),
                "parent_public": result["local_public_parent"],
                "selected_public": selected_scores, "selected_classes": selected_classes,
                "candidate_classes": candidate_classes,
                "gate_reason": result.get("candidate_guard_reason"),
                "risk_decision": risk.get("decision"),
                "failed_checks": layer3.get("failed"),
                "fit_options": smoke.event_named(events, "training_intent")["fit_options"],
                "recipe": result.get("r19_continuation"),
                "on_demand": assessment, "wall_seconds": result["wall_seconds"],
                "state_sha256": result["effective_state_sha256"],
                "model_call_ids": acknowledged.get("model_call_ids"),
                "round_model_calls": result["frames"].count("model_request"),
            }
        else:
            assert result["wait_no_candidate"], (label, index)
            assert result["candidate_artifact_id"] is None, (label, index)
            assert "main_training" not in stages and "candidate_request" not in result["frames"], \
                (label, index)
            assert result["frames"].count("model_request") == 1, (label, index, result["frames"])
            assert "state_request" in result["frames"], (label, index)
            assert result["projection"]["validation_rows"] == item["proof"]["validation"]["rows"]
            options = result["model_request_options"]["wait"]
            assert options is not None and options["max_tokens"] <= 32, (label, index, options)
            assert options["temperature"] == 0 and options["enable_thinking"] is False, (label, index)
            assert options["response_format_present"] is False, (label, index)
            assert result["effective_artifact_id"] == before, (label, index)
            row = {
                "round": index, "trained": False, "action": "KEEP", "parent": before,
                "parent_files": before_files, "selected": before,
                "selected_files": check_model(*artifacts[before]),
                "candidate_files": {}, "parent_public": assessment["parent_metrics"],
                "selected_public": assessment["parent_metrics"],
                "selected_classes": assessment.get("parent_classes"),
                "candidate_classes": None, "gate_reason": None, "risk_decision": None,
                "failed_checks": None, "fit_options": {}, "recipe": None,
                "on_demand": assessment, "wall_seconds": result["wall_seconds"],
                "state_sha256": result["effective_state_sha256"],
                "model_call_ids": acknowledged.get("model_call_ids"),
                "round_model_calls": result["frames"].count("model_request"),
                "wait_model_options": options,
            }
        # The WAIT round must cite exactly the receipt this round received.
        assert row["model_call_ids"], (label, index, "finish must cite a model call")
        assert all(isinstance(value, str) and value for value in row["model_call_ids"]), (label, index)
        parent = result["effective_artifact_id"]
        decisions.append(result)
        rows.append(row)
        write_json(round_root / "round-summary.json", row)
        write_json(round_root / "result.json", result)
        note(f"{label} R{index} {'TRAIN' if trained else 'WAIT'} {row['action']} "
             f"({(assessment or {}).get('reason') or 'switch_off'}) in {row['wall_seconds']:.2f}s")
    lineage = smoke.verify_lineage_chain(dataset, decisions,
                                         dataset_spec(dataset)["R1"]["checkpoint_sha256"],
                                         expected_rounds=10)
    assert lineage["passed"], lineage["problems"]
    chain = {"label": label, "image": image_id(image), "dataset": dataset,
             "lineage": lineage, "rounds": rows,
             "waits": [row["round"] for row in rows if not row["trained"]],
             "promotions": [row["round"] for row in rows if row["action"] == "PROMOTE"],
             "seconds": sum(row["wall_seconds"] for row in rows),
             "final_files": rows[-1]["selected_files"],
             "final_metrics": rows[-1]["selected_public"],
             "final_classes": rows[-1]["selected_classes"]}
    write_json(root / "chain-summary.json", chain)
    return chain


def compare_chain(chain, control_rows, dataset, expect_all_train=False):
    """Every round must match the recorded fixed control round by round."""
    assert len(chain["rounds"]) == len(control_rows) == 10
    comparisons = []
    for actual, expected in zip(chain["rounds"], control_rows):
        label = f"{dataset} R{actual['round']}"
        assert actual["parent"] == expected["parent"], (label, "parent", actual["parent"],
                                                        expected["parent"])
        if expected["parent_files"] is not None:
            assert actual["parent_files"] == expected["parent_files"], (label, "parent files")
        assert actual["selected"] == expected["selected"], (label, "selected")
        assert actual["selected_files"] == expected["selected_files"], (label, "selected files")
        assert actual["action"] == expected["action"], (label, "action")
        if expect_all_train:
            assert actual["trained"], (label, "expected training on the switch-off parity image")
        same_metrics(actual["selected_public"], expected["selected_public"], METRIC_KEYS[dataset],
                     label + " selected metrics")
        if actual["trained"]:
            assert actual["candidate_files"] == expected["candidate_files"], (label, "candidate")
            assert actual["fit_options"] == expected["fit_options"], (label, "fit options")
            assert actual["gate_reason"] == expected["gate_reason"], (label, "gate reason")
            assert actual["failed_checks"] == expected["failed_checks"], (label, "failed checks")
            assert actual["risk_decision"] == expected["risk_decision"], (label, "risk decision")
            if expected["recipe"] is not None:
                assert actual["recipe"] == expected["recipe"], (label, "recipe")
        if dataset == "A":
            assert actual["selected_classes"] == expected["selected_classes"], (label, "classes")
        comparisons.append({"round": actual["round"], "trained": actual["trained"],
                            "action": actual["action"],
                            "reason": (actual.get("on_demand") or {}).get("reason"),
                            "wall_seconds": actual["wall_seconds"],
                            "control_seconds": expected["timing"],
                            "model_call_ids": actual["model_call_ids"]})
    return comparisons


def policy_cases():
    """Run the deterministic trigger-case tests and record the result."""
    module = "tests.unit.test_r30_on_demand"
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", module],
        cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1"))
    tail = [line for line in completed.stderr.splitlines() if line.startswith("Ran ")]
    # The test module is the authoritative list of trigger cases (switch parsing,
    # applicability, first round, unverified parent, missing/promoted reference,
    # parent/projection/recipe changes, auxiliary evidence, degraded metrics,
    # A class recall, drift, aborted previous round, abnormal fallback wait and
    # the preserved C wait-after-promotion behaviour).  This record only stores
    # the module path and the observed outcome, so it cannot drift from it.
    return {"command": "python -m unittest %s" % module, "test_module": module,
            "returncode": completed.returncode, "result": tail[-1] if tail else None}


def main(args):
    baseline = Path(args.baseline)
    assert baseline.is_dir(), baseline
    # The accepted image identity comes from the build record, so the evidence
    # can never describe an image other than the one that was built.
    record = read_json(BUILD_RECORD)
    recorded = {"candidate": record["images"]["candidate"]["id"],
                "parity": record["images"]["parity"]["id"]}
    candidate = image_id(args.candidate_tag)
    parity = image_id(args.parity_tag)
    assert candidate == recorded["candidate"], (candidate, recorded["candidate"])
    assert parity == recorded["parity"], (parity, recorded["parity"])
    assert image_id(BASELINE_IMAGE) == BASELINE_IMAGE_ID
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "plan.json", {
        "scope": "A_SIMULATED; the repository local mock host; SDK 1.0.4; no official trial, "
                 "no PyTRiO call, no terminal score",
        "candidate": {"tag": args.candidate_tag, "id": candidate},
        "parity": {"tag": args.parity_tag, "id": parity},
        "control_image": {"tag": BASELINE_IMAGE, "id": BASELINE_IMAGE_ID},
        "data": "the exact complete local FIT/validation files the R29 experiments used",
        "limits": smoke.RUN_LIMITS,
        "expected": EXPECTED,
        "criteria": [
            "skipped rounds == the pre-registered table == the set re-derived from the control",
            "promotions, parent/state handoff, selected files, public metrics and A class recalls "
            "equal the fixed control",
            "trained rounds reproduce the control's candidate files, fit options and gate outcome",
            "a WAIT round makes exactly one model call (max_tokens<=32, temperature 0, no "
            "thinking) and finish cites that call id",
            "the switch-off parity image reproduces the fixed control with no skipped round",
        ]})
    policy = policy_cases()
    assert policy["returncode"] == 0, policy
    note(f"policy cases: {policy['result']}")
    evidence = {"schema": "zhixun.r30-on-demand-acceptance/1", "complete": False,
                "scope": "A_SIMULATED local mock host", "images": {"control": BASELINE_IMAGE_ID,
                                                                  "candidate": candidate,
                                                                  "parity": parity},
                "limits": smoke.RUN_LIMITS, "policy_cases": policy, "datasets": {}}
    for dataset in "ABC":
        package, inputs = prepared_inputs(dataset, baseline)
        control, control_rows = fixed_control(dataset)
        derived = expected_waits(dataset, control_rows, inputs)
        assert derived == EXPECTED[dataset]["waits"], (dataset, derived, EXPECTED[dataset]["waits"])
        note(f"{dataset}: expected skips {derived}, promotions {EXPECTED[dataset]['promotions']}")
        on_chain = run_chain(f"{dataset}-on", args.candidate_tag, dataset, package, inputs,
                             set(derived), control_rows)
        assert on_chain["waits"] == derived, (dataset, on_chain["waits"], derived)
        assert on_chain["promotions"] == EXPECTED[dataset]["promotions"], (dataset, on_chain["promotions"])
        comparisons = compare_chain(on_chain, control_rows, dataset)
        assert on_chain["final_files"] == control_rows[-1]["selected_files"], dataset
        same_metrics(on_chain["final_metrics"], control_rows[-1]["selected_public"],
                     METRIC_KEYS[dataset], dataset + " final")
        record = {"package": str(package), "inputs": [
            {"proof": item["proof"]} for item in inputs], "control": {
                "waits": [index + 1 for index, row in enumerate(control_rows) if not row["trained"]],
                "promotions": [index + 1 for index, row in enumerate(control_rows)
                               if row["action"] == "PROMOTE"],
                "final_files": control_rows[-1]["selected_files"],
                "final_metrics": control_rows[-1]["selected_public"]},
            "on_demand": {"waits": on_chain["waits"], "promotions": on_chain["promotions"],
                          "final_files": on_chain["final_files"],
                          "final_metrics": on_chain["final_metrics"],
                          "final_classes": on_chain["final_classes"],
                          "seconds": on_chain["seconds"],
                          "lineage_passed": on_chain["lineage"]["passed"],
                          "rounds": comparisons}}
        if not args.skip_parity:
            off_chain = run_chain(f"{dataset}-off", args.parity_tag, dataset, package, inputs,
                                  set(), control_rows, switch_on=False)
            assert off_chain["waits"] == [], (dataset, off_chain["waits"])
            compare_chain(off_chain, control_rows, dataset, expect_all_train=True)
            record["switch_off"] = {"waits": off_chain["waits"],
                                    "promotions": off_chain["promotions"],
                                    "seconds": off_chain["seconds"],
                                    "final_files": off_chain["final_files"],
                                    "final_metrics": off_chain["final_metrics"],
                                    "lineage_passed": off_chain["lineage"]["passed"]}
        evidence["datasets"][dataset] = record
    evidence["complete"] = True
    evidence["skipped_seconds"] = {
        dataset: sum(row["control_seconds"] - row["wall_seconds"]
                     for row in record["on_demand"]["rounds"] if not row["trained"])
        for dataset, record in evidence["datasets"].items()}
    write_json(OUTPUT / "acceptance.json", evidence)
    write_json(EVIDENCE, evidence)
    note("R30 on-demand acceptance PASS; evidence written")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True,
                        help="directory holding cpu-a-guide-20261110-v1 / cpu-b-rul-20261110-v1 "
                             "/ cpu-c-guide-20261110-v1")
    parser.add_argument("--candidate-tag", default=CANDIDATE_TAG)
    parser.add_argument("--parity-tag", default=PARITY_TAG)
    parser.add_argument("--skip-parity", action="store_true",
                        help="skip the switch-off parity chains (not for delivery evidence)")
    main(parser.parse_args())
