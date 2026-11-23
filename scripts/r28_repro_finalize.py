"""R28-A verification: assemble repro.json from the R28 reproduction evidence.

Reads machine-written records only (frozen-config.json / completed.json /
rounds.jsonl, the comparison JSON from scripts/r28_repro_compare.py, the pytest
log, the current tracked-tree hashes) and writes a single dense evidence file
``outputs/experiments/r28-repro/repro.json``.  It also re-runs the delivery
identity check read-only (``--check`` never writes) and records its verdict.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

PLATFORM_ENTRY = "python3 /app/harness.py"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


def read_rows(folder):
    return [json.loads(line) for line in
            (Path(folder) / "rounds.jsonl").read_bytes().splitlines() if line.strip()]


def git(*arguments):
    result = subprocess.run(["git", *arguments], cwd=str(ROOT),
                            capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else None


def delivery_identity():
    process = subprocess.run(
        [sys.executable, "platform_sdk/delivery_identity.py", "--check"],
        cwd=str(ROOT), capture_output=True, text=True)
    lines = [line for line in process.stdout.splitlines() if line.strip()]
    return {"command": "python platform_sdk/delivery_identity.py --check",
            "exit_code": process.returncode,
            "ok": process.returncode == 0,
            "tail": lines[-4:],
            "manifest_sha256": sha(ROOT / "platform_sdk/delivery-identity.json"),
            "manifest_git_status": git("status", "--porcelain", "--",
                                       "platform_sdk/delivery-identity.json")}


def pytest_facts(log_path):
    path = Path(log_path)
    if not path.exists():
        return {"log": str(path), "present": False}
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")  # PowerShell Tee-Object writes UTF-16LE here
    else:
        text = raw.decode("utf-8", errors="replace")
    totals = None
    for line in reversed(text.splitlines()):
        stripped = line.strip()
        if " passed" in stripped and ("failed" in stripped or "warning" in stripped
                                      or "passed in" in stripped):
            totals = stripped
            break
    failures = [line.strip() for line in text.splitlines() if line.startswith("FAILED ")]
    return {"log": str(path), "present": True, "totals_line": totals,
            "failures": failures, "log_sha256": sha(path)}


def _plan_journal(folder):
    """(round, r27_mode, plan_reason, start_round, attached, weight) per round."""
    path = Path(folder) / "rounds.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
    journal = []
    for row in rows:
        record = row["decision"].get("r27_decision") or {}
        plan = record.get("plan") or {}
        journal.append([row["round"], plan.get("r27_mode"), plan.get("reason"),
                        plan.get("start_round"), record.get("attached"), record.get("weight")])
    return journal


def final_acceptance():
    """Lead's final acceptance record + Qwen final record manifest (read-only)."""
    acceptance_path = ROOT / "outputs/experiments/r28-final-20261124/acceptance.json"
    qwen_dir = ROOT / "outputs/experiments/r28-qwen/final"
    qwen_manifest_path = qwen_dir / "manifest.json"
    payload = {"acceptance_path": str(acceptance_path),
               "qwen_dir": str(qwen_dir)}
    if acceptance_path.exists():
        acceptance = read_json(acceptance_path)
        payload["acceptance"] = {
            "schema": acceptance.get("schema"),
            "verdict": acceptance.get("verdict"),
            "git": acceptance.get("git"),
            "r27_baseline": acceptance.get("r27_baseline"),
            "runs": {name: {"task": run.get("task"), "folder": run.get("folder"),
                            "config": run.get("config"),
                            "rounds": len(run.get("rounds") or []) if isinstance(run.get("rounds"), list) else None}
                     for name, run in (acceptance.get("runs") or {}).items()},
            "qwen": acceptance.get("qwen"),
            "sha256": sha(acceptance_path),
        }
    if qwen_manifest_path.exists():
        manifest = read_json(qwen_manifest_path)
        payload["qwen_manifest"] = {
            "path": str(qwen_manifest_path),
            "sha256": sha(qwen_manifest_path),
            "schema": manifest.get("schema"),
            "model_id": manifest.get("model_id"),
            "records": manifest.get("records"),
            "expected_records": manifest.get("expected_records"),
            "complete": manifest.get("complete"),
            "usage": manifest.get("usage"),
            "plans_sha256": manifest.get("plans_sha256"),
            "run_dirs": manifest.get("run_dirs"),
            "attempts": {key: manifest.get("attempts", {}).get(key)
                         for key in ("total_sampling_calls", "retried_calls")},
            "isolation": manifest.get("isolation"),
            "field_verification_summary": manifest.get("field_verification"),
        }
    return payload


def frozen_gate(pairs, repro_root, r27_root):
    """Final frozen-code declaration, on-disk verification, contracts and gate verdicts."""
    declaration_path = ROOT / "outputs/experiments/r28-final-20261124/final-code-hashes.json"
    previous_path = ROOT / "outputs/experiments/r28-c/frozen-code.json"
    declaration = read_json(declaration_path) if declaration_path.exists() else None
    declared = {}
    if declaration:
        for name, value in declaration.items():
            if isinstance(value, str):
                declared[name] = value.removeprefix("sha256:")
    extra = ("platform_sdk/numpy_family.py",
             "platform_sdk/contest_submission.py",
             "platform_sdk/delivery-identity.json")
    paths = tuple(declared) + extra
    on_disk = {name: sha(ROOT / name) if (ROOT / name).exists() else None
               for name in paths}
    verified = {name: (on_disk[name] == declared[name] if name in declared else None)
                for name in paths if name in declared}
    gate = {"declaration_path": str(declaration_path),
            "previous_declaration_path": str(previous_path) if previous_path.exists() else None,
            "declaration": declared,
            "on_disk_sha256": on_disk,
            "declared_matches_on_disk": verified,
            "all_declared_match": all(value for value in verified.values()),
            "extra_on_disk_sha256": {name: on_disk[name] for name in extra},
            "arms": {}}
    try:
        if str(ROOT / "platform_sdk") not in sys.path:
            sys.path.insert(0, str(ROOT / "platform_sdk"))
        import aux_family
        gate["aux_family_extension_status"] = getattr(aux_family, "EXTENSION_STATUS", None)
        gate["aux_family_backends"] = sorted(getattr(aux_family, "BACKENDS", {}).keys())
    except Exception as exc:  # pragma: no cover - diagnostics only
        gate["aux_family_extension_status"] = "import failed: %r" % (exc,)
        gate["aux_family_backends"] = None
    probe = ROOT / "outputs/experiments/r28-repro/_provenance/delivered-defaults-probe.json"
    gate["delivered_defaults_probe"] = read_json(probe) if probe.exists() else None
    for name in ("simulated-final-post-write-check.json",
                 "simulated-post-write-check.json"):
        simulation = ROOT / "outputs/experiments/r28-repro/_simulated" / name
        if simulation.exists():
            gate.setdefault("delivery_simulations", {})[name] = read_json(simulation)
    gate["pytest_final"] = pytest_facts(ROOT / "outputs/r28-pytest-final4.log")
    summary_path = Path(repro_root) / "summary.json"
    gate["summarize_summary"] = str(summary_path) if summary_path.exists() else None
    gate["r27_start_round_nuance"] = {
        "note": "documented known limitation (Lead decision): --r27-start-round 1 is a sentinel and "
                "is not exported, so explicit-env reruns inherit the per-dataset delivered start "
                "round; R27 E2-B output parity is nonetheless exact (R27 r1 probe attached nothing) "
                "and start=1 semantic equivalence was proven with an in-memory forced wrapper.",
        "r27_journal": _plan_journal(ROOT / "outputs/experiments/r27-final-20261123/E2-B"),
        "final_run_journal": _plan_journal(Path(repro_root) / "E2-B"),
        "controlled_start1_journal": _plan_journal(
            ROOT / "outputs/experiments/r28-repro/_e2b-start1-controlled/E2-B"),
        "controlled_start1_comparison": (
            read_json(ROOT / "outputs/experiments/r28-repro/_e2b-start1-controlled/comparison.json")
            if (ROOT / "outputs/experiments/r28-repro/_e2b-start1-controlled/comparison.json").exists()
            else None),
        "cli_start_round_1_noop_run": str(
            ROOT / "outputs/experiments/r28-repro/_start-round-flag-noop/E2-B-cli-start-round-1"),
    }
    return gate



def arm_facts(repro_root, r27_root, arm, r27_arm):
    repro_dir = Path(repro_root) / arm
    r27_dir = Path(r27_root) / r27_arm
    facts = {"repro_dir": str(repro_dir), "r27_dir": str(r27_dir),
             "present": repro_dir.exists()}
    if not facts["present"]:
        return facts
    completed = read_json(repro_dir / "completed.json")
    config = read_json(repro_dir / "frozen-config.json")
    rows = read_rows(repro_dir)
    r27_completed = read_json(r27_dir / "completed.json")
    r27_config = read_json(r27_dir / "frozen-config.json")
    r27_summary = read_json(Path(r27_root) / "summary.json")["runs"][r27_arm]
    facts.update({
        "invocation": [str(item) for item in config.get("invocation") or []],
        "r27_invocation": [str(item) for item in r27_config.get("invocation") or []],
        "selected_sha256": {"r27": r27_completed.get("selected_sha256"),
                            "repro": completed.get("selected_sha256"),
                            "equal": r27_completed.get("selected_sha256") == completed.get("selected_sha256")},
        "completed": {"rounds": completed.get("rounds"),
                      "wall_seconds": completed.get("wall_seconds"),
                      "cpu_seconds": completed.get("cpu_seconds"),
                      "terminal_rows_scored": completed.get("terminal_rows_scored"),
                      "policy": completed.get("policy"),
                      "r27_mode": completed.get("r27_mode"),
                      "r27_family": completed.get("r27_family")},
        "r27_completed": {"wall_seconds": r27_completed.get("wall_seconds"),
                          "cpu_seconds": r27_completed.get("cpu_seconds"),
                          "terminal_rows_scored": r27_completed.get("terminal_rows_scored"),
                          "policy": r27_completed.get("policy"),
                          "r27_mode": r27_completed.get("r27_mode"),
                          "r27_family": r27_completed.get("r27_family")},
        "provenance": {field: {"r27": r27_config.get(field), "repro": config.get(field),
                               "equal": r27_config.get(field) == config.get(field)}
                       for field in ("protocol_sha256", "initial_checkpoint_sha256",
                                     "config_sha256", "runner_sha256", "replay_sha256",
                                     "harness_sha256", "strategy_sha256", "risk_sha256",
                                     "train_sha256", "python", "numpy", "git_head")},
        "decisions": [{
            "round": row["round"],
            "training_action": row["decision"]["experiment"]["training_action"],
            "selection_action": row["decision"]["experiment"]["selection_action"],
            "effective_arm": row.get("effective_arm"),
            "selected_sha256": row.get("selected_sha256"),
            "r27_switch": ((row["decision"].get("r27_decision") or {}).get("plan") or {}).get("switch"),
            "r27_attached": (row["decision"].get("r27_decision") or {}).get("attached"),
            "r27_weight": (row["decision"].get("r27_decision") or {}).get("weight"),
            "public_primary": row["public"]["selected"].get(
                r27_summary.get("primary") or "macro_f1"),
        } for row in rows],
        "terminal_rows_exposed_to_harness": [row["evidence"].get("terminal_rows_exposed_to_harness")
                                             for row in rows],
        "resources": {
            "peak_working_set_bytes_repro": max(row["resources"]["peak_working_set_bytes"] for row in rows),
            "peak_working_set_bytes_r27": max(row["resources"]["peak_working_set_bytes"]
                                              for row in [json.loads(line) for line in
                                                          (r27_dir / "rounds.jsonl").read_bytes().splitlines()
                                                          if line.strip()]),
            "round_wall_seconds_repro": [round(row["resources"]["round_wall_seconds"], 3) for row in rows],
        },
        "final_metrics": {"r27_summary_public_final": r27_summary.get("public_final"),
                          "repro_final_public_selected": rows[-1]["public"]["selected"],
                          "r27_summary_promotion_rounds": r27_summary.get("promotion_rounds"),
                          "r27_summary_training_rounds": r27_summary.get("training_rounds"),
                          "r27_summary_wait_rounds": r27_summary.get("wait_rounds")},
    })
    return facts


def main(args):
    import numpy
    import psutil
    comparison = read_json(args.comparison) if Path(args.comparison).exists() else {}
    pairs = []
    for item in args.pairs.split(","):
        repro_arm, r27_arm = item.split("=", 1)
        pairs.append((repro_arm, r27_arm))

    environment = {
        "platform": platform.platform(),
        "windows": platform.version(),
        "cpu_logical": os.cpu_count(),
        "cpu_physical": psutil.cpu_count(logical=False),
        "ram_total_gib": round(psutil.virtual_memory().total / 2 ** 30, 2),
        "python": sys.version,
        "numpy": numpy.__version__,
        "psutil": psutil.__version__,
        "thread_env": {name: os.environ.get(name) for name in
                       ("PYTHONUTF8", "PYTHONPATH", "OPENBLAS_NUM_THREADS",
                        "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "container_contract": "4C/8GB/CPU-only/no-network (target); measured on the host above",
    }
    try:
        import sklearn
        environment["sklearn"] = sklearn.__version__
    except Exception:
        pass
    try:
        import joblib
        environment["joblib"] = joblib.__version__
    except Exception:
        pass

    payload = {
        "schema": "zhixun.r28-repro/1",
        "task": "R28-A independent reproduction of the R27 A_SIMULATED baseline",
        "scope": "A_SIMULATED",
        "generated_from": "only machine-written run records and read-only environment probes",
        "erratum_c_sqrt": {path.name: read_json(path) if Path(path).exists() else None
                           for path in args.erratum},
        "git": {
            "head": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current"),
            "tags": {"r27-accepted-2799e70": git("rev-parse", "r27-accepted-2799e70^{commit}"),
                     "r28-baseline": git("rev-parse", "r28-baseline^{commit}"),
                     "r28-accepted": git("rev-parse", "r28-accepted^{commit}")},
            "tags_at_head": [line for line in git("tag", "--points-at", "HEAD").splitlines() if line],
            "status_porcelain": git("status", "--porcelain=v1"),
        },
        "environment": environment,
        "hashes": {name: sha(ROOT / name) for name in (
            "scripts/run_r25_benchmark.py", "scripts/run_r20_replay.py",
            "scripts/summarize_r25_benchmark.py", "scripts/r28_repro_compare.py",
            "scripts/r28_repro_finalize.py", "scripts/r28_repro_run_arm.py",
            "scripts/r28_repro_snapshot.py", "scripts/r28_repro_erratum_c.py",
            "platform_sdk/contest_submission.py", "platform_sdk/r27_aux.py",
            "platform_sdk/aux_family.py", "platform_sdk/numpy_family.py",
            "platform_sdk/r28_bearing_family.py", "platform_sdk/r25_strategy.py",
            "platform_sdk/r25-risk.json", "platform_sdk/baselines/train.py",
            "platform_sdk/delivery_identity.py", "platform_sdk/delivery-identity.json",
            "platform_sdk/Dockerfile",
            "configs/experiments/r27_r20_uplift.json",
            "configs/experiments/r28_r20_uplift.json")
            if (ROOT / name).exists()},
        "frozen_gate": frozen_gate(pairs, args.repro_root, args.r27_root),
        "final_acceptance": final_acceptance(),
        "delivery_identity": delivery_identity(),
        "pytest_full_suite_first_clean_tree": pytest_facts(
            Path("outputs/r28-pytest-full.log")),
        "pytest_full_suite_final_frozen_tree": pytest_facts(args.pytest_log),
        "comparison": comparison,
        "arms": {repro_arm: arm_facts(args.repro_root, args.r27_root, repro_arm, r27_arm)
                 for repro_arm, r27_arm in pairs},
        "caveats": [
            "The R27 final runs were produced from a worktree whose HEAD was d2c8719; "
            "the committed R27 code (first commit 9ca5235) records contest_submission.py "
            "sha256 f247bef9... which is exactly the R27 frozen-config harness_sha256, "
            "while current HEAD (c94ec95) has 939c30c4... (commit 1d2714b one-line switch "
            "to r27_aux.dataset_mode + r27_aux default-mode change). runner/replay/config/"
            "strategy/risk/train/protocol hashes are byte-identical to the R27 frozen values.",
            "Final-gate B arms (E1-B, E2-B) were re-run on the final R28 frozen hash set "
            "that Lead recorded in outputs/experiments/r28-final-20261124/final-code-hashes.json; "
            "their frozen-config.json records runner a7b9f50b..., harness 939c30c4..., HEAD c94ec95.",
            "E1-A and E1-C were reproduced on the same HEAD/harness with the R27 frozen runner "
            "052ab94f (byte-identical to the R27 frozen-config runner) before the R28 "
            "finalisation; their frozen-config.json records that provenance. Off-mode "
            "behaviour equality across runner versions is demonstrated by E1-B (both pre-fix "
            "divergence and post-fix match evidence under _e1b-mode-drift/ + final-gate/).",
            "An earlier gate on the superseded engine-hgb hash set (r27_aux a4fba694, runner "
            "78241201, Dockerfile 1fa28e67) also passed 4/4; those runs are preserved under "
            "outputs/experiments/r28-repro/_gate-prev-hashes/ as historical evidence.",
            "The E1-B arm was the only one whose effective behaviour changed under an "
            "intermediate R28 tree with the exact R27 flags: an unset CONTEST_R27_MODE "
            "resolved to registered default B=auto (commit 1d2714b) while --r27-mode off was "
            "not exported by the old runner; see comparison output for the exact round-level "
            "divergence and scripts/r28_repro_run_arm.py for the controlled override used to "
            "isolate it. The final runner always exports CONTEST_R27_MODE.",
        ],
        "known_limitations": [
            "Offline experiment runner sentinels (accepted + documented by Lead, 2026-11-23): "
            "--r27-start-round 1 / --r27-blend-space raw / family values equal to the delivered "
            "default are NOT exported as env, so explicit-env reruns inherit the per-dataset "
            "delivered defaults (B start-round 5, C blend space sqrt). This is a provenance/tooling "
            "limitation of the offline runner only: it cannot affect the delivered Harness/platform "
            "behaviour (the image sets no experimental env) nor the shipped decisions. R27 E2-B parity "
            "outputs are exact (selected sha, 10/10 decisions, 0 metric diffs) and the start=1 R27 "
            "semantics were reproduced with the in-memory wrapper evidence under "
            "outputs/experiments/r28-repro/_e2b-start1-controlled/. The decisions record "
            "r27.plan.start_round/family/blend_space as the authoritative effective values. The runner "
            "hash was deliberately not changed to avoid invalidating the frozen hash set used by the "
            "final A/B/C delivery-simulation runs and the 30 Qwen-recorded rounds.",
            "Inherited pre-existing test failure (not an R28 regression): "
            "tests/unit/test_r3_contracts.py::TestBatch9Workflow::test_custodian_format_and_full_one_time_cli "
            "fails because configs/r3/batch9.json pins platform_sdk/baselines/data.py digest 6099e312..., "
            "while the file has been d166c273... since R25 commit 66a1750; identical at tag "
            "r27-accepted-2799e70, so it predates R28.",
            "delivery_identity.py --check only passes in the project's accepted release state: code "
            "committed, then manifest regenerated with --write and left uncommitted (a committed "
            "self-referential manifest can never record its own commit).",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print("wrote", output)
    for arm, facts in payload["arms"].items():
        if not facts.get("present"):
            print(arm, "MISSING")
            continue
        print("%-20s selected_sha=%s decisions=%d terminal_exposed_sum=%s"
              % (arm, "MATCH" if facts["selected_sha256"]["equal"] else "DIFF",
                 len(facts["decisions"]),
                 sum(facts["terminal_rows_exposed_to_harness"])))
    print("delivery_identity ok:", payload["delivery_identity"]["ok"],
          "manifest dirty:", bool(payload["delivery_identity"]["manifest_git_status"]))
    gate = payload["frozen_gate"]
    print("frozen declared files match on disk:", gate["all_declared_match"])
    print("pytest first clean tree:",
          payload["pytest_full_suite_first_clean_tree"].get("totals_line"))
    print("pytest final frozen tree:",
          payload["pytest_full_suite_final_frozen_tree"].get("totals_line"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--r27-root", type=Path,
                        default=Path("outputs/experiments/r27-final-20261123"))
    parser.add_argument("--repro-root", type=Path,
                        default=Path("outputs/experiments/r28-repro/final-gate"))
    parser.add_argument("--comparison", type=Path,
                        default=Path("outputs/experiments/r28-repro/final-gate/final-gate-comparison.json"))
    parser.add_argument("--pytest-log", type=Path,
                        default=Path("outputs/r28-pytest-final4.log"))
    parser.add_argument("--erratum", type=Path, nargs="*",
                        default=[Path("outputs/experiments/r28-repro/erratum-c-sqrt.json"),
                                 Path("outputs/experiments/r28-repro/erratum-c-sqrt-e2c.json")],
                        help="erratum replay records to embed verbatim")
    parser.add_argument("--pairs",
                        default="E1-A=E1-A,E1-B=E1-B,E2-B=E2-B,E1-C=E1-C")
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/experiments/r28-repro/repro.json"))
    main(parser.parse_args())
