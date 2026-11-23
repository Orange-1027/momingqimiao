"""R28 official-trial delivery acceptance (read-only checks + TAR verification).

Verifies the prepared official delivery image and its docker-save archive against
the delivery record, and aggregates the independently produced evidence
(predict parity, in-image HGB lifecycle, official-envelope measurements, ten-round
chains, rollback/wait and selection-retry fixtures) into one machine-readable
record used by the trial-run admission decision.

This script never trains, never contacts the platform, never calls PyTRiO and
never consumes an official trial attempt.

Usage (from the repository root, Docker Desktop running):
    python deploy/run_r28_acceptance.py
"""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREFLIGHT = ROOT / "outputs/experiments/r28-preflight"
REFERENCE = PREFLIGHT / "reference"
DEFAULT_TAR = ROOT / "outputs/deliveries/r28-trial-20261123/harness-r28-trial-candidate.tar"
R28_ACCEPTANCE = ROOT / "outputs/experiments/r28-final-20261124/acceptance.json"
RUNTIME_FILES = [
    "contest_submission.py", "round_decision.py", "training_strategy.py",
    "r25_strategy.py", "r27_aux.py", "aux_family.py", "numpy_family.py",
    "r28_bearing_family.py", "r25-risk.json", "lineage.py", "r3_history_guard.py",
    "r17_budget.py", "trial2_policy.py", "trial2-gas-risk.json", "eval_adequacy.py",
    "aux_models.py",
]
ENVELOPE = {"cpus": 2, "memory": "4g", "network": "none", "read_only": True,
            "artifact_files_limit": 64, "artifact_bytes_limit": 512 * 1024 * 1024,
            "state_bytes_limit": 512 * 1024 * 1024}
RUN = ["docker", "run", "--rm", "--network", "none", "--read-only",
       "--cpus", "2", "--memory", "4g",
       "--tmpfs", "/workspace:rw,mode=1777", "--tmpfs", "/tmp:rw,mode=1777"]


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(command, timeout=900, cwd=None):
    completed = subprocess.run(command, capture_output=True, text=True, timeout=timeout,
                               cwd=cwd)
    return completed


def read_json(path):
    return json.loads(Path(path).read_bytes())


def image_identity(tag):
    completed = run(["docker", "image", "inspect", tag])
    if completed.returncode != 0:
        return None
    payload = json.loads(completed.stdout)[0]
    config = payload.get("Config") or {}
    return {"tag": tag, "id": payload["Id"], "size_bytes": int(payload["Size"]),
            "user": config.get("User"), "entrypoint": config.get("Entrypoint"),
            "environment": config.get("Env") or [], "layer_count":
                len(payload.get("RootFS", {}).get("Layers") or [])}


def container_lines(tag, script, extra=()):
    completed = run([*RUN, *extra, "--entrypoint", "sh", tag, "-c", script])
    return completed


def check_image(tag, errors):
    identity = image_identity(tag)
    if identity is None:
        errors.append("image_missing:%s" % tag)
        return {}
    checks = {"identity": identity}
    describe = run([*RUN, tag, "describe"])
    checks["describe"] = {"returncode": describe.returncode,
                          "stdout": describe.stdout.strip()}
    if describe.returncode != 0 or '"sdk_version":"1.0.4"' not in describe.stdout.replace(" ", ""):
        errors.append("describe_failed")
    env = {item.split("=", 1)[0]: item.split("=", 1)[1]
           for item in identity["environment"] if "=" in item}
    checks["image_env"] = {key: env.get(key) for key in
                           ("CONTEST_SUBMISSION", "CONTEST_TRIAL2",
                            "CONTEST_TRAINING_POLICY", "CONTEST_R25_MODE",
                            "CONTEST_GAS_HISTORY", "CONTEST_AUX_MODE",
                            "CONTEST_STRATEGY_THINKING", "CONTEST_R27_MODE")}
    for key, expected in (("CONTEST_SUBMISSION", "contest_submission"),
                          ("CONTEST_TRIAL2", "1"),
                          ("CONTEST_TRAINING_POLICY", "legacy"),
                          ("CONTEST_R25_MODE", "fixed"),
                          ("CONTEST_GAS_HISTORY", "off"),
                          ("CONTEST_AUX_MODE", "off")):
        if checks["image_env"].get(key) != expected:
            errors.append("env_%s_expected_%s" % (key, expected))
    if checks["image_env"].get("CONTEST_STRATEGY_THINKING") is not None:
        errors.append("strategy_thinking_env_should_be_unset")
    if checks["image_env"].get("CONTEST_R27_MODE") is not None:
        errors.append("r27_mode_env_should_be_unset_delivered_defaults")
    # runtime versions and nested-model backends in the official env
    probe = container_lines(tag, "python3 - <<'PY'\n"
                                 "import sys, json\n"
                                 "sys.path[:0]=['/app']\n"
                                 "import numpy, sklearn, scipy, joblib, cloudpickle\n"
                                 "import contest_harness, r27_aux, aux_family\n"
                                 "defaults={d:[r27_aux.dataset_mode(d)['r27_mode'],"
                                 "r27_aux.family(d)['r27_family'],r27_aux.start_round(d),"
                                 "r27_aux.blend_space(d)] for d in 'ABC'}\n"
                                 "print(json.dumps({'python':sys.version.split()[0],"
                                 "'numpy':numpy.__version__,'sklearn':sklearn.__version__,"
                                 "'scipy':scipy.__version__,'backends':list(aux_family.names()),"
                                 "'defaults':defaults}))\n"
                                 "PY")
    try:
        version_line = [line for line in probe.stdout.splitlines() if line.startswith("{")][0]
        checks["runtime_probe"] = json.loads(version_line)
    except (IndexError, json.JSONDecodeError):
        checks["runtime_probe"] = {"returncode": probe.returncode,
                                   "stderr": probe.stderr[-800:]}
        errors.append("runtime_probe_failed")
    probe_data = checks["runtime_probe"]
    expected_defaults = {"A": ["off", "random_forest", 1, "raw"],
                         "B": ["fixed", "mlp_sqrt_ens3", 5, "raw"],
                         "C": ["fixed", "hgb", 1, "sqrt"]}
    if probe_data.get("defaults") != expected_defaults:
        errors.append("delivered_defaults_mismatch")
    if probe_data.get("numpy") != "1.26.4":
        errors.append("official_numpy_not_1.26.4")
    if not str(probe_data.get("sklearn", "")).startswith("1.5.2"):
        errors.append("sklearn_stack_missing")
    # /app surface: no bytecode, no host paths, expected files hash-match repo
    surface = container_lines(tag, "cd /app && find . -type f | sort | "
                                   "while read f; do printf '%s %s\\n' \"$f\" "
                                   "\"$(sha256sum \"$f\" | cut -d' ' -f1)\"; done")
    files = {}
    for line in surface.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2:
            files[parts[0].lstrip("./")] = parts[1]
    checks["app_file_count"] = len(files)
    checks["pyc_count"] = sum(1 for name in files if name.endswith(".pyc"))
    if checks["pyc_count"]:
        errors.append("image_contains_pyc")
    hygiene = container_lines(tag, 'grep -rl "D:\\\\zhixun-engine" /app 2>/dev/null | wc -l; '
                                   'grep -rlE "api[_-]?key|BEGIN (RSA|OPENSSH) PRIVATE" '
                                   '/app 2>/dev/null | wc -l')
    lines = [line.strip() for line in hygiene.stdout.splitlines() if line.strip()]
    checks["host_path_hits"] = int(lines[0]) if lines else None
    checks["credential_hits"] = int(lines[1]) if len(lines) > 1 else None
    if checks["host_path_hits"] != 0:
        errors.append("image_contains_host_paths")
    if checks["credential_hits"] != 0:
        errors.append("image_contains_credentials")
    expected_hashes = {name: sha256_file(ROOT / "platform_sdk" / name)
                       for name in RUNTIME_FILES}
    for path in sorted((ROOT / "platform_sdk/baselines").rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
            continue
        expected_hashes[path.relative_to(ROOT / "platform_sdk").as_posix()] = \
            sha256_file(path)
    for path in sorted((ROOT / "platform_sdk/aux").rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix in (".pyc", ".pyo"):
            continue
        expected_hashes["aux/" + path.name] = sha256_file(path)
    expected_hashes["harness.py"] = sha256_file(
        ROOT / "platform_sdk/sdk/template/harness.py")
    mismatched = {name: {"expected": digest, "actual": files.get(name)}
                  for name, digest in expected_hashes.items() if files.get(name) != digest}
    checks["runtime_hash_mismatches"] = mismatched
    checks["expected_file_count"] = len(expected_hashes)
    if mismatched:
        errors.append("runtime_hash_mismatch:%s" % sorted(mismatched))
    if len(files) != len(expected_hashes):
        errors.append("unexpected_app_file_count:%d_expected_%d"
                      % (len(files), len(expected_hashes)))
    # a real HGB fit+predict in the official env (sklearn ABI sanity)
    hgb = container_lines(tag, "python3 - <<'PY'\n"
                              "import sys, json\n"
                              "sys.path[:0]=['/app']\n"
                              "import numpy as np, aux_family\n"
                              "b=aux_family.get('hgb'); r=np.random.default_rng(0)\n"
                              "x=r.normal(size=(400,5)); y=np.abs(x[:,0]*50+x[:,1]*10+80)\n"
                              "m=b.train('regression',x,y,seed=1,params=b.default_params('regression'))\n"
                              "p=b.predict(m,x[:16]); b.save('/workspace',m); l=b.load('/workspace')\n"
                              "print(json.dumps({'finite':bool(np.isfinite(p).all()),"
                              "'roundtrip':float(np.max(np.abs(b.predict(l,x[:16])-p)))}))\n"
                              "PY")
    try:
        hgb_line = [line for line in hgb.stdout.splitlines() if line.startswith("{")][0]
        checks["hgb_probe"] = json.loads(hgb_line)
        if not checks["hgb_probe"].get("finite") or checks["hgb_probe"].get("roundtrip", 1) > 1e-9:
            errors.append("hgb_probe_failed")
    except (IndexError, json.JSONDecodeError):
        checks["hgb_probe"] = {"returncode": hgb.returncode, "stderr": hgb.stderr[-800:]}
        errors.append("hgb_probe_failed")
    return checks


def summarise_chain(path):
    if not Path(path).is_file():
        return {"present": False}
    data = read_json(path)
    tasks = {}
    for task, record in (data.get("tasks") or {}).items():
        rounds = record.get("rounds") or []
        tasks[task] = {
            "rounds": len(rounds),
            "lineage_passed": bool((record.get("lineage") or {}).get("passed")),
            "lineage_problems": (record.get("lineage") or {}).get("problems"),
            "selected_artifact_id": record.get("selected_artifact_id"),
            "prediction_rows_min": min([row.get("prediction_rows") or 0 for row in rounds],
                                       default=0),
            "promote_rounds": [row["round"] for row in rounds
                               if row.get("candidate_artifact_id") ==
                               row.get("effective_artifact_id")],
            "aux_attached_rounds": [row["round"] for row in rounds
                                    if (row.get("r27_record") or row.get("r27") or {}).get("attached")],
            "aux_families": sorted({(row.get("r27_record") or row.get("r27") or {}).get("family")
                                    for row in rounds
                                    if (row.get("r27_record") or row.get("r27") or {}).get("family")}),
        }
    return {"present": True, "scope": data.get("scope"), "tasks": tasks}


def main(args):
    errors = []
    report = {"schema": "zhixun.r28-trial-delivery-acceptance/1",
              "scope": "A_SIMULATED delivery preparation; not an official trial result",
              "generated_at": __import__("time").strftime("%Y-%m-%dT%H:%M:%S%z"),
              "envelope": ENVELOPE}
    report["git"] = {"head": run(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).stdout.strip()}
    report["images"] = {"candidate": check_image(args.image, errors)}
    report["images"]["parity"] = image_identity(args.parity_image) or {}
    if report["images"]["parity"].get("id") is None:
        errors.append("parity_image_missing")
    # archive
    tar = Path(args.tar)
    if tar.is_file():
        archive = {"path": str(tar), "bytes": tar.stat().st_size,
                   "sha256": sha256_file(tar), "under_2gib": tar.stat().st_size < 2 * 1024**3}
        load = run(["docker", "load", "-i", str(tar)])
        archive["docker_load_returncode"] = load.returncode
        archive["docker_load_tail"] = (load.stdout or load.stderr or "").strip()[-300:]
        inspect = image_identity(args.image)
        archive["loaded_image_id"] = inspect.get("id") if inspect else None
        archive["image_id_matches"] = bool(
            inspect and inspect.get("id") == report["images"]["candidate"].get("identity", {}).get("id"))
        if load.returncode != 0 or not archive["image_id_matches"]:
            errors.append("archive_load_mismatch")
        try:
            import tarfile

            with tarfile.open(tar) as handle:
                index = json.load(handle.extractfile("index.json"))
            roots = [manifest.get("digest") for manifest in index.get("manifests", [])]
            archive["oci_index_roots"] = roots
            archive["oci_root_matches_image"] = bool(
                inspect and inspect.get("id") in roots)
            if not archive["oci_root_matches_image"]:
                errors.append("archive_oci_root_mismatch")
        except (KeyError, OSError, ValueError) as exc:
            archive["oci_structure_error"] = str(exc)
            errors.append("archive_not_oci")
        report["archive"] = archive
    else:
        report["archive"] = {"path": str(tar), "present": False}
        errors.append("archive_missing")
    # R28 local acceptance reference (algorithms unchanged; identity only)
    if R28_ACCEPTANCE.is_file():
        acceptance = read_json(R28_ACCEPTANCE)
        report["r28_local_acceptance"] = {"path": str(R28_ACCEPTANCE),
                                          "sha256": sha256_file(R28_ACCEPTANCE),
                                          "verdict": acceptance.get("verdict"),
                                          "git": acceptance.get("git")}
    # aggregated evidence produced by the preflight runs
    evidence = {
        "predict_parity": PREFLIGHT / "container/lead-predict-parity-converted.json",
        "hgb_in_image": PREFLIGHT / "container/lead-hgb-inimage.json",
        "official_envelope": PREFLIGHT / "container/lead-envelope.json",
        "ten_round_parity": REFERENCE / "sdk-parity-10-official-envelope/sdk-rounds.json",
        "ten_round_candidate": REFERENCE / "sdk-candidate-10-official-envelope/sdk-rounds.json",
        "rollback_candidate": REFERENCE / "sdk-candidate-actions-v2/sdk-rounds.json",
        "rollback_parity": REFERENCE / "sdk-parity-actions-v2/sdk-rounds.json",
        "selection_retry": REFERENCE / "sdk-candidate-retry-v2/sdk-rounds.json",
    }
    report["evidence"] = {}
    regression = PREFLIGHT / "regression/E1h-C"
    serialization_regression = {"path": str(regression), "present": False}
    if (regression / "completed.json").is_file() and (regression / "rounds.jsonl").is_file():
        completed = read_json(regression / "completed.json")
        rows = [json.loads(line) for line in
                (regression / "rounds.jsonl").read_bytes().splitlines() if line.strip()]
        final_clean = (rows[-1].get("audit_clean") or {}).get("selected") or {}
        expected_sha = ("9889b11addafd44589615d21c4834150c611be845b9f6653a14211cf1c99f619")
        expected_rmse = 47.15817464654847
        serialization_regression.update({
            "present": True,
            "selected_sha256": completed.get("selected_sha256"),
            "final_clean_rmse": final_clean.get("rmse"),
            "nasa_score": final_clean.get("nasa_score"),
            "mae": final_clean.get("mae"),
            "final_clean_rows": final_clean.get("rows"),
            "wall_seconds": completed.get("wall_seconds"),
            "matches_r28_accepted": bool(
                completed.get("selected_sha256") == expected_sha
                and final_clean.get("rmse") is not None
                and abs(float(final_clean["rmse"]) - expected_rmse) <= 1e-9),
        })
        if not serialization_regression["matches_r28_accepted"]:
            errors.append("serialization_regression_mismatch")
    else:
        errors.append("serialization_regression_missing")
    report["evidence"]["serialization_regression"] = serialization_regression
    for name, path in evidence.items():
        entry = {"path": str(path), "present": Path(path).is_file()}
        if entry["present"]:
            entry["sha256"] = sha256_file(path)
            if name.startswith("ten_round"):
                entry["summary"] = summarise_chain(path)
                for task, task_summary in entry["summary"].get("tasks", {}).items():
                    if not task_summary["lineage_passed"] or task_summary["rounds"] < 10:
                        errors.append("%s_%s_chain_failed" % (name, task))
            elif name.startswith("rollback") or name == "selection_retry":
                entry["summary"] = summarise_chain(path)
                for task, task_summary in entry["summary"].get("tasks", {}).items():
                    if not task_summary["lineage_passed"]:
                        errors.append("%s_%s_chain_failed" % (name, task))
            else:
                payload = read_json(path)
                if name == "predict_parity":
                    entry["all_pass"] = payload.get("all_pass")
                    if not entry["all_pass"]:
                        errors.append("predict_parity_failed")
                elif name == "hgb_in_image":
                    entry["pass"] = payload.get("pass")
                    if not payload.get("pass"):
                        errors.append("hgb_in_image_failed")
                elif name == "official_envelope":
                    entry["pass"] = payload.get("pass")
                    entry["wall_and_peak"] = {
                        key: {"wall_s": payload[key].get("wall_s"),
                              "peak_memory_mib": payload[key].get("peak_memory_mib")}
                        for key in ("c_round10_mlp_continuation", "c_hgb_family_training",
                                    "c_full_predict") if key in payload}
                    if not payload.get("pass"):
                        errors.append("official_envelope_failed")
        else:
            errors.append("%s_missing" % name)
        report["evidence"][name] = entry
    report["overall"] = {"status": "PASS" if not errors else "FAIL",
                         "problems": sorted(set(errors))}
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                      encoding="utf-8")
    print(json.dumps({"status": report["overall"]["status"],
                      "problems": report["overall"]["problems"],
                      "image": report["images"]["candidate"].get("identity", {}).get("id"),
                      "archive": {key: report["archive"].get(key) for key in
                                  ("bytes", "sha256", "image_id_matches",
                                   "oci_root_matches_image")}}, ensure_ascii=False))
    return 0 if not errors else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="zhixun-r28-sdk:trial-candidate")
    parser.add_argument("--parity-image", default="zhixun-r28-sdk:trial-parity")
    parser.add_argument("--tar", default=str(DEFAULT_TAR))
    parser.add_argument("--output", default="deploy/r28-docker-acceptance.json")
    sys.exit(main(parser.parse_args()))
