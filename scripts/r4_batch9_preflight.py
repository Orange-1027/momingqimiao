"""Fault-injection rehearsal of the unchanged R3 evaluator on synthetic rows."""
import argparse
from contextlib import contextmanager
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import r3_batch9 as batch
import numpy as np

FREEZE = "b8e2afbce6de1160c9661f03f260dabae3f1e7858a00ec3271d844a9070c43ee"
SCRIPTS = Path(__file__).resolve().parent


def run(script, *args, success=True):
    cp = subprocess.run([sys.executable, str(SCRIPTS / script), *map(str, args), "--freeze-sha", FREEZE],
                        capture_output=True, text=True, timeout=25)
    assert (cp.returncode == 0) == success, (cp.returncode, cp.stderr)
    return cp


@contextmanager
def deny_file_read(path):
    if os.name != "nt":
        raise RuntimeError("R3 preregistered evaluator requires Windows")
    win = ctypes.WinDLL("kernel32", use_last_error=True)
    create = win.CreateFileW
    create.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
                       ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    create.restype = ctypes.c_void_p
    handle = create(str(path), 0x80000000, 0, None, 3, 0x80, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        yield
    finally:
        win.CloseHandle.argtypes = [ctypes.c_void_p]
        win.CloseHandle(handle)


def rehearse(root):
    config = batch.load_freeze(FREEZE)
    custody, evaluator, escrow = (root / p for p in ("custodian", "evaluator", "custodian-escrow"))
    for path in (custody, evaluator, escrow):
        path.mkdir()
    source = custody / "batch9.dat"     # Created here from synthetic values only.
    rng = np.random.default_rng(4409)
    matrix = rng.normal(size=(470, 128))
    raw = "".join(f"{1+i%6} " + " ".join(f"{j}:{v:.17g}" for j, v in enumerate(row, 1)) + "\n"
                  for i, row in enumerate(matrix)).encode("ascii")
    source.write_bytes(raw)
    base = {"batch": "Batch9", "run_id": config["run_id"], "freeze_sha256": FREEZE,
            "approval_ref": "SYNTHETIC-R4-REHEARSAL"}
    def approval(where, phase, **fields):
        path = where / f"{phase}-{len(list(where.iterdir()))}.json"
        batch.write_once(path, base | {"phase": phase} | fields)
        return path
    def evaluate(phase, ledger, grant, input_, **kw):
        return run("r3_batch9.py", phase, "--run-dir", ledger, "--grant", grant, "--input", input_, **kw)
    def new_ledger(name):
        path = evaluator / name
        path.mkdir()
        return path
    status = {}
    ledger = new_ledger("canonical")
    features, labels = evaluator / "feature-view.jsonl", evaluator / "label-view.jsonl"
    run("r3_batch9.py", "verify")
    grant = approval(custody, "features", raw_sha256=batch.sha(raw))
    good_x = run("r3_batch9_custody.py", "features", "--approval", grant, "--source", source,
                 "--output", features).stdout.strip()
    assert not labels.exists() and not any(evaluator.rglob("*.dat"))
    assert all(set(json.loads(line)) == {"id", "features"} for line in features.read_bytes().splitlines())
    status["stage1_only_feature_projection"] = True
    approve_predict = approval(evaluator, "predict", input_sha256=good_x)
    premature = approval(custody, "labels", raw_sha256=batch.sha(raw), prediction_sha256="0"*64)
    run("r3_batch9_custody.py", "labels", "--approval", premature, "--source", source,
        "--output", labels, "--escrowed-prediction", ledger / "predictions.json", success=False)
    assert not labels.exists()
    status["no_labels_before_seal"] = True

    pending = approval(evaluator, "predict", input_sha256=good_x, approval_ref="PENDING")
    evaluate("predict", ledger, pending, features, success=False)
    assert not (ledger / "predict.started.json").exists()
    status["pending_permission_rejected_before_input"] = True
    seal_sha = evaluate("predict", ledger, approve_predict, features).stdout.strip()
    started = (ledger / "predict.started.json").read_bytes()
    seal = ledger / "predictions.json"
    persisted = seal.read_bytes()
    private_seal = escrow / "predictions.json"
    shutil.copyfile(seal, private_seal)
    assert batch.sha(persisted) == seal_sha
    evaluate("predict", ledger, approve_predict, features, success=False)
    assert started == (ledger / "predict.started.json").read_bytes() and persisted == seal.read_bytes()
    copy_ledger = new_ledger("synthetic-repeat-only")
    assert evaluate("predict", copy_ledger, approve_predict, features).stdout.strip() == seal_sha
    status["predict_exclusive_same_ledger_and_numerically_repeatable"] = True
    spec = config["models"]["R6"]
    raw_model = batch.Model.load(batch.ROOT / spec["checkpoint"])
    assert raw_model.meta.get("predict_calibration") is None
    raw_p = raw_model.predict(matrix)
    boost = np.asarray(spec["calibration"]["boost"])
    weighted = raw_p * boost
    expected = weighted / weighted.sum(axis=1, keepdims=True)
    recorded = np.asarray(json.loads(persisted)["arms"]["R6"]["probabilities"])
    np.testing.assert_allclose(recorded, expected, atol=1e-14, rtol=0)
    assert not np.allclose(recorded, (weighted * boost) / (weighted * boost).sum(axis=1, keepdims=True))
    status["r6_calibration_applied_once"] = True

    grant = approval(custody, "labels", raw_sha256=batch.sha(raw), prediction_sha256=seal_sha)
    y_sha = run("r3_batch9_custody.py", "labels", "--approval", grant, "--source", source,
                "--output", labels, "--escrowed-prediction", private_seal).stdout.strip()
    assert all(set(json.loads(line)) == {"id", "label"} for line in labels.read_bytes().splitlines())
    wrong = approval(evaluator, "score", input_sha256=y_sha, prediction_sha256="f"*64)
    evaluate("score", ledger, wrong, labels, success=False)
    assert not (ledger / "score.started.json").exists()
    good = approval(evaluator, "score", input_sha256=y_sha, prediction_sha256=seal_sha)
    evaluate("score", ledger, good, labels)
    report = ledger / "evaluation.json"
    prior = report.read_bytes()
    result = json.loads(prior)
    assert result["prediction_sha256"] == seal_sha and result["label_sha256"] == y_sha
    evaluate("score", ledger, good, labels, success=False)
    assert report.read_bytes() == prior
    status["score_hash_binding_and_exclusive_output"] = True

    malformed = evaluator / "invalid-feature.jsonl"
    malformed.write_bytes(features.read_bytes().replace(b'"features":', b'"label":', 1))
    invalid_ledger = new_ledger("invalid-input")
    malformed_grant = approval(evaluator, "predict", input_sha256=batch.sha(malformed.read_bytes()))
    evaluate("predict", invalid_ledger, malformed_grant, malformed, success=False)
    assert (invalid_ledger / "predict.started.json").is_file()
    assert not (invalid_ledger / "predictions.json").exists()
    evaluate("predict", invalid_ledger, approve_predict, features, success=False)
    status["invalid_feature_schema_consumes_attempt"] = True

    locked = new_ledger("permission-denied")
    with deny_file_read(features):
        cp = evaluate("predict", locked, approve_predict, features, success=False)
        assert "PermissionError" in cp.stderr, cp.stderr
    assert (locked / "predict.started.json").is_file()
    evaluate("predict", locked, approve_predict, features, success=False)
    status["real_windows_sharing_violation_consumes_attempt"] = True

    stopped = new_ledger("abrupt-process-exit")
    injector = ("import os, sys; from pathlib import Path; import r3_batch9 as b; "
                "original=b.read; test_path=Path(sys.argv[1]); "
                "b.read=lambda p: os._exit(91) if Path(p)==test_path else original(p); "
                "sys.argv=['r3_batch9.py']+sys.argv[2:]; b.main()")
    cp = subprocess.run([sys.executable, "-c", injector, str(features), "predict", "--freeze-sha", FREEZE,
                         "--run-dir", str(stopped), "--grant", str(approve_predict), "--input", str(features)],
                        cwd=SCRIPTS, capture_output=True, timeout=20)
    assert cp.returncode == 91 and (stopped / "predict.started.json").is_file()
    assert not (stopped / "predictions.json").exists()
    evaluate("predict", stopped, approve_predict, features, success=False)
    status["process_interruption_keeps_consumed_marker"] = True
    return {"status": "PASS", "freeze_sha256": FREEZE, "synthetic_rows": 470,
            "synthetic_prediction_sha256": seal_sha, "synthetic_score_sha256": batch.sha(prior),
            "checks": status, "custody_note": "real custody accounts and append-only escrow must be assigned before release"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="zhixun-r4-synthetic-") as folder:
        result = rehearse(Path(folder))
    batch.write_once(args.output, result)


if __name__ == "__main__":
    main()
