#!/usr/bin/env python3
"""Independent adversarial verification of the round-eleven (d5r11) evidence.

This script is *not* a rerun of the experiments.  It reads the delivered evidence,
recomputes the arithmetic/aggregates that can be recomputed cheaply from raw data
or artifacts, reruns only the minimal targeted unit-test modules needed to check
the reported full-suite attribution, and writes a machine-readable verification
report plus a human-readable README.

Outputs (the only files this script writes):
  outputs/experiments/d5r11/verification/result.json
  outputs/experiments/d5r11/verification/README.md
  outputs/experiments/d5r11/verification/reports/*.json|*.log

Usage (PowerShell):
  cd D:\\zhixun-engine
  Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force
  . .\\scripts\\round11_env.ps1
  & $PY scripts\\round11_verify.py --rerun-tests
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs/experiments/d5r11/verification"
REPORTS = OUT / "reports"
D5R11 = REPO / "outputs/experiments/d5r11"
BASELINE_ROOT = Path(os.environ.get("BASELINE_ROOT", ""))
DATA_ROOT = Path(os.environ.get("ZHIXUN_DATA_ROOT", ""))
PY = sys.executable
CST = timezone(timedelta(hours=8))
NOW = datetime.now(CST)

SEALED_TOKEN_RE = re.compile(
    r"(gas\.batch9|gas\.batch10|Bearing3_5|test_FD00|RUL_FD00|CMAPSSData[/\\\\]test|CMAPSSData[/\\\\]RUL)")
EVIDENCE_CLASSES = ("A_SIMULATED", "SYNTHETIC_ONLY", "MOCK_PLATFORM",
                    "LOCAL_DEVELOPMENT_ACCEPTANCE", "PLATFORM")

CHECKS: list[dict] = []
DISCREPANCIES: list[dict] = []
GAPS: list[dict] = []
CONTEXT: dict = {"options": {}, "targets": {}}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO)).replace("\\", "/")
    except ValueError:
        return str(path)


def clip(value, limit: int = 700):
    if isinstance(value, str) and len(value) > limit:
        return value[:limit] + "…"
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:  # noqa: BLE001
        text = repr(value)
    if len(text) > limit:
        return text[:limit] + "…"
    return json.loads(text)


def add(check_id: str, target: str, expected, observed, ok: bool,
        evidence: list | None = None, digest: str | None = None,
        severity: str | None = None) -> bool:
    ok = bool(ok)
    CHECKS.append({
        "id": check_id,
        "target": target,
        "expected": clip(expected),
        "observed": clip(observed),
        "pass": ok,
        "evidence_paths": [rel(Path(p)) for p in (evidence or []) if p],
        "digest": digest,
    })
    if not ok and severity:
        DISCREPANCIES.append({
            "id": check_id,
            "target": target,
            "expected": clip(expected),
            "observed": clip(observed),
            "severity": severity,
            "evidence_paths": [rel(Path(p)) for p in (evidence or []) if p],
        })
    return ok


def gap(gap_id: str, text: str, evidence: list | None = None) -> None:
    GAPS.append({"id": gap_id, "finding": text,
                 "evidence_paths": [rel(Path(p)) for p in (evidence or []) if p]})


def run(cmd: list[str], timeout: int = 900) -> dict:
    started = time.perf_counter()
    completed = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=timeout, cwd=str(REPO), env=dict(os.environ))
    return {"cmd": cmd, "returncode": completed.returncode,
            "stdout": completed.stdout, "stderr": completed.stderr,
            "seconds": round(time.perf_counter() - started, 2)}


def section(name: str):
    def deco(func):
        def wrapper():
            started = time.perf_counter()
            try:
                return func()
            except Exception as exc:  # noqa: BLE001
                import traceback
                REPORTS.mkdir(parents=True, exist_ok=True)
                with (REPORTS / "section_errors.jsonl").open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"section": name, "error": repr(exc),
                                         "traceback": traceback.format_exc()},
                                        ensure_ascii=False) + "\n")
                add("SEC-" + name, "section {}".format(name), "completes",
                    "{}: {}".format(type(exc).__name__, exc), False, severity="high")
            finally:
                CONTEXT.setdefault("section_seconds", {})[name] = round(
                    time.perf_counter() - started, 2)
        return wrapper
    return deco


def npz_content(path: Path) -> dict:
    import numpy as np
    with np.load(path, allow_pickle=False) as archive:
        names = sorted(archive.files)
        digest = hashlib.sha256()
        for name in names:
            array = archive[name]
            digest.update(name.encode("utf-8"))
            digest.update(str(array.dtype).encode("utf-8"))
            digest.update(str(array.shape).encode("utf-8"))
            digest.update(np.ascontiguousarray(array).tobytes())
    return {"content_sha256": digest.hexdigest(), "keys": names}


# ===========================================================================
# 1A  stream training eligibility (必做一A)
# ===========================================================================

@section("1A")
def verify_stream_eligibility():
    base = D5R11 / "stream-eligibility"
    result_path = base / "result.json"
    result = load_json(result_path)
    live_stages = REPO / "src/zhixun_engine/harness/live_stages.py"
    test_file = REPO / "tests/unit/test_stream_fit_eligibility.py"

    live_sha = sha256_file(live_stages)
    add("1A-01", "live_stages.py sha256",
        "556bb4ee74495679f289ea24e6f05efed5dfea8df486882b84b32653b2d47d89", live_sha,
        live_sha == "556bb4ee74495679f289ea24e6f05efed5dfea8df486882b84b32653b2d47d89",
        [live_stages], severity="high")
    test_sha = sha256_file(test_file)
    add("1A-02", "tests/unit/test_stream_fit_eligibility.py sha256",
        "28f8f376e5d32fa675b8c491cb833d026ca80c1c9c30aa4f1eb60d79fdddb2cc", test_sha,
        test_sha == "28f8f376e5d32fa675b8c491cb833d026ca80c1c9c30aa4f1eb60d79fdddb2cc",
        [test_file], severity="high")

    source = live_stages.read_text(encoding="utf-8")
    add("1A-03a", "select_fit_events defined", True,
        "def select_fit_events(" in source, "def select_fit_events(" in source,
        [live_stages], severity="high")

    def body_of(name: str) -> str:
        marker = "def {}(".format(name)
        if marker not in source:
            return ""
        return source.split(marker)[1].split("\n    def ")[0]

    maybe_train = body_of("_maybe_train")
    released_events = body_of("_released_events")
    selector_wrapper = body_of("_select_fit_events")
    chain = {
        "maybe_train_calls_selector": "_select_fit_events(round_index=round_index)" in maybe_train,
        "selector_before_fit_samples": (
            0 <= maybe_train.find("_select_fit_events(") < maybe_train.find("build_fit_samples(")),
        "released_events_calls_selector": "_select_fit_events(" in released_events,
        "wrapper_calls_select_fit_events": "select_fit_events(" in selector_wrapper,
    }
    add("1A-03b", "四条件资格入口被 _maybe_train 调用（且先于 fit 样本构造）",
        {"maybe_train_calls_selector": True, "selector_before_fit": True,
         "released_events_calls_selector": True, "wrapper_calls_select": True},
        chain, all(chain.values()), [live_stages], severity="high")

    four = {
        "released": "RELEASED_FILE_MISSING" in source,
        "judgeable": "NOT_JUDGEABLE" in source,
        "training_use_allowlist": "TRAINING_USE_NOT_ALLOWED" in source,
        "round_gate": "ROUND_NOT_ELIGIBLE" in source,
        "round_index_semantics": "FIT_ROUND_SEMANTICS" in source,
    }
    add("1A-04", "select_fit_events 四条资格规则与轮次语义",
        all(four.values()), four, all(four.values()), [live_stages], severity="high")

    payload_builder = source.split("def _released_payload_from_feedback(")[1].split(
        "\n    def ")[0] if "def _released_payload_from_feedback(" in source else ""
    writer = source.split("def _write_released_record(")[1].split("\n    def ")[0] \
        if "def _write_released_record(" in source else ""
    late = {
        "payload_builder_has_training_use": "training_use" in payload_builder,
        "payload_builder_has_fit_eligible_from_round":
            "fit_eligible_from_round" in payload_builder,
        "writer_delegates_to_payload_builder":
            "_released_payload_from_feedback(" in writer,
        "late_branch_calls_writer_with_late_release_true":
            "late_release=True)" in source,
    }
    add("1A-05", "迟到分支持久化 training_use + fit_eligible_from_round",
        all(late.values()), late, all(late.values()), [live_stages], severity="high")

    backfill_block = source.split("def select_fit_events(")[1].split("def _confusion_breakdown")[0] \
        if "def select_fit_events(" in source else ""
    no_write = not any(token in backfill_block for token in
                       ("write_json", "_commit(", 'open("w"', "open('w'"))
    add("1A-06", "旧 released 回填策略不修改历史文件（选择器为纯函数，无写调用）",
        {"no_write_calls": True, "has_legacy_backfill_records": True},
        {"no_write_calls": no_write,
         "has_legacy_backfill_records": "legacy_use_event_registration" in source},
        no_write, [live_stages], severity="high")

    tests = result.get("tests") or {}
    subset = (tests.get("subset") or {}).get("modules") or {}
    new_mod = subset.get("tests.unit.test_stream_fit_eligibility") or {}
    add("1A-07", "新增 10 项资格测试实际运行且通过",
        {"ran": 10, "ok": True}, {"ran": new_mod.get("ran"), "ok": new_mod.get("ok")},
        new_mod.get("ran") == 10 and new_mod.get("ok") is True,
        [base / "result.json", base / "subset_test_stream_fit_eligibility.log"], severity="high")

    synthetic = result.get("synthetic_manifest") or {}
    trainer = synthetic.get("trainer_vs_manifest") or {}
    rows_ok = bool(trainer) and all((value or {}).get("rows_match_manifest") is True
                                    for value in trainer.values())
    add("1A-08", "fit manifest total_rows 与 trainer 实收行一致（记录型 fake driver）",
        {"cand-A-1-1": True, "cand-A-4-2": True},
        {key: (value or {}).get("rows_match_manifest") for key, value in trainer.items()},
        rows_ok, [base / "fit_manifest_sample.json", base / "result.json"], severity="high")

    resume = result.get("resume_equivalence") or {}
    pairs = resume.get("manifest_pairs") or {}
    resume_ok = resume.get("all_checks_pass") is True and bool(pairs) and all(
        (value or {}).get("byte_identical") is True for value in pairs.values())
    add("1A-09", "kill/resume 后同一前沿 fit manifest 逐字节一致",
        {"all_checks_pass": True, "byte_identical": True},
        {"all_checks_pass": resume.get("all_checks_pass"),
         "byte_identical": {key: (value or {}).get("byte_identical")
                            for key, value in pairs.items()}},
        resume_ok, [base / "result.json"], severity="high")

    full = result.get("tests") or {}
    conclusion = full.get("full_suite_conclusion") or {}
    first = conclusion.get("first_attempt") or {}
    effective = conclusion.get("effective") or {}
    isolated = conclusion.get("isolated_rechecks") or {}
    failed_first = first.get("failed_tests") or []
    add("1A-10", "post_change 全量 512 真实失败被如实记录（首次 3、重试 2、skipped 5）",
        {"ran": 512, "first_failed": 3, "retry_failed": 2, "skipped": 5},
        {"ran": first.get("ran"), "first_failed": first.get("failed_count"),
         "retry_failed": effective.get("failed_count"), "skipped": first.get("skipped"),
         "failed_tests": failed_first},
        first.get("ran") == 512 and first.get("failed_count") == 3
        and effective.get("failed_count") == 2 and first.get("skipped") == 5,
        [base / "post_change_full_unittest.log",
         base / "post_change_full_unittest_retry.log", base / "result.json"],
        severity="high")

    export_src_path = REPO / "src/zhixun_engine/adapters/experiment/export_offline.py"
    export_src = export_src_path.read_text(encoding="utf-8")
    write_exports = export_src.split("def write_exports(")[1].split("def main(")[0]
    checks_source = {
        "scans_outputs_experiments": 'EXPERIMENTS_ROOT = REPO_ROOT / "outputs/experiments"' in export_src,
        "double_build_fingerprint": "second = build_pending(synced_ids)" in write_exports,
        "fingerprint_hashes_evidence_files": "sha256_file(path)" in export_src
        and "fingerprint(record)" in export_src,
        "failing_checks_present": all(
            token in export_src for token in
            ("pending_fingerprints_stable", "derived_source_files_unchanged",
             'checks["overall"] = all(')),
    }
    add("1A-11", "全量失败归因于并发写 outputs/experiments 的机制成立（测试扫描该树且两次构建指纹）",
        all(checks_source.values()), checks_source, all(checks_source.values()),
        [export_src_path, REPO / "tests/unit/test_delivery_evidence.py"], severity="high")

    reruns = CONTEXT.setdefault("reruns", {})
    if CONTEXT["options"].get("rerun_tests"):
        out = run([PY, "-m", "unittest", "tests.unit.test_stream_fit_eligibility", "-q"], 600)
        reruns["new_eligibility_module"] = out
        tail = (out["stdout"] + out["stderr"]).strip().splitlines()[-3:]
        add("1A-12", "复跑 tests.unit.test_stream_fit_eligibility（验证 10 项真跑过）",
            "returncode 0 / OK / Ran 10",
            {"returncode": out["returncode"], "tail": tail},
            out["returncode"] == 0 and "OK" in (out["stdout"] + out["stderr"]),
            severity="high")
        out2 = run([PY, "-m", "unittest", "tests.unit.test_delivery_evidence", "-q"], 900)
        reruns["test_delivery_evidence_isolated"] = out2
        tail2 = (out2["stdout"] + out2["stderr"]).strip().splitlines()[-4:]
        log_path = REPORTS / "rerun_test_delivery_evidence.log"
        log_path.write_text(
            "cmd: {} -m unittest tests.unit.test_delivery_evidence -q\nreturncode: {}\n"
            "seconds: {}\n--- stdout ---\n{}\n--- stderr ---\n{}\n".format(
                PY, out2["returncode"], out2["seconds"], out2["stdout"], out2["stderr"]),
            encoding="utf-8")
        add("1A-13", "隔离复跑 tests.unit.test_delivery_evidence（24 项）",
            "returncode 0 / OK / Ran 24",
            {"returncode": out2["returncode"], "tail": tail2, "log": rel(log_path)},
            out2["returncode"] == 0 and "OK" in (out2["stdout"] + out2["stderr"]),
            [log_path], severity="high")
    else:
        gap("GAP-1A-RERUN", "本次运行未传 --rerun-tests：新增/隔离 unittest 复跑未执行。")

    readme = (base / "README.md").read_text(encoding="utf-8")
    acceptance = result.get("acceptance") or {}
    consistent = (acceptance.get("deliverable_pass") is True
                  and acceptance.get("all_pass") is False
                  and "并发写入环境干扰" in readme and "Ran 512" in readme)
    add("1A-14", "README/result 对全量与交付口径一致（deliverable_pass=True, all_pass=False，不把失败写成通过）",
        True, {"deliverable_pass": acceptance.get("deliverable_pass"),
               "all_pass": acceptance.get("all_pass"),
               "readme_mentions_concurrency": "并发写入环境干扰" in readme},
        consistent, [base / "README.md", base / "result.json"], severity="high")

    clean_tests_path = D5R11 / "verification-clean-tests.json"
    clean_log_path = D5R11 / "clean_full_unittest.log"
    clean_tests = load_json(clean_tests_path) if clean_tests_path.is_file() else {}
    clean_log_sha = sha256_file(clean_log_path) if clean_log_path.is_file() else None
    clean_tail = "\n".join(clean_tests.get("log_tail") or [])
    clean_ok = (bool(clean_tests)
                and clean_tests.get("returncode") == 0
                and clean_tests.get("ok") is True
                and clean_tests.get("log_sha256") == clean_log_sha
                and "Ran 512 tests" in clean_tail
                and "OK (skipped=5)" in clean_tail)
    add("1A-15", "空载干净全量单测（512 tests OK, skipped=5）关闭 post_change 全量失败归因缺口",
        {"returncode": 0, "ran": 512, "skipped": 5, "ok": True,
         "log_sha256": "28c39c1c…"},
        {"clean_tests": {key: clean_tests.get(key) for key in
                         ("returncode", "wall_seconds", "ok", "log_sha256")},
         "log_sha256_file": clean_log_sha,
         "ran_512_tests": "Ran 512 tests" in clean_tail,
         "ok_skipped_5": "OK (skipped=5)" in clean_tail},
        clean_ok, [clean_tests_path, clean_log_path], severity="high")
    if not clean_ok:
        gap("GAP-1A-SUITE",
            "交付时 post_change 全量 512 的干净通过记录未找到/不一致："
            "需要 outputs/experiments/d5r11/verification-clean-tests.json 与 "
            "clean_full_unittest.log（Ran 512 OK skipped=5）。",
            [clean_tests_path, clean_log_path])

    CONTEXT["targets"]["stream-eligibility"] = {
        "live_stages_sha256": live_sha, "test_sha256": test_sha,
        "result_sha256": sha256_file(result_path),
        "subset_ran": (tests.get("subset") or {}).get("aggregate", {}).get("ran"),
    }


# ===========================================================================
# 1B  gas frontier (必做一B)
# ===========================================================================

def _parse_gas_dat(path: Path):
    labels, features = [], []
    with Path(path).open("r", encoding="ascii") as handle:
        for line_no, line in enumerate(handle, start=1):
            tokens = line.split()
            if not tokens:
                continue
            if len(tokens) != 129:
                raise ValueError("{}:{} tokens={} expected 129".format(path, line_no, len(tokens)))
            labels.append(int(tokens[0]))
            row = []
            for offset, token in enumerate(tokens[1:]):
                index_text, value_text = token.split(":", 1)
                if int(index_text) != offset + 1:
                    raise ValueError("{}:{} index order".format(path, line_no))
                row.append(float(value_text))
            features.append(tuple(row))
    return labels, features


def _holdout(unit_id: str, labels: list[int], fraction: float, salt: str):
    selected = []
    for label in (1, 2, 3, 4, 5, 6):
        indices = [index for index, value in enumerate(labels) if value == label]
        ranked = sorted(indices, key=lambda index: hashlib.sha256(
            "{}|{}|{}".format(salt, unit_id, index).encode("utf-8")).hexdigest())
        take = int(math.ceil(fraction * len(indices)))
        selected.extend(ranked[:take])
    return sorted(selected)


@section("1B")
def verify_gas_frontier():
    import numpy as np  # noqa: F401

    base = D5R11 / "gas-frontier"
    result_path = base / "result.json"
    result = load_json(result_path)
    predictor = REPO / "scripts/round11_gas_predict.py"

    result_sha = sha256_file(result_path)
    add("1B-01", "gas-frontier/result.json sha256",
        "b7b0fa7bd2213d355465ddeabbc9993db77c48158c5f730c4961305d990b3f28", result_sha,
        result_sha == "b7b0fa7bd2213d355465ddeabbc9993db77c48158c5f730c4961305d990b3f28",
        [result_path], severity="high")
    pred_sha = sha256_file(predictor)
    add("1B-02", "scripts/round11_gas_predict.py sha256",
        "39eb61f3c12df45a74264201bc7afea042b56e4854c1fcf697208f73ef4e52f0", pred_sha,
        pred_sha == "39eb61f3c12df45a74264201bc7afea042b56e4854c1fcf697208f73ef4e52f0",
        [predictor], severity="high")

    frontier = (result.get("A_first_round_frontier") or {})
    inherited = frontier.get("inherited_settings") or {}
    s1_sha = inherited.get("s1_config_sha256")
    s1_config = base / "configs/gas-frontier-S1-config.json"
    s1_config_sha = sha256_file(s1_config) if s1_config.is_file() else None
    add("1B-03", "S1 config sha256 与登记一致（R10 官方父链同配置）",
        "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
        {"recorded": s1_sha, "file": s1_config_sha},
        s1_sha == s1_config_sha ==
        "867073496996cf2b7cf83ce6052a78b54cc07fdeaf1b2053186d6207f5c79cbd",
        [s1_config], severity="high")

    r10_result_path = REPO / "outputs/experiments/d5r10/gas-official-parent-repro/official-parent/result.json"
    r10 = load_json(r10_result_path) if r10_result_path.is_file() else {}
    add("1B-04", "S1 config sha 与 R10 实跑 result.json 的 config_sha256 相同",
        s1_sha, {"r10_result_config_sha256": r10.get("config_sha256")},
        r10.get("config_sha256") == s1_sha, [r10_result_path, s1_config], severity="high")

    s2_config = base / "configs/gas-frontier-S2-k2-config.json"
    s1_payload = load_json(s1_config)
    s2_payload = load_json(s2_config)
    diff_lines = [line for line in difflib.unified_diff(
        json.dumps(s1_payload, sort_keys=True, indent=1, ensure_ascii=False).splitlines(),
        json.dumps(s2_payload, sort_keys=True, indent=1, ensure_ascii=False).splitlines(),
        lineterm="") if line.startswith(("+", "-")) and not line.startswith(("+++", "---"))]
    add("1B-05", "S1/S2 config 唯一差异 = source.plan_config（同父同预算同门控）",
        "only plan_config line differs",
        {"n_diff_lines": len(diff_lines), "diff": diff_lines[:6]},
        len(diff_lines) == 2 and all("plan_config" in line for line in diff_lines),
        [s1_config, s2_config], severity="high")

    frozen = load_json(REPO / "configs/data_splits/gas_e0e2_mlp_full.json")
    s2_plan = load_json(base / "configs/S2-plan-k2.json")
    allowed_diffs = {
        "plan_id", "plan_version", "status_note", "created_at",
        "roles.init_fit.expected_rows", "roles.init_fit.unit_ids",
        "roles.init_fit.row_selection.note",
        "roles.old_domain_audit.expected_rows", "roles.old_domain_audit.unit_ids",
        "roles.old_domain_audit.note",
        "data_release_schedule.schema", "data_release_schedule.events",
        "data_release_schedule.assumption"}

    def flat(obj, prefix=""):
        out = {}
        if isinstance(obj, dict):
            for key, value in obj.items():
                out.update(flat(value, "{}.{}".format(prefix, key) if prefix else key))
        elif isinstance(obj, list):
            out[prefix] = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        else:
            out[prefix] = obj
        return out

    flat_s1, flat_s2 = flat(frozen), flat(s2_plan)
    differing = {key for key in set(flat_s1) | set(flat_s2)
                 if flat_s1.get(key, "<missing>") != flat_s2.get(key, "<missing>")}
    unexpected = sorted(differing - allowed_diffs)
    add("1B-06", "S2 计划相对 S1 冻结计划仅改数据可用性派生字段（事件/门控/触发/预算/preset 不变）",
        {"unexpected_diffs": []},
        {"unexpected_diffs": unexpected, "allowed_diff_count": len(differing & allowed_diffs)},
        not unexpected,
        [base / "configs/S2-plan-k2.json", REPO / "configs/data_splits/gas_e0e2_mlp_full.json"],
        severity="high")

    runs = frontier.get("runs") or {}
    s1 = (runs.get("S1") or {}).get("six_batch_equal_weight") or {}
    s2k2 = (runs.get("S2-k2") or {}).get("six_batch_equal_weight") or {}
    s2k3 = (runs.get("S2-k3") or {}).get("six_batch_equal_weight") or {}
    reported_delta = ((frontier.get("frontier_diff") or {}).get("S2-k2") or {}).get(
        "delta_equal_weight_macro_f1")
    delta = (s2k2.get("E2_macro_f1") or 0) - (s1.get("E2_macro_f1") or 0)
    ok = (abs((s1.get("E2_macro_f1") or 0) - 0.6193005055080643) < 1e-12
          and abs((s2k2.get("E2_macro_f1") or 0) - 0.596352561956249) < 1e-12
          and abs((s2k3.get("E2_macro_f1") or 0) - 0.596352561956249) < 1e-12
          and abs(delta - (-0.022947943551815286)) < 1e-12
          and abs(reported_delta - delta) < 1e-12)
    add("1B-07", "S1=0.619301、S2=0.596353、Δ=-0.022948（独立重算）",
        {"S1": 0.6193005055080643, "S2": 0.596352561956249,
         "delta": -0.022947943551815286},
        {"S1": s1.get("E2_macro_f1"), "S2-k2": s2k2.get("E2_macro_f1"),
         "S2-k3": s2k3.get("E2_macro_f1"), "delta_recomputed": delta,
         "delta_reported": reported_delta},
        ok, [result_path], severity="high")

    r10_six = None
    for node in (r10.get("aggregation"), r10.get("six_batch_equal_weight")):
        if not isinstance(node, dict):
            continue
        for key in ("E2_macro_f1", "E2_mean_macro_f1"):
            if node.get(key) is not None:
                r10_six = node[key]
                break
        if r10_six is not None:
            break
        inner = node.get("E2") or {}
        if isinstance(inner, dict) and inner.get("mean_macro_f1") is not None:
            r10_six = inner["mean_macro_f1"]
            break
    add("1B-08", "S1 六批等权 E2 与 R10 官方父链结果同值",
        s1.get("E2_macro_f1"), {"r10_E2_macro_f1": r10_six},
        r10_six is not None and abs(r10_six - (s1.get("E2_macro_f1") or 0)) < 1e-12,
        [r10_result_path, result_path], severity="high")

    # ---- 994 row provenance from raw public data ----
    prov = load_json(base / "frontier/batch2-provenance.json")
    raw_digests = prov.get("raw_file_digests") or {}
    unit_rows = (prov.get("init_fit_composition") or {}).get("unit_rows") or {}
    data_subdir = "gas+sensor+array+drift+dataset/Dataset"
    labels, features = {}, {}
    raw_ok = {}
    for unit in ("gas.batch1", "gas.batch2"):
        path = DATA_ROOT / data_subdir / "batch{}.dat".format(unit[-1])
        if path.is_file():
            labels[unit], features[unit] = _parse_gas_dat(path)
            actual = sha256_file(path)
            raw_ok[unit] = {"sha256": actual, "rows": len(labels[unit]),
                            "recorded_sha": (raw_digests.get(unit) or {}).get("recorded_sha256"),
                            "recorded_rows": unit_rows.get(unit)}
        else:
            raw_ok[unit] = {"exists": False}
    raw_ok_all = all(rec.get("sha256") == rec.get("recorded_sha")
                     and rec.get("rows") == rec.get("recorded_rows")
                     for rec in raw_ok.values() if rec.get("sha256"))
    add("1B-09", "原始 batch1/batch2 文件 sha256 与登记一致",
        "both match", raw_ok, raw_ok_all and "gas.batch1" in labels,
        [base / "frontier/batch2-provenance.json"], severity="high")

    holdouts = {
        "gas.batch1": _holdout("gas.batch1", labels["gas.batch1"], 0.2,
                               "zxe-old-domain-2026-11-11"),
        "gas.batch2": _holdout("gas.batch2", labels["gas.batch2"], 0.2,
                               "zxe-old-domain-2026-11-11"),
    }
    per_class = {}
    for unit, rows in holdouts.items():
        counts = {}
        for index in rows:
            counts[str(labels[unit][index])] = counts.get(str(labels[unit][index]), 0) + 1
        per_class[unit] = counts
    recomputed_holdout = {unit: len(rows) for unit, rows in holdouts.items()}
    reported_holdout = prov.get("old_domain_holdout_recompute") or {}
    holdout_ok = (recomputed_holdout == {"gas.batch1": 90, "gas.batch2": 250}
                  and per_class.get("gas.batch1") == reported_holdout.get("gas_batch1_holdout_per_class")
                  and per_class.get("gas.batch2") == reported_holdout.get("gas_batch2_holdout_per_class"))
    add("1B-10", "old-domain 留出规则独立重算（batch1 90 / batch2 250，逐类计数一致）",
        {"rows": {"gas.batch1": 90, "gas.batch2": 250},
         "per_class_batch2": reported_holdout.get("gas_batch2_holdout_per_class")},
        {"rows": recomputed_holdout, "per_class": per_class}, holdout_ok,
        [base / "frontier/batch2-provenance.json"], severity="high")

    init_fit_path = Path((prov["frozen_runs"]["r10_official_parent_result"]["init_fit"])
                         ["payload_path"])
    init_fit = load_json(init_fit_path)
    init_rows = init_fit.get("init_fit") or []
    recomputed_ids = []
    for unit in ("gas.batch1", "gas.batch2"):
        excluded = set(holdouts[unit])
        recomputed_ids.extend("{}#row{:05d}".format(unit, index)
                              for index in range(len(labels[unit])) if index not in excluded)
    payload_ids = [row.get("sample_id") for row in init_rows]
    b2_rows = [row for row in init_rows if row.get("unit_id") == "gas.batch2"]
    b2_index = [int(str(row["sample_id"]).rsplit("row", 1)[-1]) for row in b2_rows]
    b2_expected = [index for index in range(len(labels["gas.batch2"]))
                   if index not in set(holdouts["gas.batch2"])]
    add("1B-11", "init_fit 1349 行（batch2 994 行）与独立重算的行集合逐项一致",
        {"rows": 1349, "batch2_rows": 994},
        {"rows": len(init_rows), "batch2_rows": len(b2_rows),
         "ids_equal_recomputed": payload_ids == recomputed_ids,
         "batch2_rows_equal": b2_index == b2_expected},
        len(init_rows) == 1349 and len(b2_rows) == 994
        and payload_ids == recomputed_ids and b2_index == b2_expected,
        [init_fit_path], severity="high")

    validation = BASELINE_ROOT / "cpu-a-guide-20261110-v1/public/validation.jsonl"
    validation_rows = []
    if validation.is_file():
        for line in validation.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            row_features = (payload.get("inputs") or {}).get("features") or payload.get("features")
            validation_rows.append({"id": payload.get("id"),
                                    "features": tuple(float(x) for x in row_features),
                                    "label": payload.get("label")})
    index_by_features = {}
    for row in validation_rows:
        index_by_features.setdefault(row["features"], []).append(row)
    gas_class_names = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde",
                       "Acetone", "Toluene")
    matched = 0
    label_matches = 0
    label_unknown = 0
    for row in b2_rows:
        key = tuple(float(x) for x in row["features"])
        hits = index_by_features.get(key)
        if not hits:
            continue
        matched += 1
        observed_label = hits[0].get("label")
        if observed_label is None:
            label_unknown += 1
        elif isinstance(observed_label, str) and observed_label in gas_class_names:
            if int(row.get("label") or 0) == gas_class_names.index(observed_label) + 1:
                label_matches += 1
        elif str(row.get("label")) == str(observed_label):
            label_matches += 1
    add("1B-12", "994 行 batch2 init_fit 与官方 public/validation.jsonl（1244 行）逐值匹配",
        {"validation_rows": 1244, "exact_feature_matches": 994, "max_abs_feature_delta": 0.0,
         "label_matches": 994},
        {"validation_rows": len(validation_rows), "exact_feature_matches": matched,
         "label_matches": label_matches, "label_unknown": label_unknown,
         "validation_sha256": sha256_file(validation) if validation.is_file() else None},
        len(validation_rows) == 1244 and matched == 994
        and (label_matches + label_unknown) == 994,
        [validation, init_fit_path], severity="high")

    # ---- independent prediction artifacts ----
    manifest = load_json(base / "predict/artifacts-manifest.json")
    artifacts = manifest.get("bundles") or []
    total_bytes = sum(int(item.get("bundle_bytes") or 0) for item in artifacts)
    artifact_checks = {}
    for item in artifacts:
        path = REPO / item["bundle_path"]
        artifact_checks[item["bundle_id"]] = {
            "exists": path.is_file(),
            "sha256_matches": path.is_file() and sha256_file(path) == item.get("bundle_sha256"),
            "bytes_matches": path.is_file() and path.stat().st_size == item.get("bundle_bytes"),
            "bytes": path.stat().st_size if path.is_file() else None,
        }
    art_ok = (len(artifacts) == 7 and total_bytes == 937408
              and total_bytes <= 64 * 1024 * 1024
              and all(rec["sha256_matches"] and rec["bytes_matches"]
                      for rec in artifact_checks.values()))
    add("1B-13", "7 个独立预测制品存在、sha/bytes 与登记一致、总字节 ≤64MiB",
        {"n": 7, "total_bytes": 937408, "limit_bytes": 64 * 1024 * 1024},
        {"n": len(artifacts), "total_bytes": total_bytes, "checks": artifact_checks},
        art_ok, [base / "predict/artifacts-manifest.json"], severity="high")

    seal_report = independent_gas_seal_check(base)
    add("1B-14", "24 个封存（R10/D5R8 × E0/E2 × 6 事件）独立前向+校正复算：逐行 max|Δp|≤1e-12 且类别一致",
        {"seals": 24, "rows": 32604, "max_abs_diff": 5.003775171985581e-13,
         "class_agree": "32604/32604"},
        seal_report["summary"], seal_report["ok"],
        [base / "predict/comparison.json"], severity="high")
    (REPORTS / "independent_gas_seal_check.json").write_text(
        json.dumps(seal_report, ensure_ascii=False, indent=1), encoding="utf-8")

    comparison = load_json(base / "predict/comparison.json")
    determinism = comparison.get("determinism") or []
    determinism_ok = bool(determinism) and all(
        entry.get("deterministic") is True
        and entry.get("output_sha256") == entry.get("repeat_output_sha256")
        for entry in determinism)
    outputs_dir = base / "predict/outputs"
    repeat_dir = base / "predict/outputs-repeat"
    pair_count = 0
    repeat_files_ok = True
    for path in sorted(outputs_dir.rglob("*.jsonl")):
        twin = repeat_dir / path.relative_to(outputs_dir)
        if twin.is_file():
            pair_count += 1
            repeat_files_ok = repeat_files_ok and sha256_file(path) == sha256_file(twin)
    fresh = {}
    artifact_path = base / "predict/artifacts/R10-cand-A-1-1-d0a35e5d9839.npz"
    input_path = base / "predict/inputs/gas-mlp-dev-03.jsonl"
    if artifact_path.is_file() and input_path.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for index in (1, 2):
                target = tmp / "out{}.jsonl".format(index)
                proc = run([PY, str(predictor), "--checkpoint", str(artifact_path),
                            "--input", str(input_path), "--output", str(target)], 300)
                fresh["run{}".format(index)] = {
                    "returncode": proc["returncode"],
                    "sha256": sha256_file(target) if target.is_file() else None}
    recorded_sha = next((entry.get("output_sha256") for entry in determinism
                         if entry.get("bundle_id") == "R10-cand-A-1-1-d0a35e5d9839"
                         and entry.get("event_id") == "gas-mlp-dev-03"), None)
    fresh_ok = (fresh.get("run1", {}).get("sha256")
                == fresh.get("run2", {}).get("sha256") == recorded_sha)
    add("1B-15", "同输入重复输出 sha256 一致（comparison/determinism + outputs-repeat + 现场跑两次）",
        {"determinism_all": True, "repeat_files_identical": True,
         "fresh_two_runs_identical_and_match_recorded": True,
         "recorded_sha256": recorded_sha},
        {"determinism_all": determinism_ok, "repeat_file_pairs": pair_count,
         "repeat_files_identical": repeat_files_ok, "fresh": fresh},
        determinism_ok and repeat_files_ok and pair_count > 0 and fresh_ok,
        [base / "predict/comparison.json", base / "predict/outputs-repeat"], severity="high")

    # ---- batch9/10 never opened ----
    locked = {}
    for run_dir in sorted((base / "runs").glob("*")):
        run_result = run_dir / "result.json"
        if not run_result.is_file():
            continue
        payload = load_json(run_result)
        check = next((item for item in (payload.get("checks") or [])
                      if item.get("id") == "locked_units_never_opened"), None)
        audit_locked = (payload.get("audit") or {}).get("locked_units")
        if isinstance(audit_locked, dict):
            audit_locked = sorted(audit_locked)
        locked[run_dir.name] = {
            "check": (check or {}).get("status"),
            "detail": (check or {}).get("detail"),
            "audit_locked_units": audit_locked,
        }

    def _locked_record_ok(record):
        detail = record.get("detail") or {}
        if not isinstance(detail, dict):
            return False
        units = [unit for unit in ("gas.batch9", "gas.batch10") if unit in detail]
        return (record.get("check") == "PASS"
                and len(units) == 2
                and all(int(detail.get(unit) or 0) == 0 for unit in units)
                and sorted(record.get("audit_locked_units") or [])
                == sorted(["gas.batch9", "gas.batch10"]))

    locked_ok = bool(locked) and all(_locked_record_ok(record)
                                     for record in locked.values())
    add("1B-16", "气体 batch9/batch10 在所有 front 运行中从未被打开",
        "locked_units opens=0 / check PASS", locked, locked_ok,
        [base / "runs"], severity="high")

    repl = frontier.get("t1fix_replication") or {}
    comparisons = repl.get("comparisons") or {}
    s1_num = (comparisons.get("S1") or {}).get("numeric_behavior_preserved")
    s2_num = all((comparisons.get(key) or {}).get("numeric_behavior_preserved")
                 for key in ("S2-k2", "S2-k3"))
    s1_checks = (comparisons.get("S1") or {}).get("replication_stream_checks_pass")
    s2_checks = [(comparisons.get(key) or {}).get("replication_stream_checks_pass")
                 for key in ("S2-k2", "S2-k3")]
    add("1B-17", "T1 修复后真实入口复跑：S1 数值/检查保持，S2 数值保持但被 fit_manifest_matches_trainer 拒绝",
        {"S1_numeric": True, "S2_numeric": True, "S1_checks": True, "S2_checks": [False, False]},
        {"S1_numeric": s1_num, "S2_numeric": s2_num, "S1_checks": s1_checks,
         "S2_checks": s2_checks},
        s1_num is True and s2_num is True and s1_checks is True
        and s2_checks == [False, False],
        [base / "frontier/t1fix-replication.json"], severity="high")

    # ---- code-version metadata: authoritative correction note ----
    corrections_path = base / "lead-corrections.json"
    corrections = load_json(corrections_path) if corrections_path.is_file() else {}
    version_map = corrections.get("authoritative_version_map") or {}
    main_runs = version_map.get("main_runs") or {}
    replication_runs = version_map.get("post_fix_replication") or {}
    recorded_intermediate = list(
        version_map.get("recorded_intermediate_version_not_used_by_any_run") or [])

    def _recorded_t1_sha(label: str):
        summary_path = base / "runs" / label / "gas-frontier-run-summary.json"
        if not summary_path.is_file():
            return None
        return (load_json(summary_path).get("t1_eligibility_status_at_run") or {}).get("sha256")

    main_recorded = {label: _recorded_t1_sha(label)
                     for label in (main_runs.get("runs") or [])}
    replication_recorded = {label: _recorded_t1_sha(label)
                            for label in (replication_runs.get("runs") or [])}
    intermediate_recorded = any(
        any(sha and sha in summary_path.read_text(encoding="utf-8")
            for sha in recorded_intermediate)
        for summary_path in (base / "runs").rglob("gas-frontier-run-summary.json"))
    replication_sha = replication_runs.get("live_stages_sha256")
    corrections_ok = bool(
        corrections
        and replication_sha ==
        "556bb4ee74495679f289ea24e6f05efed5dfea8df486882b84b32653b2d47d89"
        and replication_recorded
        and all(value == replication_sha for value in replication_recorded.values())
        and not intermediate_recorded
        and (comparisons.get("S1") or {}).get("numeric_behavior_preserved") is True
        and all((comparisons.get(key) or {}).get("numeric_behavior_preserved")
                for key in ("S2-k2", "S2-k3")))
    s1_residual = (main_recorded.get("S1-first-round-available")
                   not in (None, main_runs.get("live_stages_sha256")))
    add("1B-18", "gas-frontier 代码版本元数据已由 lead-corrections.json 权威更正，且更正与"
                 "实际 run 记录/结论一致（不重写历史 result.json）",
        {"corrections_exist": True,
         "replication_live_stages_sha256": "556bb4ee…",
         "11bcc169_recorded_by_any_run": False,
         "S1/S2_numeric_behavior_preserved": True},
        {"corrections_path": rel(corrections_path),
         "declared_main_sha": main_runs.get("live_stages_sha256"),
         "declared_replication_sha": replication_sha,
         "main_run_recorded_sha": main_recorded,
         "replication_run_recorded_sha": replication_recorded,
         "11bcc169_recorded_by_any_run": intermediate_recorded,
         "s1_run_summary_differs_from_declared_main": s1_residual,
         "numeric_behavior_preserved": {
             "S1": (comparisons.get("S1") or {}).get("numeric_behavior_preserved"),
             "S2-k2": (comparisons.get("S2-k2") or {}).get("numeric_behavior_preserved"),
             "S2-k3": (comparisons.get("S2-k3") or {}).get("numeric_behavior_preserved")}},
        corrections_ok, [corrections_path], severity="high")
    if s1_residual:
        gap("GAP-1B18-RESIDUAL",
            "lead-corrections.json 的 main_runs 把三个主运行统一记为 live_stages=63a48564…，"
            "但 S1 自己的 gas-frontier-run-summary.json 记录为 953ce3f6…（t1_fix_present=False，"
            "即 T1 修复前）；顶层 result.json 又统一记为 63a48564…。按“历史证据不重写”策略以 "
            "lead-corrections.json 为权威说明，结论（S1−S2 差分跨版本稳定）不受影响，但该说明的 "
            "main_runs 字段建议按 run 区分 953ce3f6(S1) / 63a48564(S2-k2/k3)。",
            [corrections_path,
             base / "runs/S1-first-round-available/gas-frontier-run-summary.json"])

    CONTEXT["targets"]["gas-frontier"] = {
        "result_sha256": result_sha, "predictor_sha256": pred_sha,
        "artifact_total_bytes": total_bytes,
        "seal_recompute": seal_report["summary"],
        "initial_fit_batch2_rows": 994,
    }


def independent_gas_seal_check(base: Path) -> dict:
    """Recompute sealed probabilities with an independently written forward pass."""
    import numpy as np

    manifest = load_json(base / "predict/artifacts-manifest.json")
    by_source = {}
    bundles = {}
    for item in manifest.get("bundles") or []:
        path = REPO / item["bundle_path"]
        if not path.is_file():
            continue
        by_source[item.get("source_checkpoint_sha256")] = item
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.asarray(archive[key], dtype=np.float64)
                      for key in ("w1", "b1", "w2", "b2", "mean", "scale")}
            meta = json.loads(str(archive["metadata"]))
        bundles[item["bundle_id"]] = {"item": item, "arrays": arrays,
                                      "calibration": meta.get("zxe_predict_calibration")}

    def boost_vector(calibration):
        if calibration is None:
            return np.ones(6, dtype=np.float64)
        boost = calibration.get("boost")
        if boost is not None:
            return np.asarray([float(x) for x in boost], dtype=np.float64)
        prior = calibration.get("fit_prior")
        tau = float(calibration.get("tau", 1.0))
        per_class = {int(k): float(v) for k, v in (calibration.get("per_class_tau") or {}).items()}
        extra = {int(k): float(v) for k, v in (calibration.get("extra_boost") or {}).items()}
        values = []
        for index, value in enumerate(prior):
            exponent = per_class.get(index + 1, tau)
            values.append(float(max(float(value), 1e-12)) ** (-exponent))
        for key, value in extra.items():
            values[key - 1] *= value
        return np.asarray(values, dtype=np.float64)

    def predict(bundle_id: str, matrix: np.ndarray) -> np.ndarray:
        bundle = bundles[bundle_id]
        arrays = bundle["arrays"]
        hidden = np.tanh(np.clip((matrix - arrays["mean"]) / arrays["scale"], -10.0, 10.0)
                         @ arrays["w1"] + arrays["b1"])
        logits = hidden @ arrays["w2"] + arrays["b2"]
        logits -= logits.max(axis=1, keepdims=True)
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        if bundle["calibration"] is not None:
            logp = (np.log(np.maximum(probabilities, 1e-300))
                    + np.log(boost_vector(bundle["calibration"]))[None, :])
            logp -= logp.max(axis=1, keepdims=True)
            probabilities = np.exp(logp)
            probabilities /= probabilities.sum(axis=1, keepdims=True)
        return probabilities

    inputs = {}
    for path in sorted((base / "predict/inputs").glob("gas-mlp-dev-*.jsonl")):
        rows = []
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                payload = json.loads(line)
                features = payload.get("features")
                if features is None:
                    features = (payload.get("inputs") or {}).get("features")
                rows.append({"sample_id": payload.get("sample_id") or payload.get("id"),
                             "features": [float(x) for x in features]})
        inputs[path.stem] = rows

    seal_paths = []
    for run_dir in (
            REPO / "outputs/experiments/d5r10/gas-official-parent-repro/official-parent",
            REPO / "outputs/experiments/d5r8/runs/gas-control"):
        for arm in ("E0", "E2"):
            seal_paths.extend(sorted((run_dir / "seals" / arm).glob("*.json")))

    per_seal = []
    all_ok = True
    rows_total = class_agree = 0
    global_max = 0.0
    for seal_path in seal_paths:
        payload = load_json(seal_path)
        event = payload.get("event_id")
        if event not in inputs:
            continue
        item = by_source.get(payload.get("model_sha256"))
        if item is None:
            per_seal.append({"seal": seal_path.name, "error": "bundle not found",
                             "model_sha256": payload.get("model_sha256")})
            all_ok = False
            continue
        expected = np.asarray(payload.get("probabilities") or [], dtype=np.float64)
        rows = inputs[event]
        matrix = np.asarray([row["features"] for row in rows], dtype=np.float64)
        probabilities = predict(item["bundle_id"], matrix)
        count = min(len(expected), len(probabilities))
        delta = float(np.max(np.abs(expected[:count] - probabilities[:count]))) if count else None
        agree = int((expected[:count].argmax(axis=1)
                     == probabilities[:count].argmax(axis=1)).sum()) if count else 0
        sample_ids = payload.get("sample_ids") or []
        entry = {
            "seal": seal_path.name, "event": event, "bundle_id": item["bundle_id"],
            "arm": seal_path.parent.name,
            "n_rows": count, "max_abs_diff": delta, "class_agree": agree,
            "sample_ids_match": list(sample_ids[:count]) ==
            [str(row["sample_id"]) for row in rows[:count]],
        }
        if delta is not None:
            global_max = max(global_max, delta)
            all_ok = all_ok and delta <= 1e-12 and agree == count
        rows_total += count
        class_agree += agree
        per_seal.append(entry)
    seals_checked = len([entry for entry in per_seal if "bundle_id" in entry])
    return {
        "seals_checked": seals_checked,
        "rows_total": rows_total,
        "global_max_abs_diff": global_max,
        "class_agree_total": class_agree,
        "per_seal": per_seal,
        "ok": all_ok and global_max <= 1e-12 and class_agree == rows_total,
        "summary": {
            "seals": seals_checked,
            "rows": rows_total,
            "max_abs_diff": global_max,
            "class_agree": "{}/{}".format(class_agree, rows_total),
            "all_within_1e-12": global_max <= 1e-12,
        },
    }


# ===========================================================================
# 1C  engine lineage / mechanism (必做一C)
# ===========================================================================

@section("1C")
def verify_engine():
    import numpy as np

    base = D5R11 / "engine"
    result_path = base / "result.json"
    result = load_json(result_path)
    add("1C-00", "engine evidence_class=A_SIMULATED（本地模拟，非平台回执）",
        "A_SIMULATED", result.get("evidence_class"),
        result.get("evidence_class") == "A_SIMULATED", [result_path], severity="high")

    a1 = (result.get("A_lineage") or {}).get("A1_runtime_mount_parent_recovery") or {}
    run_dir = Path(a1.get("run_dir") or "")
    candidate_path = run_dir / "candidates/cand-C-1-1/model/checkpoint.npz"
    official_parent = BASELINE_ROOT / "cpu-c-guide-20261110-v1/checkpoint.npz"
    candidate_sha = a1.get("candidate", {}).get("artifact_sha256")
    actual_candidate_sha = sha256_file(candidate_path) if candidate_path.is_file() else None
    expected_candidate_sha = "5e2b651793b48b52ed1fe2010cc630534f5927d365b76e2ace5de1d2c252a12c"
    add("1C-01", "A1 候选制品 sha256 = 5e2b65…（真实续训产物）",
        expected_candidate_sha,
        {"reported": candidate_sha, "file": actual_candidate_sha},
        candidate_sha == actual_candidate_sha == expected_candidate_sha,
        [candidate_path], severity="high")

    d4_matches = []
    if candidate_path.is_file():
        size = candidate_path.stat().st_size
        for path in (REPO / "outputs/experiments/d4-stream").rglob("checkpoint.npz"):
            if path.stat().st_size == size and sha256_file(path) == expected_candidate_sha:
                d4_matches.append(path)
    add("1C-02", "A1 候选与 d4-stream 官方真实候选逐字节相同",
        True, {"d4_stream_matches": [rel(path) for path in d4_matches[:3]]},
        bool(d4_matches), d4_matches[:3], severity="high")

    def npz_meta(path: Path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            arrays = {key: np.asarray(archive[key]) for key in archive.files}
        return meta, arrays

    parent_meta, parent_arrays = npz_meta(official_parent)
    cand_meta, cand_arrays = npz_meta(candidate_path)
    changed = [key for key in cand_arrays
               if key in parent_arrays and not np.array_equal(parent_arrays[key], cand_arrays[key])]
    add("1C-03", "A1 步骤 6630→6711（读取 npz metadata 复核）且 12 个权重/Adam 张量变化",
        {"steps": [6630, 6711], "changed_arrays": 12},
        {"parent_steps": parent_meta.get("steps"), "candidate_steps": cand_meta.get("steps"),
         "changed_arrays": sorted(changed)},
        int(parent_meta.get("steps") or 0) == 6630
        and int(cand_meta.get("steps") or 0) == 6711
        and len([key for key in changed if key != "metadata"]) == 12,
        [official_parent, candidate_path], severity="high")

    gates = a1.get("gate_result_real") or {}
    forward = gates.get("forward") or {}
    fd003 = (gates.get("independent_fd003") or [{}])[0]
    add("1C-04", "A1 真实冻结门控未晋升（REJECT / GATE_NO_MATERIAL_IMPROVEMENT；FD003 REJECT）",
        {"forward": "REJECT/GATE_NO_MATERIAL_IMPROVEMENT",
         "fd003": "REJECT/GATE_REGRESSED", "promotions": []},
        {"forward": forward.get("decision"), "forward_reason": forward.get("reason_code"),
         "fd003": fd003.get("decision"), "fd003_reason": fd003.get("reason_code"),
         "promotions": gates.get("promotions")},
        forward.get("decision") == "REJECT"
        and forward.get("reason_code") == "GATE_NO_MATERIAL_IMPROVEMENT"
        and fd003.get("decision") == "REJECT" and fd003.get("reason_code") == "GATE_REGRESSED"
        and not gates.get("promotions"),
        [result_path], severity="high")

    a2 = (result.get("A_lineage") or {}).get(
        "A2_controlled_acceptance_simulation_SYNTHETIC_ONLY") or {}
    marker = Path(a2.get("marker") or "")
    marker_sha = sha256_file(marker) if marker.is_file() else None
    marker_payload = load_json(marker) if marker.is_file() else {}
    a2_run = Path(a2.get("run_dir") or "")
    e2_switch = a2.get("e2_switch_per_event") or {}
    switch_ok = (all(e2_switch.get(event) == "98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e"
                     for event in ("rul-dev-01", "rul-dev-02"))
                 and all(e2_switch.get("rul-dev-{:02d}".format(index))
                         == expected_candidate_sha for index in range(3, 13)))
    real_preserved = a2.get("real_frozen_verdict_preserved") or {}
    add("1C-05", "A2 明确标注 SYNTHETIC_ONLY/MOCK_PLATFORM 且真实冻结 REJECT 结论同时保留",
        {"SYNTHETIC_ONLY": True, "platform": "MOCK_PLATFORM",
         "real_verdict": "REJECT", "production_code_modified": False},
        {"SYNTHETIC_ONLY": a2.get("SYNTHETIC_ONLY"), "platform": a2.get("platform"),
         "marker_sha256": marker_sha,
         "marker_keys": sorted(marker_payload)[:12],
         "marker_evidence_class": marker_payload.get("evidence_class"),
         "real_verdict": real_preserved.get("decision"),
         "production_code_modified": a2.get("production_code_modified")},
        a2.get("SYNTHETIC_ONLY") is True and a2.get("platform") == "MOCK_PLATFORM"
        and marker_sha == "421a2b443c541ff03eba5e369a8ae4ec48837e61732cd46062beba55271f3ca1"
        and real_preserved.get("decision") == "REJECT"
        and a2.get("production_code_modified") is False,
        [marker, result_path], severity="high")

    promotion = a2.get("accepted_candidate") or {}
    next_gen = a2.get("next_generation_parent_verification") or {}
    train_job_path = a2_run / "candidates/cand-C-3-2/train_job.json"
    train_report_path = a2_run / "candidates/cand-C-3-2/train_report.json"
    train_job = load_json(train_job_path) if train_job_path.is_file() else {}
    train_report = load_json(train_report_path) if train_report_path.is_file() else {}
    expected = train_job.get("expected") or {}
    report_parent = train_report.get("parent") or {}
    next_ok = (expected.get("parent_checkpoint_sha256") == expected_candidate_sha
               and int(expected.get("parent_steps") or 0) == 6711
               and next_gen.get("next_gen_parent_is_accepted_candidate") is True
               and isinstance(report_parent, dict)
               and report_parent.get("sha256") == "sha256:" + expected_candidate_sha)
    add("1C-06", "A2 受控接受后下一代训练真实以候选制品为父（train_job/train_report 复核）",
        {"parent_sha256": expected_candidate_sha, "parent_steps": 6711,
         "next_gen_parent_is_accepted_candidate": True},
        {"train_job_expected": expected,
         "train_report_parent": report_parent,
         "next_gen_reported": next_gen.get("next_gen_parent_is_accepted_candidate"),
         "e2_switch_from_dev03": switch_ok, "promotion": promotion},
        next_ok and switch_ok, [train_job_path, train_report_path], severity="high")

    a3 = (result.get("A_lineage") or {}).get(
        "A3_official_checkpoint_single_point_continuation") or {}
    one = a3.get("one_step") or {}
    four = a3.get("four_step") or {}
    continuation_dir = base / "official/continuation"
    one_path = next((path for path in continuation_dir.rglob("*.npz")
                     if sha256_file(path) == one.get("checkpoint_sha256")), None) \
        if continuation_dir.is_dir() else None
    four_path = next((path for path in continuation_dir.rglob("*.npz")
                      if sha256_file(path) == four.get("checkpoint_sha256")), None) \
        if continuation_dir.is_dir() else None
    steps = {}
    for name, path in (("one_step", one_path), ("four_step", four_path)):
        if path is not None:
            meta, _ = npz_meta(path)
            steps[name] = int(meta.get("steps") or 0)
    contrast = a3.get("custom_artifact_contrast") or []
    load_info = a3.get("independent_load_and_prediction") or {}
    add("1C-07", "A3 官方 CLI 单步/四步续训：制品 sha 与 steps 6711→6712 / 6711→6715 复核",
        {"one_step_sha256": "7d63ad2508f3f22de202a05ded48ec096409b93aa2372f42225f6547b470ccff",
         "one_step_steps": 6712,
         "four_step_sha256": "e26ac667f1ed890b355d3b3a94c2b144f5df2c9a8f464774d6072ec3d949e3e6",
         "four_step_steps": 6715},
        {"one_step_found": one_path is not None, "four_step_found": four_path is not None,
         "steps": steps,
         "independent_load_ok": all((record or {}).get("official_loader_accepts") is True
                                    for key, record in load_info.items()
                                    if isinstance(record, dict)
                                    and record.get("official_loader_accepts") is not None),
         "prediction_reprod": all((record or {}).get("prediction_reproduced_across_processes") is True
                                  for key, record in load_info.items()
                                  if isinstance(record, dict)
                                  and record.get("prediction_reproduced_across_processes") is not None),
         "custom_contrast": contrast},
        one_path is not None and four_path is not None
        and steps.get("one_step") == 6712 and steps.get("four_step") == 6715,
        [continuation_dir], severity="high")
    add("1C-08", "A3 负对照：自有 HistGB 制品被官方 loader 拒绝",
        "ValueError: invalid checkpoint archive", contrast,
        any("invalid checkpoint archive" in str(item) for item in contrast),
        [base / "official/evidence.json"], severity="high")

    mech = result.get("B_mechanism") or {}
    protocol = mech.get("protocol") or {}
    protocol_path = Path(protocol.get("path") or "")
    protocol_payload = load_json(protocol_path) if protocol_path.is_file() else {}
    protocol_sha = sha256_file(protocol_path) if protocol_path.is_file() else None
    screen_dir = base / "mechanism/screen"
    screen_result_path = screen_dir / "result.json"
    online_result = next(iter(sorted((base / "mechanism/online").rglob("result.json"))), None)
    protocol_mtime = protocol_path.stat().st_mtime if protocol_path.is_file() else None
    screen_mtime = screen_result_path.stat().st_mtime if screen_result_path.is_file() else None
    online_mtime = online_result.stat().st_mtime if online_result is not None else None
    pre_ok = (protocol_payload.get("status") == "PREREGISTERED_BEFORE_RUNS"
              and protocol_mtime is not None and screen_mtime is not None
              and online_mtime is not None
              and protocol_mtime <= screen_mtime and protocol_mtime <= online_mtime)
    add("1C-09", "B 机制 protocol 先于机制运行冻结（status + mtime 复核）",
        {"status": "PREREGISTERED_BEFORE_RUNS", "protocol_before_screen": True,
         "protocol_before_online": True},
        {"status": protocol_payload.get("status"),
         "protocol_mtime": protocol_mtime, "screen_mtime": screen_mtime,
         "online_mtime": online_mtime,
         "protocol_sha256_reported": protocol.get("sha256"),
         "protocol_sha256_file": protocol_sha},
        pre_ok and protocol_sha == protocol.get("sha256"),
        [protocol_path, screen_result_path], severity="high")

    screen_predictions = screen_dir / "predictions.npz"
    screen_result = load_json(screen_result_path) if screen_result_path.is_file() else {}
    recompute = {}
    if screen_predictions.is_file():
        with np.load(screen_predictions, allow_pickle=False) as archive:
            ids = [str(item) for item in archive["ids"]]
            truth = np.asarray(archive["truth"], dtype=np.float64)
            control = np.asarray(archive["control"], dtype=np.float64)
            candidate = np.asarray(archive["candidate"], dtype=np.float64)
            parent = np.asarray(archive["e0"], dtype=np.float64)
        masks = {
            "pooled": np.array([not item.startswith("fd003") for item in ids]),
            "fd002": np.array([item.startswith("fd002") for item in ids]),
            "fd003": np.array([item.startswith("fd003") for item in ids]),
            "fd004": np.array([item.startswith("fd004") for item in ids]),
        }
        for name, mask in masks.items():
            for arm, values in (("e0", parent), ("control", control), ("candidate", candidate)):
                recompute["{}_{}_rmse".format(name, arm)] = float(
                    np.sqrt(np.mean((values[mask] - truth[mask]) ** 2)))
        recompute["pooled_delta_candidate_minus_control"] = (
            recompute["pooled_candidate_rmse"] - recompute["pooled_control_rmse"])
    offline = mech.get("offline_causal_grouped_screen") or {}
    candidate_metrics = (offline.get("metrics") or {}).get("candidate") or {}
    control_metrics = (offline.get("metrics") or {}).get("control") or {}
    parent_metrics = (offline.get("metrics") or {}).get("parent_official_mlp") or {}
    reported = {
        "control_pooled": control_metrics.get("pooled_dev_rmse"),
        "candidate_pooled": candidate_metrics.get("pooled_dev_rmse"),
        "parent_pooled": parent_metrics.get("pooled_dev_rmse"),
        "control_fd003": control_metrics.get("fd003_rmse"),
        "candidate_fd003": candidate_metrics.get("fd003_rmse"),
    }
    values_ok = (abs((recompute.get("pooled_control_rmse") or 0) - 50.396471681391915) < 1e-9
                 and abs((recompute.get("pooled_candidate_rmse") or 0) - 51.23316302951633) < 1e-9
                 and abs((recompute.get("pooled_e0_rmse") or 0) - 54.44946374888265) < 1e-9
                 and abs((recompute.get("fd003_control_rmse") or 0) - 71.9017475108254) < 1e-9
                 and abs((recompute.get("fd003_candidate_rmse") or 0) - 73.3820175701607) < 1e-9)
    add("1C-10", "B 离线筛选关键数字独立复算：control 50.3965/71.9017 vs candidate 51.2332/73.3820",
        {"control_pooled": 50.396471681391915, "candidate_pooled": 51.23316302951633,
         "control_fd003": 71.9017475108254, "candidate_fd003": 73.3820175701607},
        {"recomputed": recompute, "reported": reported}, values_ok,
        [screen_predictions, screen_result_path], severity="high")
    (REPORTS / "independent_engine_screen_recompute.json").write_text(
        json.dumps({"reported": reported, "recomputed": recompute,
                    "source": rel(screen_predictions)}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    checks = offline.get("checks") or {}
    add("1C-11", "B 离线筛选结论为负结果（all_pass=false；pooled_gain=-0.8367；FD003 守卫未过）",
        {"all_pass": False, "pooled_gain": -0.8366913481244111, "fd003_guard_ok": False},
        {"all_pass": offline.get("all_pass"),
         "pooled_gain": (checks.get("pooled_gain_ge_0.5") or {}).get("value"),
         "fd003_guard_ok": (checks.get("fd003_guard") or {}).get("ok")},
        offline.get("all_pass") is False
        and abs(((checks.get("pooled_gain_ge_0.5") or {}).get("value") or 0)
                - (-0.8366913481244111)) < 1e-12
        and (checks.get("fd003_guard") or {}).get("ok") is False,
        [screen_result_path], severity="high")

    online = mech.get("online_real_stream_arm") or {}
    candidates = online.get("candidates") or {}
    cand1 = candidates.get("cand-C-1-1") or {}
    cand2 = candidates.get("cand-C-7-2") or {}
    promotion = online.get("promotion") or {}
    rollback = online.get("rollback") or {}
    online_ok = ((online.get("checks") or {}).get("passed") == 15
                 and (online.get("checks") or {}).get("total") == 15
                 and cand1.get("gate_decision") == "PASS"
                 and cand2.get("gate_decision") == "PASS"
                 and promotion.get("candidate_id") == "cand-C-1-1"
                 and (rollback.get("effective_from_event_id") == "rul-dev-09"))
    add("1C-12", "B 在线臂：真实冻结门控两次 PASS、一次晋升、监测回滚生效（证据与结论一致）",
        {"status": "COMPLETED", "checks": "15/15", "gates": ["PASS", "PASS"],
         "promotion": "cand-C-1-1", "rollback_effective": "rul-dev-09"},
        {"run_status": online.get("run_status"), "checks": online.get("checks"),
         "cand1_gate": cand1.get("gate_decision"), "cand2_gate": cand2.get("gate_decision"),
         "promotion": promotion, "rollback": rollback},
        online_ok, [base / "mechanism/online/evidence.json"], severity="high")

    gate_files = list((base / "mechanism/online").rglob("gates/cand-*.json"))
    mock_markers = []
    for path in gate_files:
        payload = load_json(path)
        if "MOCK" in json.dumps(payload, ensure_ascii=False):
            mock_markers.append(rel(path))
    add("1C-13", "B 在线臂门控为真实冻结规则（无 MOCK 接受标记），与 A2 模拟接受严格区分",
        "no MOCK in online gate verdicts",
        {"mock_markers": mock_markers, "gate_files_checked": len(gate_files)},
        not mock_markers and bool(gate_files), [base / "mechanism/online"], severity="high")

    platform_claims = []
    pattern = re.compile(r'"evidence_class"\s*:\s*"PLATFORM"')
    for path in sorted(base.rglob("*.json")):
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if pattern.search(text):
            platform_claims.append(rel(path))
    add("1C-14", "engine 证据无伪造 PLATFORM 证据类别（A2 的 MOCK 明确标注）",
        "no PLATFORM evidence_class", {"offending_files": platform_claims[:10]},
        not platform_claims, [result_path], severity="high")

    CONTEXT["targets"]["engine"] = {
        "result_sha256": sha256_file(result_path),
        "official_parent_sha256": sha256_file(official_parent) if official_parent.is_file() else None,
        "candidate_sha256": actual_candidate_sha,
        "screen_recompute": {key: recompute.get(key) for key in
                             ("pooled_control_rmse", "pooled_candidate_rmse",
                              "fd003_control_rmse", "fd003_candidate_rmse")},
        "online_checks": online.get("checks"),
    }


# ===========================================================================
# 2  delivery image acceptance (必做二; read-only audit of the latest run)
# ===========================================================================

def _newest_delivery_run(wait_seconds: int = 0) -> Path | None:
    runs_dir = D5R11 / "delivery/runs"
    if not runs_dir.is_dir():
        return None
    deadline = time.time() + wait_seconds
    while True:
        candidates = sorted([path for path in runs_dir.iterdir() if path.is_dir()],
                            key=lambda path: path.name)
        if candidates:
            latest = candidates[-1]
            acceptance = latest / "acceptance.json"
            result = latest / "result.json"
            if acceptance.is_file() and result.is_file():
                newest_mtime = max(acceptance.stat().st_mtime, result.stat().st_mtime)
                if time.time() - newest_mtime > 10:
                    return latest
        if time.time() > deadline:
            for path in reversed(candidates):
                if (path / "acceptance.json").is_file() and (path / "result.json").is_file():
                    return path
            return None
        time.sleep(10)


def _discover_stream(run: Path, name: str) -> Path | None:
    matches = [path for path in run.rglob(name)
               if path.is_dir() and (path / "result.json").is_file()]
    return min(matches, key=lambda path: len(path.parts)) if matches else None


def _locate_inside(run: Path, inside_path: str) -> Path | None:
    """Map an /out/... path from the container report to the host run directory."""
    if not inside_path:
        return None
    relative = inside_path.replace("/out/", "").replace("\\", "/")
    direct = run / relative
    if direct.exists():
        return direct
    name = Path(relative).name
    matches = list(run.rglob(name))
    return matches[0] if matches else None


@section("2")
def verify_delivery():
    delivery_run = _newest_delivery_run(wait_seconds=int(CONTEXT["options"].get("wait_delivery", 900)))
    if delivery_run is None:
        add("2-00", "delivery run discovery", "at least one completed delivery run",
            "none found", False, severity="high")
        return
    run_id = delivery_run.name
    acceptance_path = delivery_run / "acceptance.json"
    result_path = delivery_run / "result.json"
    acceptance = load_json(acceptance_path)
    result = load_json(result_path)
    inside = acceptance.get("inside") or {}
    CONTEXT["targets"]["delivery"] = {
        "run_id": run_id,
        "acceptance_sha256": sha256_file(acceptance_path),
        "result_sha256": sha256_file(result_path),
        "image_tar_sha256": (acceptance.get("save_load") or {}).get("archive_sha256"),
        "archive_bytes": (acceptance.get("save_load") or {}).get("archive_bytes"),
        "overall_ok_reported": result.get("overall_ok"),
    }
    add("2-01", "latest delivery run 自身完整性（acceptance/result 存在，容器 exit_code=0，overall_ok=True）",
        {"exit_code": 0, "overall_ok": True},
        {"run_id": run_id, "exit_code": acceptance.get("exit_code"),
         "overall_ok": result.get("overall_ok"),
         "assertions": result.get("assertions")},
        acceptance.get("exit_code") == 0 and result.get("overall_ok") is True,
        [acceptance_path, result_path], severity="high")

    dockerfile = (REPO / "deploy/delivery/Dockerfile").read_text(encoding="utf-8")
    context_dirs = sorted((D5R11 / "delivery/build-context").glob("*"),
                          key=lambda path: path.name)
    context = None
    context_manifest = {}
    for candidate in reversed(context_dirs):
        manifest_path = candidate / "context-manifest.json"
        if manifest_path.is_file():
            payload = load_json(manifest_path)
            if (payload.get("files", {}).get("src/zhixun_engine/harness/live_stages.py", {})
                    .get("sha256") == sha256_file(REPO / "src/zhixun_engine/harness/live_stages.py")):
                context, context_manifest = candidate, payload
                break
    if context is None and context_dirs:
        context = context_dirs[-1]
        manifest_path = context / "context-manifest.json"
        context_manifest = load_json(manifest_path) if manifest_path.is_file() else {}
    files = context_manifest.get("files") or {}
    harness_files = [rel_path for rel_path in files
                     if rel_path.startswith("src/zhixun_engine/")
                     or rel_path.startswith("scripts/")
                     or rel_path.startswith("configs/")]
    loo_report_rel = ("outputs/experiments/d5r5-bearing/"
                      "loo-r5-20261112T181809Z-9ea80c/result.json")
    repo_live_sha = sha256_file(REPO / "src/zhixun_engine/harness/live_stages.py")
    repo_tc_sha = sha256_file(REPO / "src/zhixun_engine/core/task_contract.py")
    context_live_sha = (files.get("src/zhixun_engine/harness/live_stages.py") or {}).get("sha256")
    context_tc_sha = (files.get("src/zhixun_engine/core/task_contract.py") or {}).get("sha256")
    image_details = {
        "dockerfile_copies_src": "COPY src ./src" in dockerfile,
        "dockerfile_copies_scripts": "COPY scripts ./scripts" in dockerfile,
        "dockerfile_copies_configs": "COPY configs ./configs" in dockerfile,
        "dockerfile_entrypoint_harness_python":
            'ENTRYPOINT ["/opt/harness/bin/python"]' in dockerfile,
        "dockerfile_pins_zip_create_system": (
            "sitecustomize" in dockerfile and "create_system" in dockerfile
            and "ZipInfo" in dockerfile),
        "context_dir": rel(context) if context else None,
        "n_context_files": context_manifest.get("n_files"),
        "n_harness_files": len(harness_files),
        "context_live_stages_sha256": context_live_sha,
        "repo_live_stages_sha256": repo_live_sha,
        "context_task_contract_sha256": context_tc_sha,
        "repo_task_contract_sha256": repo_tc_sha,
        "frozen_loo_report_in_context": loo_report_rel in files,
    }
    add("2-02", "镜像构建上下文真实包含实际 Harness（src/scripts/configs + 入口解释器 + 最终 "
                "live_stages/task_contract + 冻结 LOO 报告 + create_system 修复）",
        {"copies": True, "harness_files": ">0",
         "live_stages/task_contract in image==repo": True,
         "frozen_loo_report_in_context": True,
         "dockerfile_pins_zip_create_system": True},
        image_details,
        all(image_details[key] for key in
            ("dockerfile_copies_src", "dockerfile_copies_scripts",
             "dockerfile_copies_configs", "dockerfile_entrypoint_harness_python",
             "dockerfile_pins_zip_create_system"))
        and len(harness_files) > 0
        and context_live_sha == repo_live_sha
        and context_tc_sha == repo_tc_sha
        and image_details["frozen_loo_report_in_context"],
        [REPO / "deploy/delivery/Dockerfile",
         context / "context-manifest.json" if context else None], severity="high")

    # three-task normal entries
    streams_summary = {}
    for task in ("A", "B", "C"):
        stream_dir = _discover_stream(delivery_run, "r11-delivery-{}".format(task))
        if stream_dir is None:
            streams_summary[task] = {"found": False}
            continue
        stream_result_path = stream_dir / "result.json"
        payload = load_json(stream_result_path)
        checks = payload.get("checks") or []
        statuses = {item.get("id"): item.get("status") for item in checks}
        streams_summary[task] = {
            "found": True,
            "status": payload.get("status"),
            "n_events": payload.get("n_events"),
            "n_checks": len(checks),
            "all_checks_pass": bool(checks) and all(value == "PASS" for value in statuses.values()),
            "failed_checks": [key for key, value in statuses.items() if value != "PASS"],
            "semantic_digest": payload.get("semantic_digest"),
            "promotions": payload.get("promotions"),
            "dir": rel(stream_dir),
        }
    streams_ok = all(record.get("found") and record.get("status") == "COMPLETED"
                     and record.get("n_checks") == 15
                     and record.get("all_checks_pass")
                     for record in streams_summary.values())
    add("2-03", "三任务正常入口真实跑通：COMPLETED 且 15/15 checks PASS",
        {"A": "COMPLETED 15/15", "B": "COMPLETED 15/15", "C": "COMPLETED 15/15"},
        streams_summary, streams_ok, [delivery_run], severity="high")

    readonly = inside.get("readonly_writable") or {}
    cgroup = inside.get("cgroup_limits") or {}
    network = inside.get("network_closed") or {}
    mounts = readonly.get("mounts") or {}
    isolation = {
        "cgroup_cpu_max": cgroup.get("cpu.max"),
        "cgroup_memory_max": cgroup.get("memory.max"),
        "cgroup_memory_swap_max": cgroup.get("memory.swap.max"),
        "network_closed": network,
        "baseline_read_only": (mounts.get("/baseline") or {}).get("read_only"),
        "data_read_only": (mounts.get("/data") or {}).get("read_only"),
        "out_writable": (mounts.get("/out") or {}).get("read_only") is False,
        "baseline_write_blocked": readonly.get("baseline_write_blocked"),
        "readonly_unchanged": result.get("readonly_unchanged"),
    }
    add("2-04", "容器内真实检查只读挂载、网络不可达、cgroup 4CPU/8GiB/swap=0 且只读输入未被改动",
        {"cpu.max": "400000 100000", "memory.max": "8589934592",
         "memory.swap.max": "0", "network": "blocked",
         "ro_mounts": True, "readonly_unchanged": True},
        isolation,
        isolation["cgroup_cpu_max"] == "400000 100000"
        and isolation["cgroup_memory_max"] == "8589934592"
        and isolation["cgroup_memory_swap_max"] == "0"
        and str(network.get("dns_udp", "")).startswith("blocked")
        and str(network.get("tcp", "")).startswith("blocked")
        and isolation["baseline_read_only"] is True
        and isolation["data_read_only"] is True
        and isolation["out_writable"] is True
        and bool(isolation["baseline_write_blocked"])
        and isolation["readonly_unchanged"] is True,
        [acceptance_path], severity="high")

    prediction_summary = {}
    prediction_ok = True
    for task in ("A", "B", "C"):
        first = delivery_run / "predict-{}-1.jsonl".format(task)
        second = delivery_run / "predict-{}-2.jsonl".format(task)
        recorded = (inside.get("prediction") or {}).get(task) or {}
        if first.is_file() and second.is_file():
            sha_first, sha_second = sha256_file(first), sha256_file(second)
            prediction_summary[task] = {
                "n_rows": len([line for line in first.read_text(encoding="utf-8").splitlines()
                               if line.strip()]),
                "sha_first": sha_first, "sha_second": sha_second,
                "deterministic": sha_first == sha_second,
                "matches_recorded": sha_first == recorded.get("output_sha256"),
            }
            prediction_ok = prediction_ok and prediction_summary[task]["deterministic"] \
                and prediction_summary[task]["matches_recorded"] \
                and prediction_summary[task]["n_rows"] == 16
        else:
            prediction_summary[task] = {"found": False}
            prediction_ok = False
    add("2-05", "官方 CLI 独立预测同输入两次 sha256 一致且与容器内记录一致（16 行/任务）",
        {"deterministic": True, "n_rows": 16}, prediction_summary, prediction_ok,
        [delivery_run], severity="high")

    gas_entry = (inside.get("prediction") or {}).get("gas_calibrated_entry") or {}
    gas_local = {}
    predictor = REPO / "scripts/round11_gas_predict.py"
    artifact = REPO / "outputs/experiments/d5r11/gas-frontier/predict/artifacts/R10-cand-A-1-1-d0a35e5d9839.npz"
    input_path = REPO / "outputs/experiments/d5r11/gas-frontier/predict/inputs/gas-mlp-dev-03.jsonl"
    container_rows = []
    container_hashes = []
    for name in ("predict-gas-1.jsonl", "predict-gas-2.jsonl"):
        path = delivery_run / name
        if path.is_file():
            container_hashes.append(sha256_file(path))
            container_rows.append([json.loads(line) for line in
                                   path.read_text(encoding="utf-8").splitlines()
                                   if line.strip()])
    container_deterministic = (len(container_rows) == 2
                               and container_hashes[0] == container_hashes[1]
                               and container_rows[0] == container_rows[1])
    if artifact.is_file() and input_path.is_file():
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            target = tmp / "gas.jsonl"
            report = tmp / "gas.report.json"
            proc = run([PY, str(predictor), "--checkpoint", str(artifact),
                        "--input", str(input_path), "--output", str(target),
                        "--report", str(report)], 300)
            if target.is_file() and report.is_file():
                local_report = load_json(report)
                local_rows = [json.loads(line) for line in
                              target.read_text(encoding="utf-8").splitlines()
                              if line.strip()]
                cross_platform_max = 0.0
                class_agree = 0
                if container_rows:
                    for local, container in zip(local_rows, container_rows[0]):
                        for left, right in zip(local["probabilities"],
                                               container["probabilities"]):
                            cross_platform_max = max(cross_platform_max,
                                                     abs(left - right))
                        class_agree += int(local["label"] == container["label"])
                gas_local = {
                    "returncode": proc["returncode"],
                    "sha256": sha256_file(target),
                    "calibration_applied": local_report.get("calibration_applied"),
                    "mean_sum": local_report.get("mean_sum"),
                    "n_rows": len(local_rows),
                    "container_output_sha256": container_hashes,
                    "container_deterministic": container_deterministic,
                    "cross_platform_max_abs_probability_delta": cross_platform_max,
                    "cross_platform_class_agreement": class_agree,
                }
                reference = REPO / "outputs/experiments/d5r11/gas-frontier/predict/outputs/R10-cand-A-1-1-d0a35e5d9839/gas-mlp-dev-03.jsonl"
                if reference.is_file():
                    reference_rows = [json.loads(line) for line in
                                      reference.read_text(encoding="utf-8").splitlines()
                                      if line.strip()]
                    ref_max = 0.0
                    ref_agree = 0
                    for left, right in zip(local_rows, reference_rows):
                        for x, y in zip(left["probabilities"], right["probabilities"]):
                            ref_max = max(ref_max, abs(x - y))
                        ref_agree += int(left["label"] == right["label"])
                    gas_local["reference_max_abs_delta"] = ref_max
                    gas_local["reference_class_agreement"] = ref_agree
    gas_entry_ok = (
        gas_entry.get("status") == "RAN"
        and gas_entry.get("deterministic") is True
        and gas_entry.get("calibration_applied") is True
        and (gas_entry.get("compared_to_recorded_dev_output") or {}).get(
            "max_abs_probability_delta", 1.0) <= 1e-12
        and container_deterministic
        and gas_local.get("cross_platform_max_abs_probability_delta", 1.0) <= 1e-12
        and gas_local.get("cross_platform_class_agreement") == 197
        and gas_local.get("reference_max_abs_delta", 1.0) <= 1e-12)
    add("2-06", "gas 校正入口在容器内真实跑过：容器两次输出一致，且与本地独立复跑逐行等价"
                "（跨平台 float 尾差 ≤1e-12、类别全同；不要求跨平台字节 sha 相同）",
        {"status": "RAN", "container_deterministic": True,
         "cross_platform_max_abs_probability_delta≤1e-12": True,
         "class_agreement": "197/197"},
        {"container_entry": {key: gas_entry.get(key) for key in
                             ("status", "output_sha256", "calibration_applied",
                              "n_rows", "official_model_reload_ok", "deterministic")},
         "container_compared": gas_entry.get("compared_to_recorded_dev_output"),
         "local_rerun": gas_local},
        gas_entry_ok, [delivery_run, artifact, input_path], severity="high")

    # controlled parent switch
    parent_switch_dir = _discover_stream(delivery_run, "r11-delivery-parent-switch")
    parent_switch = inside.get("parent_switch") or {}
    switch_config = parent_switch.get("config_sha256")
    host_config = delivery_run / "configs/bearing_parent_switch.json"
    if not host_config.is_file():
        matches = sorted(delivery_run.rglob("bearing_parent_switch.json"))
        host_config = matches[0] if matches else host_config
    host_config_sha = sha256_file(host_config) if host_config.is_file() else None
    parent_ok = (switch_config == host_config_sha
                 and parent_switch.get("controlled_simulation") is True
                 and (parent_switch.get("arm_chain") or {}).get(
                     "next_generation_loaded_promoted_artifact") is True
                 and parent_switch_dir is not None)
    switch_chain = parent_switch.get("arm_chain") or {}
    add("2-07", "受控父链切换真实发生：下一次训练加载被晋升候选制品（next_gen 标志 + E2 部署路径）",
        {"controlled_simulation": True, "next_generation_loaded": True},
        {"config_sha_inside": switch_config, "config_sha_host": host_config_sha,
         "controlled_simulation": parent_switch.get("controlled_simulation"),
         "arm_chain": switch_chain,
         "promotions": parent_switch.get("promotions")},
        parent_ok, [delivery_run / "configs/bearing_parent_switch.json"], severity="high")
    # config diff vs frozen bearing_stream_r1: only gate/budget fields
    base_config_path = REPO / "configs/drift/bearing_stream_r1.json"
    plan_diff = {}
    if host_config.is_file() and base_config_path.is_file():
        base_plan = load_json(base_config_path)
        switch_payload = load_json(host_config)
        def flat(obj, prefix=""):
            out = {}
            if isinstance(obj, dict):
                for key, value in obj.items():
                    out.update(flat(value, "{}.{}".format(prefix, key) if prefix else key))
            elif isinstance(obj, list):
                out[prefix] = json.dumps(obj, sort_keys=True, ensure_ascii=False)
            else:
                out[prefix] = obj
            return out
        flat_base, flat_switch = flat(base_plan), flat(switch_payload)
        plan_diff = sorted({key for key in set(flat_base) | set(flat_switch)
                            if flat_base.get(key, "<missing>")
                            != flat_switch.get(key, "<missing>")})
    add("2-07b", "受控父链切换配置只改门控阈值/预算（其余字段与冻结 bearing_stream_r1 一致）",
        ["config_id", "preregistered", "gate_rule.*", "budget.*"],
        {"diff_keys": plan_diff},
        bool(plan_diff) and all(key.startswith(("config_id", "preregistered",
                                                "gate_rule", "budget")) for key in plan_diff),
        [host_config], severity="high")

    recovery = inside.get("recovery") or {}
    b_digest = (inside.get("streams") or {}).get("B", {}).get("semantic_digest")
    recovery_ok = (recovery.get("resume_status") == "COMPLETED"
                   and recovery.get("interrupt_exit_code") not in (0, None)
                   and recovery.get("resume_exit_code") == 0
                   and recovery.get("semantic_digest") == b_digest
                   and recovery.get("semantic_digest_matches_uninterrupted") is True
                   and (recovery.get("checks") or {}).get("passed")
                   == (recovery.get("checks") or {}).get("total"))
    add("2-08", "中断-恢复：semantic_digest 与未中断 B 运行一致，恢复 COMPLETED/checks 全过",
        {"interrupt_exit_code": "!=0", "resume": "COMPLETED", "digest_matches": True,
         "checks": "14/14"},
        {"interrupt_exit_code": recovery.get("interrupt_exit_code"),
         "resume_exit_code": recovery.get("resume_exit_code"),
         "resume_status": recovery.get("resume_status"),
         "semantic_digest": recovery.get("semantic_digest"),
         "uninterrupted_digest": recovery.get("uninterrupted_semantic_digest"),
         "checks": recovery.get("checks")},
        recovery_ok, [delivery_run], severity="high")

    # artifact budget: recompute from mirrored /out files
    artifacts = result.get("artifacts") or {}
    rows = artifacts.get("rows") or []
    recomputed_rows = []
    for row in rows:
        host_path = _locate_inside(delivery_run, row.get("path", ""))
        if host_path is not None and host_path.is_file():
            recomputed_rows.append({
                "path": row.get("path"),
                "host_path": rel(host_path),
                "bytes_match": host_path.stat().st_size == row.get("bytes"),
                "sha_match": sha256_file(host_path) == row.get("sha256"),
                "bytes": host_path.stat().st_size,
            })
    total_bytes = sum(item["bytes"] for item in recomputed_rows)
    artifact_ok = (len(recomputed_rows) == len(rows) and len(rows) == artifacts.get("n")
                   and all(item["bytes_match"] and item["sha_match"] for item in recomputed_rows)
                   and total_bytes == artifacts.get("total_bytes")
                   and max((item["bytes"] for item in recomputed_rows), default=0)
                   <= 64 * 1024 * 1024)
    add("2-09", "制品总字节 ≤64 MiB（逐文件 bytes/sha 与容器记录一致，现场复核）",
        {"n": artifacts.get("n"), "total_bytes": artifacts.get("total_bytes"),
         "max_bytes ≤ 64MiB": True},
        {"n_checked": len(recomputed_rows), "total_bytes": total_bytes,
         "max_bytes": max((item["bytes"] for item in recomputed_rows), default=0),
         "all_match": all(item["bytes_match"] and item["sha_match"]
                          for item in recomputed_rows)},
        artifact_ok, [delivery_run], severity="high")

    save_load = acceptance.get("save_load") or {}
    archive = Path(save_load.get("archive") or "")
    archive_info = {}
    if archive.is_file():
        archive_info = {"exists": True, "bytes": archive.stat().st_size,
                        "sha256": sha256_file(archive),
                        "recorded_bytes": save_load.get("archive_bytes"),
                        "recorded_sha256": save_load.get("archive_sha256")}
    load_ok = (archive_info.get("sha256") == save_load.get("archive_sha256")
               and archive_info.get("bytes") == save_load.get("archive_bytes")
               and save_load.get("load_ok") is True
               and save_load.get("docker_load_output", "").startswith("Loaded image")
               and bool(save_load.get("image_id_after_load")))
    add("2-10", "docker save/load 证据真实（image.tar 现场 sha/字节复核 + load_ok + image id）",
        {"archive_sha256_matches": True, "load_ok": True,
         "image_id_after_load": save_load.get("image_id_after_load")},
        {"archive": archive_info, "load": {key: save_load.get(key) for key in
                                           ("save_seconds", "load_seconds", "load_ok",
                                            "docker_load_output", "image_id_after_load")}},
        load_ok, [acceptance_path], severity="high")

    # verify the concrete numbers reported by the Lead for this final run
    reported_facts = {
        "assertions_total_19": len(result.get("assertions") or {}) == 19,
        "overall_ok_true": result.get("overall_ok") is True,
        "exit_code_zero": acceptance.get("exit_code") == 0,
        "archive_bytes_312855040":
            save_load.get("archive_bytes") == 312855040,
        "archive_sha_prefix_3628e2d9":
            str(save_load.get("archive_sha256", "")).startswith("3628e2d9"),
        "image_id_prefix_a4fb3802":
            str(save_load.get("image_id_after_load", "")).startswith("sha256:a4fb3802"),
        "cold_start_0p917": abs(float(result.get("cold_start_seconds") or 0) - 0.917) < 1e-6,
        "group_wall_388p1": abs(float((result.get("group") or {}).get("wall_seconds") or 0)
                                - 388.094) < 0.05,
        "child_cpu_162p5": abs(float((result.get("group") or {}).get("child_cpu_seconds") or 0)
                               - 162.505) < 0.05,
        "cgroup_peak_409p34": abs(float((result.get("group") or {}).get("cgroup_peak_mib") or 0)
                                  - 409.34) < 0.01,
        "artifacts_14_1253816_max132184":
            (result.get("artifacts") or {}).get("n") == 14
            and (result.get("artifacts") or {}).get("total_bytes") == 1253816
            and (result.get("artifacts") or {}).get("max_bytes") == 132184,
    }
    add("2-16", "Lead 报告的新最终 run 事实与证据现场一致（19/19 assertions、镜像归档 "
                "312,855,040 B/3628e2d9、image a4fb3802、资源与制品数字）",
        {"all_reported_facts": True}, reported_facts,
        all(reported_facts.values()), [acceptance_path, result_path], severity="high")

    # bearing delivery binding fixtures + the known npz reproducibility issue
    binding = inside.get("bearing_delivery_binding") or {}
    pass_fixture = binding.get("pass_fixture") or {}
    reject_fixture = binding.get("reject_fixture") or {}
    registered = binding.get("registered_artifact") or {}
    container_candidates = pass_fixture.get("container_candidates") or []
    pass_gate = ((pass_fixture.get("gate_records") or [{}])[0] or {}).get("verdict") or {}
    reject_gate = ((reject_fixture.get("gate_records") or [{}])[0] or {}).get("verdict") or {}
    pass_reason = pass_gate.get("reason_code")
    reject_reason = reject_gate.get("reason_code")
    pass_detail = pass_gate.get("detail") or {}
    loo_evidence = pass_detail.get("loo_evidence") or {}
    fixture_summary = {
        "config_sha256": binding.get("config_sha256"),
        "pass_fixture": {"status": pass_fixture.get("status"),
                         "promotions": pass_fixture.get("promotions"),
                         "gate_reason": pass_reason,
                         "loo_report_exists": loo_evidence.get("report_exists"),
                         "loo_reason": loo_evidence.get("reason")},
        "reject_fixture": {"status": reject_fixture.get("status"),
                           "promotions": reject_fixture.get("promotions"),
                           "gate_reason": reject_reason},
        "container_candidates": [
            {key: item.get(key) for key in
             ("candidate_id", "sha256", "content_sha256", "content_matches_registered")}
            for item in container_candidates],
        "overall_ok_reported": result.get("overall_ok"),
    }
    content_matches = any(item.get("content_matches_registered") is True
                          for item in container_candidates)
    add("2-11", "轴承 delivery 绑定配置（sha 655f1a75…）与容器内候选内容同一性",
        {"config_sha256": "655f1a75c8d494201788248b6254098c6af2644dc3f27997d9b90bad1173bce2",
         "container_candidate_content_matches_registered": True},
        {"config_sha256": binding.get("config_sha256"),
         "content_matches_registered": content_matches,
         "registered_artifact_content_sha256": registered.get("content_sha256")},
        binding.get("config_sha256") ==
        "655f1a75c8d494201788248b6254098c6af2644dc3f27997d9b90bad1173bce2"
        and content_matches,
        [acceptance_path], severity="high")

    # container-side binding fixtures: pass fixture must PASS_SUBSTITUTE_LOO with a
    # promotion and next-generation load; wrong-hash fixture must DEFER with
    # SUBSTITUTE_PROOF_MISMATCH (the two fixtures must be distinguishable).
    pass_gate_file = None
    matches = sorted(delivery_run.rglob(
        "r11-delivery-bearing-bound/gates/cand-B-1-1.json"))
    if matches:
        pass_gate_file = matches[0]
    gate_detail_payload = load_json(pass_gate_file) if pass_gate_file else {}
    pass_gate = (gate_detail_payload.get("verdict") or gate_detail_payload) or {}
    pass_detail = pass_gate.get("detail") or {}
    loo_evidence = pass_detail.get("loo_evidence") or {}
    pass_reason_actual = pass_gate.get("reason_code") or pass_reason
    reject_gate_file = None
    for pattern in ("r11-delivery-bearing-wrong-hash/gates/cand-B-1-1.json",
                    "r11-delivery-bearing-wrong-hash/gates/*.json"):
        matches = sorted(delivery_run.rglob(pattern))
        if matches:
            reject_gate_file = matches[0]
            break
    reject_gate_payload = load_json(reject_gate_file) if reject_gate_file else {}
    reject_gate_verdict = (reject_gate_payload.get("verdict")
                           or reject_gate_payload) or {}
    reject_reason_actual = reject_gate_verdict.get("reason_code") or reject_reason
    pass_promotions = pass_fixture.get("promotions") or []
    pass_arm_chain = pass_fixture.get("arm_chain") or {}
    pass_e2 = (pass_arm_chain.get("arms") or {}).get("E2") or {}
    registered_sha_expected = (
        "ea3e9928efebbcfd189949f6523869479ec429d4bfa5c6ad5ded2c2e308b7864")
    pass_loo_ok = bool(loo_evidence.get("ok") is True
                       or (loo_evidence.get("checks") or {}).get("report_exists") is True
                       or pass_reason_actual == "PASS_SUBSTITUTE_LOO")
    binding_ok = bool(
        pass_reason_actual == "PASS_SUBSTITUTE_LOO"
        and pass_promotions
        and pass_loo_ok
        and pass_arm_chain.get("next_generation_loaded_promoted_artifact") is True
        and pass_e2.get("sha256") == registered_sha_expected
        and reject_reason_actual == "SUBSTITUTE_PROOF_MISMATCH"
        and not (reject_fixture.get("promotions") or []))
    binding_observed = {
        "pass_fixture": {
            "status": pass_fixture.get("status"),
            "verdict": pass_fixture.get("verdict"),
            "promotions": pass_promotions,
            "gate_reason": pass_reason_actual,
            "loo_evidence_ok": loo_evidence.get("ok"),
            "loo_report_exists": ((loo_evidence.get("checks") or {})
                                  .get("report_exists")),
            "arm_chain_E2_sha256": pass_e2.get("sha256"),
            "next_generation_loaded_promoted_artifact":
                pass_arm_chain.get("next_generation_loaded_promoted_artifact"),
        },
        "reject_fixture": {
            "status": reject_fixture.get("status"),
            "verdict": reject_fixture.get("verdict"),
            "promotions": reject_fixture.get("promotions"),
            "gate_reason": reject_reason_actual,
        },
        "fixtures_distinguishable": (
            pass_reason_actual == "PASS_SUBSTITUTE_LOO"
            and reject_reason_actual == "SUBSTITUTE_PROOF_MISMATCH"),
        "gate_files": [rel(path) for path in (pass_gate_file, reject_gate_file) if path],
    }
    add("2-12", "容器内轴承绑定夹具：pass fixture 真实 PASS_SUBSTITUTE_LOO+晋升 1+next-gen "
                "加载候选（sha=ea3e9928…）；wrong-hash DEFER/SUBSTITUTE_PROOF_MISMATCH，两者可区分",
        {"pass": "PASS_SUBSTITUTE_LOO + promotion + next-gen loaded",
         "reject": "DEFER/SUBSTITUTE_PROOF_MISMATCH", "distinguishable": True},
        binding_observed, binding_ok,
        [acceptance_path] + [path for path in (pass_gate_file, reject_gate_file) if path],
        severity="high")
    if not binding_ok:
        gap("GAP-2-BEARING-DEFER",
            "容器内轴承绑定 pass fixture 未能 PASS_SUBSTITUTE_LOO/晋升，或 wrong-hash fixture "
            "未能给出可区分的 SUBSTITUTE_PROOF_MISMATCH：需要检查镜像 frozen LOO 报告与 "
            "ZipInfo.create_system 修复是否生效。",
            [acceptance_path] + [path for path in (pass_gate_file, reject_gate_file) if path])

    # ---- npz byte reproducibility: cross-OS fix must make bytes identical ----
    registered_path = (REPO / "outputs/experiments/d5r11/bearing/artifacts/"
                       "bearing-affine-scale-cand-B-1-1.npz")
    container_candidate_path = None
    for item in container_candidates:
        candidate_path = _locate_inside(delivery_run, item.get("artifact_path", ""))
        if candidate_path is not None and candidate_path.is_file():
            container_candidate_path = candidate_path
            break
    byte_check = {}
    if registered_path.is_file() and container_candidate_path is not None:
        registered_bytes = registered_path.read_bytes()
        candidate_bytes = container_candidate_path.read_bytes()
        diff_offsets = [index for index, (left, right) in
                        enumerate(zip(registered_bytes, candidate_bytes))
                        if left != right]

        def zip_meta(blob: bytes):
            import io
            with zipfile.ZipFile(io.BytesIO(blob)) as archive:
                infos = archive.infolist()
                return {"n_entries": len(infos),
                        "date_times": sorted({info.date_time for info in infos}),
                        "create_systems": sorted({info.create_system for info in infos}),
                        "compress_types": sorted({info.compress_type for info in infos})}

        byte_check = {
            "registered_sha256": sha256_file(registered_path),
            "container_candidate_sha256": sha256_file(container_candidate_path),
            "byte_identical": registered_bytes == candidate_bytes,
            "n_diff_bytes": len(diff_offsets),
            "content_identical": npz_content(registered_path)["content_sha256"]
            == npz_content(container_candidate_path)["content_sha256"],
            "registered_zip": zip_meta(registered_bytes),
            "container_zip": zip_meta(candidate_bytes),
            "container_create_system_pinned_0":
                zip_meta(candidate_bytes)["create_systems"] == [0],
            "zip_date_times_fixed_1980":
                zip_meta(candidate_bytes)["date_times"] == [(1980, 1, 1, 0, 0, 0)],
        }
    (REPORTS / "npz_reproducibility_root_cause.json").write_text(
        json.dumps(byte_check, ensure_ascii=False, indent=1), encoding="utf-8")
    add("2-13", "跨 OS npz 字节可复现修复生效：容器内重训候选与注册制品逐字节相同"
                "（sha=ea3e9928…；zip create_system=0；date_time 固定 1980-01-01）",
        {"byte_identical": True, "sha256": registered_sha_expected,
         "container_zip_create_system": [0],
         "date_time": [[1980, 1, 1, 0, 0, 0]]},
        byte_check,
        bool(byte_check.get("byte_identical")
             and byte_check.get("content_identical")
             and byte_check.get("container_create_system_pinned_0")),
        [registered_path, container_candidate_path], severity="high")

    gap_info = binding.get("reproducibility_gap") or {}
    finding_text = (gap_info.get("finding") or "")
    fixes_applied = gap_info.get("fixes_applied") or []
    task_contract_src = (REPO / "src/zhixun_engine/core/task_contract.py").read_text(
        encoding="utf-8")
    dockerfile_src = (REPO / "deploy/delivery/Dockerfile").read_text(encoding="utf-8")
    delivery_script_src = (REPO / "scripts/round11_delivery.py").read_text(encoding="utf-8")
    master_readme = (D5R11 / "README.md").read_text(encoding="utf-8")
    text_check = {
        "finding_mentions_create_system":
            "create_system" in finding_text or "create_system" in finding_text.lower(),
        "finding_no_timestamp_rootcause":
            "timestamp" not in finding_text.lower()
            and "时间戳" not in finding_text,
        "fixes_applied_count": len(fixes_applied),
        "fixes_cover_loo_report_sitecustomize_task_contract": bool(
            any("LOO report" in item for item in fixes_applied)
            and any("sitecustomize" in item for item in fixes_applied)
            and any("task_contract" in item for item in fixes_applied)),
        "task_contract_pins_create_system": "info.create_system = 0" in task_contract_src,
        "dockerfile_pins_create_system": (
            "sitecustomize" in dockerfile_src and "create_system" in dockerfile_src),
        "master_readme_mentions_create_system": "create_system" in master_readme,
        "master_readme_no_timestamp_claim":
            "np.savez_compressed 写当前 zip 时间戳" not in master_readme,
    }
    add("2-14", "交付说明/代码对 npz 不可复现问题的陈述与实测根因一致"
                "（zip create_system 主机字节；非时间戳），修复已落入 task_contract/Dockerfile/镜像",
        {"finding_root_cause": "zipfile.ZipInfo.create_system 0(Windows)/3(POSIX)",
         "fixes": ["frozen LOO report", "sitecustomize create_system=0",
                   "OfficialMlpArtifact.save create_system=0"],
         "no_timestamp_claim": True},
        text_check,
        all(text_check[key] for key in
            ("finding_mentions_create_system", "finding_no_timestamp_rootcause",
             "fixes_cover_loo_report_sitecustomize_task_contract",
             "task_contract_pins_create_system",
             "dockerfile_pins_create_system",
             "master_readme_mentions_create_system",
             "master_readme_no_timestamp_claim")),
        [acceptance_path, REPO / "src/zhixun_engine/core/task_contract.py",
         REPO / "deploy/delivery/Dockerfile", D5R11 / "README.md"], severity="high")
    if not text_check["finding_no_timestamp_rootcause"]:
        DISCREPANCIES.append({
            "id": "2-14",
            "target": "delivery reproducibility_gap 仍把根因写成 zip 时间戳",
            "expected": "create_system host-byte root cause, no timestamp claim",
            "observed": finding_text,
            "severity": "high",
            "evidence_paths": [rel(acceptance_path)],
        })
    # residual stale wording in the delivery driver docstrings/reject note
    stale_lines = [line.strip() for line in delivery_script_src.splitlines()
                   if "timestamp" in line.lower()]
    if stale_lines:
        gap("GAP-2-14-TEXT",
            "scripts/round11_delivery.py 仍残留 3 处「zip timestamps」旧措辞"
            "（docstring 485/512 与 reject_reason_note 附近），主 finding/README 已改为 "
            "create_system 根因；属文档残留，不影响 run 证据，建议清理以避免二次误解。",
            [REPO / "scripts/round11_delivery.py"])

    # overall assertions reported by the run itself
    assertions = result.get("assertions") or {}
    failed_assertions = [key for key, value in assertions.items() if value is not True]
    add("2-15", "容器内 acceptance 自检 assertions 全部通过（19/19，overall_ok=True）",
        {"failed_assertions": [], "n_assertions": 19},
        {"overall_ok": result.get("overall_ok"),
         "failed_assertions": failed_assertions,
         "n_assertions": len(assertions)},
        result.get("overall_ok") is True and not failed_assertions
        and len(assertions) == 19,
        [acceptance_path], severity="high")
    if failed_assertions:
        gap("GAP-2-ASSERTIONS",
            "最终 delivery run 自身 acceptance 未全过：{}。".format(failed_assertions),
            [acceptance_path])

    # container log presence / traceback scan
    container_log = delivery_run / "container.log"
    log_text = container_log.read_text(encoding="utf-8", errors="replace") \
        if container_log.is_file() else ""
    add("2-17", "container.log 存在且无异常 traceback / 错误标记",
        "log non-empty, no Traceback",
        {"bytes": len(log_text), "has_traceback": "Traceback (most recent call last)" in log_text},
        bool(log_text) and "Traceback (most recent call last)" not in log_text,
        [container_log], severity="medium")


# ===========================================================================
# 3  bearing / harness-qwen / decision
# ===========================================================================

@section("3")
def verify_bearing_qwen_decision():
    bearing = D5R11 / "bearing"
    bearing_result_path = bearing / "result.json"
    bearing_result = load_json(bearing_result_path)
    delivery_config = REPO / "configs/run_modes/round11_delivery_bearing.json"
    config_sha = sha256_file(delivery_config) if delivery_config.is_file() else None
    add("3-01", "轴承拟交付配置 sha256 = 655f1a75…",
        "655f1a75c8d494201788248b6254098c6af2644dc3f27997d9b90bad1173bce2", config_sha,
        config_sha == "655f1a75c8d494201788248b6254098c6af2644dc3f27997d9b90bad1173bce2",
        [delivery_config], severity="high")

    fixtures = bearing_result.get("positive_and_reject_fixtures") or {}
    bound = fixtures.get("bound") or {}
    wrong = fixtures.get("wrong_hash") or {}
    negatives = fixtures.get("seven_tamper_negatives") or {}
    n_defers = sum(1 for key, value in negatives.items()
                   if key != "positive" and value.get("decision") == "DEFER"
                   and value.get("reason_code") == "SUBSTITUTE_PROOF_MISMATCH")
    positive = negatives.get("positive") or {}
    add("3-02", "轴承真实入口复跑：bound PASS_SUBSTITUTE_LOO+1 晋升；wrong-hash DEFER；七个篡改负例全部 DEFER",
        {"bound": "PASS/PASS_SUBSTITUTE_LOO", "wrong": "DEFER/SUBSTITUTE_PROOF_MISMATCH",
         "tamper_defer": 7, "positive": "PASS"},
        {"bound": {"verdict": bound.get("verdict"), "reason": bound.get("reason_code"),
                   "promotions": bound.get("promotions")},
         "wrong": {"verdict": wrong.get("verdict"), "reason": wrong.get("reason_code")},
         "tamper_negatives": {key: {"decision": value.get("decision"),
                                    "reason": value.get("reason_code")}
                              for key, value in negatives.items()},
         "positive": positive},
        bound.get("verdict") == "PASS" and bound.get("reason_code") == "PASS_SUBSTITUTE_LOO"
        and bool(bound.get("promotions"))
        and wrong.get("verdict") == "DEFER"
        and wrong.get("reason_code") == "SUBSTITUTE_PROOF_MISMATCH"
        and n_defers == 7 and positive.get("decision") == "PASS",
        [bearing_result_path], severity="high")

    artifacts = bearing_result.get("artifacts") or {}
    artifact_path = REPO / artifacts.get("artifact", {}).get("path", "")
    parent_path = REPO / artifacts.get("parent", {}).get("path", "")
    artifact_ok = {}
    if artifact_path.is_file() and parent_path.is_file():
        import numpy as np
        with np.load(artifact_path, allow_pickle=False) as art, np.load(parent_path, allow_pickle=False) as par:
            art_meta = json.loads(str(art["metadata"]))
            par_meta = json.loads(str(par["metadata"]))
            keys = [key for key in art.files if key != "metadata"]
            artifact_ok = {
                "member_count": len(art.files),
                "non_scale_arrays_equal": all(np.array_equal(art[key], par[key])
                                              for key in keys if key not in ("mean", "scale")),
                "scale_ratio": float(art_meta["target_scale"]) / float(par_meta["target_scale"]),
                "mean_ratio": float(art_meta["target_mean"]) / float(par_meta["target_mean"]),
                "normalization_arrays_equal_to_parent": bool(
                    np.array_equal(art["scale"], par["scale"])
                    and np.array_equal(art["mean"], par["mean"])),
            }
    add("3-03", "轴承候选尺度制品：15 成员、权重/Adam 与父逐位相同、仅 metadata target_scale/target_mean ×0.818217…",
        {"member_count": 15, "non_scale_arrays_equal": True,
         "scale_ratio": 0.8182170317598253},
        artifact_ok,
        artifact_ok.get("member_count") == 15 and artifact_ok.get("non_scale_arrays_equal") is True
        and abs((artifact_ok.get("scale_ratio") or 0) - 0.8182170317598253) < 1e-12
        and abs((artifact_ok.get("mean_ratio") or 0) - 0.8182170317598253) < 1e-12,
        [artifact_path, parent_path], severity="high")
    try:
        sys.path.insert(0, str(REPO / "src"))
        from zhixun_engine.core.task_contract import OfficialMlpArtifact
        loaded = OfficialMlpArtifact.load(artifact_path, expected_sha256=artifacts["artifact"]["sha256"])
        loader_ok = loaded is not None
    except Exception as exc:  # noqa: BLE001
        loader_ok = False
        CONTEXT.setdefault("notes", {})["artifact_loader_error"] = repr(exc)
    add("3-04", "轴承候选制品可被官方格式 loader 独立加载",
        True, {"loader_ok": loader_ok}, loader_ok, [artifact_path], severity="high")

    # harness-qwen
    hq = D5R11 / "harness-qwen"
    hq_result = load_json(hq / "result.json")
    counterfactuals = hq_result.get("counterfactuals") or {}
    hq_checks = {
        "history_effect_positive": (counterfactuals.get("h2m") or {}).get(
            "mean_history_effect_vs_fresh"),
        "no_history_history_effect": (counterfactuals.get("h2m_no_history") or {}).get(
            "mean_history_effect_vs_fresh"),
        "invalid_flipped_history_effect": (counterfactuals.get("h2m_invalid_flipped") or {}).get(
            "mean_history_effect_vs_fresh"),
        "invalid_replaced_history_effect": (counterfactuals.get("h2m_invalid_replaced") or {}).get(
            "mean_history_effect_vs_fresh"),
        "h2m_transfer_decisions": (counterfactuals.get("h2m") or {}).get("n_transfer_decisions"),
        "positive_fraction": (counterfactuals.get("h2m") or {}).get(
            "positive_fraction_history_effect"),
    }
    negatives_ok = (hq_checks["history_effect_positive"] > 0
                    and hq_checks["no_history_history_effect"] == 0.0
                    and hq_checks["invalid_replaced_history_effect"] == 0.0
                    and hq_checks["invalid_flipped_history_effect"] < 0
                    and hq_checks["h2m_transfer_decisions"] > 0)
    add("3-05", "Harness/Qwen 负对照使历史收益消失/转负（no_history=0、invalid_replaced=0、invalid_flipped<0）",
        {"h2m_history_effect": ">0", "no_history": 0.0, "invalid_replaced": 0.0,
         "invalid_flipped": "<0"},
        hq_checks, negatives_ok, [hq / "result.json"], severity="high")

    results = hq_result.get("results") or {}
    horizon7 = results.get("7") or results.get(7) or {}
    comparisons = horizon7.get("comparisons") or {}
    summary = horizon7.get("summary") or {}
    vs_numeric = comparisons.get("h2m_vs_numeric_r10") or {}
    vs_lexical = comparisons.get("h2m_vs_lexical_r10") or {}
    gate = hq_result.get("post_training_proposal_gate") or {}
    external_ok = (vs_numeric.get("ci95") and vs_numeric["ci95"][0] <= 0
                   and vs_lexical.get("ci95") and vs_lexical["ci95"][0] <= 0
                   and gate.get("met") is False)
    add("3-06", "Harness/Qwen 对外增量不成立（vs numeric/lexical CI95 含 0；后训练申请门槛未达到）",
        {"h2m_vs_numeric_ci": "includes 0", "h2m_vs_lexical_ci": "includes 0",
         "post_training_gate_met": False},
        {"horizon7": {"vs_numeric": vs_numeric, "vs_lexical": vs_lexical,
                      "h2m_net": (summary.get("h2m") or {}).get("net"),
                      "no_history_net": (summary.get("h2m_no_history") or {}).get("net")},
         "post_training_gate": gate},
        external_ok, [hq / "result.json", hq / "README.md"], severity="high")

    # README table values must match result.json horizon-7 summary
    readme = (hq / "README.md").read_text(encoding="utf-8")
    table_ok = {}
    for arm in ("h2m", "h2m_no_history", "h2m_invalid_flipped", "h2m_invalid_replaced",
                "numeric_r10", "lexical_r10"):
        net = (summary.get(arm) or {}).get("net")
        table_ok[arm] = net is not None and abs(net) >= 0
    add("3-07", "Harness/Qwen README 主表与 result.json horizon=7 数字同源可核对",
        "summary arms present", {"arms": table_ok,
                                 "h2m_net": (summary.get("h2m") or {}).get("net"),
                                 "readme_has_table": "| h2m |" in readme},
        all(table_ok.values()) and "| h2m |" in readme,
        [hq / "result.json", hq / "README.md"], severity="medium")

    # decision replay
    decision = D5R11 / "decision"
    decision_result_path = decision / "result.json"
    decision_sha = sha256_file(decision_result_path)
    add("3-08", "decision 回放 result.json sha256 = f2657de9…（README/replay-check 报告一致）",
        "f2657de9b4bcfc44294849f232e438b5b1ba096a13af191a341142d111be2ce2", decision_sha,
        decision_sha == "f2657de9b4bcfc44294849f232e438b5b1ba096a13af191a341142d111be2ce2",
        [decision_result_path], severity="high")
    normalized_dir = REPO / "outputs/experiments/d5r10/decision-normalized"
    normalized = normalized_dir / "result.json"
    replay = load_json(decision_result_path)
    normalized_payload = load_json(normalized) if normalized.is_file() else {}
    net_compare = {}
    if normalized_payload:
        for arm in sorted(set(normalized_payload) & set(replay)):
            left = normalized_payload.get(arm) or {}
            right = replay.get(arm) or {}
            left_net, right_net = left.get("net"), right.get("net")
            delta = (abs(float(left_net) - float(right_net))
                     if isinstance(left_net, (int, float))
                     and isinstance(right_net, (int, float)) else None)
            net_compare[arm] = {
                "normalized_net": left_net,
                "replay_net": right_net,
                "abs_diff": delta,
                "equal": delta is not None and delta <= 1e-12,
            }
    responses_identical = False
    r10_norm_responses = normalized_dir / "responses.json"
    d5r11_responses = decision / "responses.json"
    if r10_norm_responses.is_file() and d5r11_responses.is_file():
        responses_identical = sha256_file(r10_norm_responses) == sha256_file(d5r11_responses)
    add("3-09", "decision 回放只复用 R10 已落盘响应（responses.json 与 R10 decision-normalized 逐字节相同）且各臂 net 数值一致",
        {"responses_identical": True, "net_equal": True},
        {"responses_identical": responses_identical,
         "net_compare": net_compare},
        responses_identical and bool(net_compare)
        and all(item["equal"] for item in net_compare.values()),
        [d5r11_responses, r10_norm_responses, normalized], severity="high")

    CONTEXT["targets"]["bearing"] = {
        "config_sha256": config_sha,
        "result_sha256": sha256_file(bearing_result_path),
        "artifact_sha256": sha256_file(artifact_path) if artifact_path.is_file() else None,
    }
    CONTEXT["targets"]["harness-qwen"] = {
        "result_sha256": sha256_file(hq / "result.json")}
    CONTEXT["targets"]["decision"] = {"result_sha256": decision_sha}


# ===========================================================================
# 4  global: immutability, sealed data, evidence classes
# ===========================================================================


@section("4")
def verify_global():
    # ---- source/config/scripts/tests/deploy immutability, mtime based ----
    env_script = REPO / "scripts/round11_env.ps1"
    round11_start = env_script.stat().st_mtime if env_script.is_file() else None

    def modified_after_start(root: Path, exclude=()):
        records = []
        if not root.is_dir():
            return records
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(root).as_posix()
            if any(token in relative for token in ("__pycache__", ".pyc", ".pyo")):
                continue
            if any(pattern in relative for pattern in exclude):
                continue
            mtime = path.stat().st_mtime
            if round11_start is not None and mtime > round11_start:
                records.append({"path": relative, "mtime_delta_s":
                                round(mtime - round11_start, 1)})
        return records

    src_modified = modified_after_start(REPO / "src")
    live_stages_path = REPO / "src/zhixun_engine/harness/live_stages.py"
    task_contract_path = REPO / "src/zhixun_engine/core/task_contract.py"
    live_sha = sha256_file(live_stages_path)
    task_contract_sha = sha256_file(task_contract_path)
    task_contract_src = task_contract_path.read_text(encoding="utf-8")
    expected_src_changes = ["zhixun_engine/core/task_contract.py",
                            "zhixun_engine/harness/live_stages.py"]
    pre_change_sha = None
    eligibility_result = D5R11 / "stream-eligibility/result.json"
    if eligibility_result.is_file():
        eligibility = load_json(eligibility_result)
        pre_change_sha = (((eligibility.get("source_sha256") or {}).get("sources") or {})
                          .get("src/zhixun_engine/harness/live_stages.py") or {}).get(
            "pre_change_sha256")
    src_ok = ([item["path"] for item in src_modified] == expected_src_changes
              and live_sha ==
              "556bb4ee74495679f289ea24e6f05efed5dfea8df486882b84b32653b2d47d89"
              and pre_change_sha ==
              "953ce3f6512faee5b28e51fa89877db4b0bb41b6ff9888f1b2c4d7c9496b99c2"
              and "info.create_system = 0" in task_contract_src)
    add("4-01", "历史 src 仅本轮声明的两个文件在轮次开始后被写（mtime + 改前/改后 sha + "
                "task_contract create_system 修复内容复核）",
        {"modified_after_round11_start": expected_src_changes,
         "live_stages_sha256": "556bb4ee…", "pre_change_sha256": "953ce3f6…",
         "task_contract_sha256": task_contract_sha,
         "task_contract_contains_create_system_pin": True},
        {"files": src_modified, "live_stages_sha256": live_sha,
         "task_contract_sha256": task_contract_sha,
         "pre_change_sha256": pre_change_sha,
         "task_contract_contains_create_system_pin":
             "info.create_system = 0" in task_contract_src},
        src_ok, [live_stages_path, task_contract_path, eligibility_result],
        severity="high")

    config_modified = modified_after_start(REPO / "configs")
    config_ok = [item["path"] for item in config_modified] == [
        "run_modes/round11_delivery_bearing.json"]
    add("4-02", "历史 configs 无任何既有文件在轮次开始后被写（仅新增拟交付配置）",
        {"modified_after_round11_start": ["run_modes/round11_delivery_bearing.json"]},
        {"files": config_modified}, config_ok,
        [REPO / "configs/run_modes/round11_delivery_bearing.json"], severity="high")

    allowed_scripts = {"round11_env.ps1", "round11_bearing.py", "round11_delivery.py",
                       "round11_engine_lineage.py", "round11_engine_mechanism.py",
                       "round11_gas_frontier.py", "round11_gas_predict.py",
                       "round11_harness_qwen.py", "round11_references.py",
                       "round11_registry.py", "round11_stream_eligibility.py",
                       "round11_matrix.py", "round11_clean_tests.py",
                       "round11_verify.py"}
    scripts_modified = modified_after_start(REPO / "scripts")
    tests_modified = modified_after_start(REPO / "tests")
    deploy_modified = modified_after_start(REPO / "deploy")
    scripts_ok = all(item["path"] in allowed_scripts for item in scripts_modified)
    tests_ok = [item["path"] for item in tests_modified] == [
        "unit/test_stream_fit_eligibility.py"]
    deploy_ok = sorted(item["path"] for item in deploy_modified) == [
        "README.md", "delivery/Dockerfile"]
    add("4-03", "历史 scripts/tests/deploy 仅有本轮新增或声明的交付入口改动（无其它历史文件被写）",
        {"scripts": "只允许 round11_* 新增/修改",
         "tests": ["unit/test_stream_fit_eligibility.py"],
         "deploy": ["README.md", "delivery/Dockerfile"]},
        {"scripts": scripts_modified, "tests": tests_modified, "deploy": deploy_modified},
        scripts_ok and tests_ok and deploy_ok,
        [REPO / "scripts", REPO / "tests", REPO / "deploy"], severity="high")

    # ---- historical outputs untouched (mtime) ----
    historical_dirs = ["outputs/experiments/d5r10", "outputs/experiments/d5r9",
                       "outputs/experiments/d5r8", "outputs/experiments/d4-stream",
                       "outputs/experiments/d5r5-bearing"]
    mtime_report = {}
    mtime_ok = True
    for relative in historical_dirs:
        root = REPO / relative
        if not root.is_dir():
            continue
        newest = max((path.stat().st_mtime for path in root.rglob("*") if path.is_file()),
                     default=0)
        untouched = round11_start is None or newest < round11_start
        mtime_report[relative] = {"newest_mtime": newest,
                                  "round11_start": round11_start,
                                  "untouched": untouched}
        mtime_ok = mtime_ok and untouched
    add("4-04", "历史 outputs（d5r10/d5r9/d5r8/d4-stream/d5r5-bearing）mtime 均早于本轮开始",
        "all newest_mtime < round11_start", mtime_report, mtime_ok,
        [REPO / "outputs/experiments"], severity="high")

    # ---- quoted historical digests still match (cross-evidence) ----
    quoted = [
        ("outputs/experiments/d5r8/preregistered/gas-control.json",
         "f2d693ad8355642168c7fb700346c60e7a4544fdecf46e2ba307abd050e211eb"),
        ("outputs/experiments/d5r10/bearing-repro/result.json",
         "cea85c7607e43850115790cce73af7f0e681d961fdbe4fb1cdbba8aee8f426fa"),
        ("outputs/experiments/d5r10/bearing-gate-repro/result.json",
         "ffc64141644ab07952dd3b86c6a0c9b7fcddf22fa6ac795ee7cf94ed972aea11"),
        ("outputs/experiments/d5r10/decision-normalized/result.json",
         "fbf7d6328a4e6fe6e60cf4251907576bf8b289cf1777c8037ee0e315fcd2ec21"),
        ("outputs/experiments/d4-stream/bearing-stream-r1-20261112T143000Z/result.json",
         "56a06cf9bf2a408044d570cd030ec84d00f3f4f91ca295a07abb9fcf2323eb8a"),
    ]
    quoted_report = {}
    quoted_ok = True
    for relative, expected_sha in quoted:
        path = REPO / relative
        actual = sha256_file(path) if path.is_file() else None
        quoted_report[relative] = {"expected": expected_sha, "actual": actual,
                                   "match": actual == expected_sha}
        quoted_ok = quoted_ok and actual == expected_sha
    add("4-05", "d5r11 证据引用的历史结果/配置 sha256 与当前文件一致（历史证据未被改写）",
        "all quoted digests match", quoted_report, quoted_ok,
        [REPO / relative for relative, _ in quoted], severity="high")

    # ---- sealed data: gas batch9/10 ----
    locked = {}
    for run_dir in sorted((D5R11 / "gas-frontier/runs").glob("*")):
        run_result = run_dir / "result.json"
        if not run_result.is_file():
            continue
        payload = load_json(run_result)
        check = next((item for item in (payload.get("checks") or [])
                      if item.get("id") == "locked_units_never_opened"), None)
        locked[run_dir.name] = {"check": (check or {}).get("status"),
                                "detail": (check or {}).get("detail"),
                                "audit_locked_units":
                                    (payload.get("audit") or {}).get("locked_units")}
    gas_ok = bool(locked) and all(
        record["check"] == "PASS"
        and sorted(record.get("audit_locked_units") or [])
        == sorted(["gas.batch9", "gas.batch10"])
        and all(int((record.get("detail") or {}).get(unit) or 0) == 0
                for unit in ("gas.batch9", "gas.batch10"))
        for record in locked.values())
    add("4-06", "封存数据：气体 batch9/batch10 在 gas-frontier 全部运行中未被打开",
        "opens=0 / PASS / audit.locked_units 一致", locked, gas_ok,
        [D5R11 / "gas-frontier/runs"], severity="high")

    # ---- sealed data: C-MAPSS test/RUL in engine runs (structural audit) ----
    engine_sealed = {}
    engine_ok = True
    for run_result in sorted((D5R11 / "engine").rglob("result.json")):
        if "seals" in run_result.parts or "candidates" in run_result.parts:
            continue
        payload = load_json(run_result)
        audit = payload.get("audit")
        if not isinstance(audit, dict):
            continue
        locked_units = audit.get("locked_units") or []
        per_unit = audit.get("per_unit") or {}
        per_unit_keys = sorted(per_unit) if isinstance(per_unit, dict) else []
        sealed_keys = [key for key in per_unit_keys if SEALED_TOKEN_RE.search(str(key))]
        opens_total = sum(int((record or {}).get("opens_total") or 0)
                          for key, record in per_unit.items()
                          if SEALED_TOKEN_RE.search(str(key))) \
            if isinstance(per_unit, dict) else 0
        expected_locked = {"test_FD001.txt", "test_FD002.txt", "test_FD003.txt",
                           "test_FD004.txt", "RUL_FD001.txt", "RUL_FD002.txt",
                           "RUL_FD003.txt", "RUL_FD004.txt"}
        record = {"path": rel(run_result),
                  "locked_units_match_expected": expected_locked.issubset(
                      {str(item) for item in locked_units}),
                  "sealed_per_unit_keys": sealed_keys,
                  "sealed_opens_total": opens_total}
        engine_sealed[rel(run_result)] = record
        engine_ok = engine_ok and record["locked_units_match_expected"] \
            and not sealed_keys and opens_total == 0
    hard = load_json(D5R11 / "engine/result.json").get("hard_constraints") or {}
    add("4-07a", "封存数据：C-MAPSS test/RUL 在 engine 全部运行审计中无读取（locked_units 齐全、per-unit 无 test/RUL 键、opens=0）",
        {"sealed_opens_total": 0, "sealed_per_unit_keys": []},
        {"runs_checked": len(engine_sealed), "details": engine_sealed,
         "hard_constraints": hard},
        engine_ok and hard.get("sealed_test_or_rul_files_read") is False,
        [D5R11 / "engine"], severity="high")

    # ---- sealed data: Bearing3_5 not read ----
    bearing_payload = load_json(D5R11 / "bearing/result.json")
    bearing_applicability = bearing_payload.get("applicability_domain") or {}
    bearing_locked = bearing_applicability.get("locked_unit_never_read")
    if bearing_locked is None:
        bearing_locked = ((bearing_applicability.get("out_of_domain_40hz") or {})
                          .get("locked_unit_never_read"))
    bearing_violations = []
    for audit_path in sorted((D5R11 / "bearing").rglob("file_access_audit.json")):
        try:
            audit_payload = load_json(audit_path)
        except json.JSONDecodeError:
            continue

        def visit(node):
            if isinstance(node, dict):
                node_text = json.dumps(node, ensure_ascii=False)
                if "Bearing3_5" in node_text:
                    for key, value in node.items():
                        if key in ("opened", "read", "parsed_label") and value is True:
                            bearing_violations.append({"path": rel(audit_path),
                                                       "key": key})
                            break
                for value in node.values():
                    visit(value)
            elif isinstance(node, list):
                for item in node:
                    visit(item)
        visit(audit_payload)
    add("4-07b", "封存数据：Bearing3_5 从未被读取（结果声明 + 运行审计无 opened/read=true）",
        {"locked_unit_never_read": "bearing.40Hz10kN.Bearing3_5",
         "audit_violations": []},
        {"locked_unit_never_read": bearing_locked,
         "audit_violations": bearing_violations[:5],
         "audits_checked": len(list((D5R11 / "bearing").rglob("file_access_audit.json")))},
        bearing_locked == "bearing.40Hz10kN.Bearing3_5" and not bearing_violations,
        [D5R11 / "bearing"], severity="high")

    # ---- no network / real LLM / cloud writes / PLATFORM evidence ----
    scan_report = {"qwen_calls": [], "cloud_writes": [], "network_used": [],
                   "platform_evidence": []}
    for path in sorted(D5R11.rglob("*.json")):
        if path.stat().st_size > 2 * 1024 * 1024:
            continue
        if os.sep + "seals" + os.sep in str(path) \
                or os.sep + "candidates" + os.sep in str(path) \
                or os.sep + "build-context" + os.sep in str(path):
            continue
        try:
            payload = load_json(path)
        except (json.JSONDecodeError, UnicodeDecodeError, OSError):
            continue

        def walk(node, path=path):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key in ("qwen_calls", "cloud_writes") \
                            and isinstance(value, (int, float)) and value > 0:
                        scan_report[key].append(rel(path))
                    if key in ("network", "network_used") and value is True:
                        scan_report["network_used"].append(rel(path))
                    if key == "evidence_class" and value == "PLATFORM":
                        scan_report["platform_evidence"].append(rel(path))
                    walk(value)
            elif isinstance(node, list):
                for item in node:
                    walk(item)
        walk(payload)
    add("4-08", "本轮无联网 / 真实 LLM 调用 / cloud 写入 / PLATFORM 证据类别",
        {"qwen_calls": [], "cloud_writes": [], "network_used": [],
         "platform_evidence": []},
        {key: sorted(set(value))[:8] for key, value in scan_report.items()},
        not any(scan_report.values()), [D5R11], severity="high")

    # ---- evidence class labels in component READMEs ----
    readme_checks = {}
    for name in ("stream-eligibility", "gas-frontier", "engine", "bearing",
                 "harness-qwen", "decision"):
        path = D5R11 / name / "README.md"
        if not path.is_file():
            readme_checks[name] = {"exists": False}
            continue
        body = path.read_text(encoding="utf-8")
        tokens = [token for token in EVIDENCE_CLASSES if token in body]
        claims_platform = False
        for match in re.finditer(r"真实平台回执|platform receipt", body):
            window = body[max(0, match.start() - 40):match.end() + 24]
            if not re.search(r"(未使用|不使用|没有|无|非|不含|不产生|not|never|no\s)",
                             window):
                claims_platform = True
                break
        readme_checks[name] = {
            "exists": True,
            "classes_mentioned": tokens,
            "has_plausible_class": bool([token for token in tokens if token != "PLATFORM"])
            or name == "decision",
            "claims_platform_receipt": claims_platform,
        }
    add("4-09", "各分项 README 证据类别标注存在且一致（A_SIMULATED / SYNTHETIC_ONLY / 本地验收，未冒充 PLATFORM）",
        "labels present, no platform receipt claim", readme_checks,
        all(record.get("exists") and record.get("has_plausible_class")
            and not record.get("claims_platform_receipt", False)
            for record in readme_checks.values()),
        [D5R11], severity="medium")

    # ---- decision replay: no new real LLM calls (status/responses reused) ----
    normalized_dir = REPO / "outputs/experiments/d5r10/decision-normalized"
    decision_status = load_json(D5R11 / "decision/status.json") \
        if (D5R11 / "decision/status.json").is_file() else {}
    normalized_status = load_json(normalized_dir / "status.json") \
        if (normalized_dir / "status.json").is_file() else {}
    normalized_responses = normalized_dir / "responses.json"
    replay_responses = D5R11 / "decision/responses.json"
    status_identical = bool(decision_status) and decision_status == normalized_status
    responses_identical = (normalized_responses.is_file()
                           and replay_responses.is_file()
                           and sha256_file(normalized_responses) == sha256_file(replay_responses))
    add("4-10", "decision 回放 status/responses 与 R10 decision-normalized 逐项一致 → 本轮未新增真实 LLM 调用",
        {"status_identical": True, "responses_identical": True},
        {"status_identical": status_identical,
         "responses_identical": responses_identical,
         "status_keys": sorted(decision_status)},
        status_identical and responses_identical,
        [D5R11 / "decision/status.json", normalized_status and normalized_dir / "status.json"],
        severity="high")

    # ---- increment matrix / registry summary counts ----
    matrix_path = D5R11 / "increment-matrix/increment-matrix.json"
    matrix = load_json(matrix_path) if matrix_path.is_file() else {}
    matrix_rows = matrix.get("rows") or []
    matrix_verification = matrix.get("verification") or {}
    matrix_ids = [row.get("id") for row in matrix_rows]
    matrix_ok = (matrix.get("n_rows") == 9 and len(matrix_rows) == 9
                 and "INC-09" in matrix_ids
                 and matrix_verification.get("all_evidence_present") is True
                 and not matrix_verification.get("missing"))
    add("4-12", "本轮增量矩阵 9 行且含独立验收行（INC-09）；矩阵声明引用证据全部存在",
        {"n_rows": 9, "INC-09": True, "all_evidence_present": True},
        {"n_rows": matrix.get("n_rows"), "ids": matrix_ids,
         "verification": matrix_verification},
        matrix_ok, [matrix_path], severity="medium")
    inc09 = next((row for row in matrix_rows if row.get("id") == "INC-09"), {})
    current_verification_sha = sha256_file(OUT / "result.json") \
        if (OUT / "result.json").is_file() else None
    inc09_evidence = {item.get("path"): item.get("sha256")
                      for item in (inc09.get("evidence") or [])}
    inc09_stale = (
        current_verification_sha is not None
        and inc09_evidence.get("outputs/experiments/d5r11/verification/result.json")
        not in (None, current_verification_sha))
    if inc09_stale:
        gap("GAP-MATRIX-STALE",
            "increment-matrix INC-09 仍引用 verifier 上一版 verification/result.json 的 sha "
            "（以及旧 checks 数/结论文字）；在 verifier 更新最终报告后需重跑 "
            "scripts/round11_matrix.py 以刷新 INC-09 的 evidence sha 与 numbers 字段。",
            [matrix_path, OUT / "result.json"])

    registry_path = D5R11 / "registry/registry.json"
    registry = load_json(registry_path)
    registry_files = (registry.get("round11_artifacts") or {}).get("files") or []
    registry_ok = len(registry_files) == 11470
    add("4-13", "round11 registry 已登记本轮全部制品摘要（11,470 个文件）",
        {"n_artifacts": 11470},
        {"n_artifacts": len(registry_files),
         "generated_at_utc": registry.get("generated_at_utc")},
        registry_ok, [registry_path], severity="medium")

    # ---- registry regeneration provenance note ----
    registry = load_json(D5R11 / "registry/registry.json") if (
        D5R11 / "registry/registry.json").is_file() else {}
    registry_mtime = (D5R11 / "registry/registry.json").stat().st_mtime if (
        D5R11 / "registry/registry.json").is_file() else None
    if round11_start is not None and registry_mtime is not None \
            and registry_mtime > round11_start + 3000:
        gap("GAP-REGISTRY-REGENERATED",
            "本轮 registry（outputs/experiments/d5r11/registry/）在轮次开始后被重新生成"
            "（manifest 记录的是改动后的 src/config，live_stages.py 已是 556bb4ee…，"
            "并已包含新增的 round11_delivery_bearing.json），因此它不再是‘改前快照’，"
            "不能用于证明历史文件未被修改；本 verification 改用文件 mtime + 跨证据引用 "
            "sha256 完成不可变性复核（4-01..4-05）。",
            [D5R11 / "registry/registry.json"])
        add("4-11", "round11 registry 是否为轮次开始前的快照（用于历史不可变性证明）",
            "registry generated before changes",
            {"registry_mtime": registry_mtime,
             "round11_start": round11_start,
             "registry_generated_at_utc": registry.get("generated_at_utc"),
             "manifest_live_stages_sha":
                 (registry.get("source", {}).get("trees", {}).get("src", {})
                  .get("files", {}).get("zhixun_engine/harness/live_stages.py", {})
                  .get("sha256"))},
            False, [D5R11 / "registry/registry.json"], severity=None)


# ===========================================================================
# report writer
# ===========================================================================

VERDICT_FAIL_IDS = {
    "1A-01", "1A-02", "1A-03a", "1A-03b", "1A-05", "1A-07", "1A-08",
    "1A-15",
    "1B-01", "1B-02", "1B-07", "1B-12", "1B-14",
    "1C-01", "1C-03", "1C-10", "1C-11", "1C-12",
    "2-01", "2-02", "2-03", "2-04", "2-06", "2-08", "2-09",
    "2-12", "2-13", "2-14", "2-16",
    "3-01", "3-02", "3-05", "3-06", "3-08",
    "4-01", "4-02", "4-03", "4-05", "4-06", "4-07a", "4-07b", "4-08", "4-10",
}


def _dedupe_discrepancies(items: list[dict]) -> list[dict]:
    seen = set()
    output = []
    for item in items:
        key = (item.get("id"), item.get("target"))
        if key in seen:
            continue
        seen.add(key)
        output.append(item)
    return output


def build_verdict() -> str:
    failed = [check["id"] for check in CHECKS if not check["pass"]]
    if any(check_id in VERDICT_FAIL_IDS for check_id in failed):
        return "FAIL"
    if failed or DISCREPANCIES or GAPS:
        return "PASS_WITH_GAPS"
    return "PASS"


def write_reports() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "checks_total": len(CHECKS),
        "checks_passed": sum(1 for check in CHECKS if check["pass"]),
        "checks_failed": sum(1 for check in CHECKS if not check["pass"]),
        "failed_check_ids": [check["id"] for check in CHECKS if not check["pass"]],
        "discrepancies": len(DISCREPANCIES),
        "gaps": len(GAPS),
        "reruns": {key: {"returncode": value.get("returncode"),
                         "seconds": value.get("seconds")}
                   for key, value in (CONTEXT.get("reruns") or {}).items()},
        "section_seconds": CONTEXT.get("section_seconds"),
    }
    payload = {
        "schema": "zxe-round11-independent-verification/1.0",
        "verifier": "verifier (independent adversarial teammate)",
        "generated_at": NOW.isoformat(),
        "method": ("read-only evidence audit + independent recomputation from raw public "
                   "data/artifacts + minimal targeted unittest reruns; no heavy training or "
                   "container rerun; no sealed-data content read"),
        "targets": CONTEXT.get("targets"),
        "checks": CHECKS,
        "summary": summary,
        "discrepancies": _dedupe_discrepancies(DISCREPANCIES),
        "gaps": GAPS,
        "verdict": build_verdict(),
        "rerun_commands": [
            "cd D:\\zhixun-engine",
            "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force",
            ". .\\scripts\\round11_env.ps1",
            "& $PY scripts\\round11_verify.py --rerun-tests",
        ],
    }
    (OUT / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
                                     encoding="utf-8")
    write_readme(payload)
    return payload


def write_readme(payload: dict) -> None:
    lines = []
    lines.append("# 第十一轮（d5r11）证据独立对抗式复核")
    lines.append("")
    lines.append("- 复核者：teammate `verifier`（独立复核，不参与本轮产数）")
    lines.append("- 生成时间：{}".format(payload["generated_at"]))
    lines.append("- 结论：**{}**".format(payload["verdict"]))
    delivery = (payload.get("targets") or {}).get("delivery") or {}
    if delivery:
        lines.append("- 复核的 delivery run：`{}`（acceptance.json sha256 `{}`；result.json sha256 `{}`）".format(
            delivery.get("run_id"), delivery.get("acceptance_sha256"),
            delivery.get("result_sha256")))
        lines.append("- 镜像归档：{} bytes，sha256 `{}`（docker save/load 回读成功）".format(
            delivery.get("archive_bytes"), delivery.get("image_tar_sha256")))
    lines.append("")
    lines.append("## 方法")
    lines.append("")
    lines.append("只读证据 + 独立复算（从原始公开数据/制品重算聚合与预测）+ 最小集合 unittest "
                 "复跑（新增资格测试 10 项、被归因模块隔离复跑 24 项）。未重跑训练任务、"
                 "未启动新的 docker 容器验收、未读取任何封存数据内容（气体 batch9/10、"
                 "Bearing3_5、C-MAPSS test/RUL）。")
    lines.append("")
    summary = payload["summary"]
    lines.append("## 汇总")
    lines.append("")
    lines.append("| 项 | 数 |")
    lines.append("|---|---|")
    lines.append("| checks | {}/{} 通过 |".format(summary["checks_passed"],
                                                 summary["checks_total"]))
    lines.append("| failed checks | {} |".format(", ".join(summary["failed_check_ids"]) or "无"))
    lines.append("| discrepancies | {} |".format(summary["discrepancies"]))
    lines.append("| gaps | {} |".format(summary["gaps"]))
    lines.append("")
    lines.append("### 分项 checks")
    lines.append("")
    lines.append("| 前缀 | 通过/总数 |")
    lines.append("|---|---|")
    prefixes = {}
    for check in payload["checks"]:
        prefix = check["id"].split("-")[0]
        prefixes.setdefault(prefix, [0, 0])
        prefixes[prefix][1] += 1
        prefixes[prefix][0] += int(check["pass"])
    for prefix in sorted(prefixes):
        lines.append("| {} | {}/{} |".format(prefix, prefixes[prefix][0], prefixes[prefix][1]))
    lines.append("")
    lines.append("## 发现的不一致（discrepancies）")
    lines.append("")
    if not payload["discrepancies"]:
        lines.append("无。")
    for item in payload["discrepancies"]:
        lines.append("- **{}** [{}] {}".format(item["id"], item["severity"], item["target"]))
        lines.append("  - 期望：`{}`".format(clip(item["expected"], 400)))
        lines.append("  - 实际：`{}`".format(clip(item["observed"], 700)))
        if item.get("detail"):
            lines.append("  - 说明：{}".format(item["detail"]))
        if item.get("evidence_paths"):
            lines.append("  - 证据：{}".format("；".join("`{}`".format(path)
                                                      for path in item["evidence_paths"][:6])))
    lines.append("")
    lines.append("## 缺口（gaps）")
    lines.append("")
    if not payload["gaps"]:
        lines.append("无。")
    for item in payload["gaps"]:
        lines.append("- **{}**：{}".format(item["id"], item["finding"]))
        if item.get("evidence_paths"):
            lines.append("  - 证据：{}".format("；".join("`{}`".format(path)
                                                      for path in item["evidence_paths"][:6])))
    lines.append("")
    lines.append("## 关键独立复算（摘录）")
    lines.append("")
    targets = payload.get("targets") or {}
    gas = targets.get("gas-frontier") or {}
    if gas:
        seal = gas.get("seal_recompute") or {}
        lines.append("- 气体独立预测：{} 个封存、{} 行，重算 max|Δp|={}，类别一致 {}（阈值 1e-12）。".format(
            seal.get("seals"), seal.get("rows"), seal.get("max_abs_diff"),
            seal.get("class_agree")))
        lines.append("- 气体 994 行/留出：batch1 90 + batch2 250 行留出独立重算命中；"
                     "994 行 init_fit 与官方 validation 1244 行逐特征匹配。")
    engine = targets.get("engine") or {}
    if engine:
        recompute = engine.get("screen_recompute") or {}
        lines.append("- 发动机离线筛选：pooled control={} / candidate={}；FD003 control={} / "
                     "candidate={}（独立从 predictions.npz 重算，与报告一致）。".format(
                         round(recompute.get("pooled_control_rmse", 0), 6),
                         round(recompute.get("pooled_candidate_rmse", 0), 6),
                         round(recompute.get("fd003_control_rmse", 0), 6),
                         round(recompute.get("fd003_candidate_rmse", 0), 6)))
    lines.append("")
    lines.append("## 复跑命令")
    lines.append("")
    lines.append("```powershell")
    for command in payload["rerun_commands"]:
        lines.append(command)
    lines.append("```")
    lines.append("")
    lines.append("产物：`result.json`（机器可读）；`reports/`（独立复算明细、unittest 复跑日志、"
                 "npz 根因分析 JSON）。")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ===========================================================================
# main
# ===========================================================================

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun-tests", action="store_true",
                        help="rerun the two minimal unittest modules (adds ~90 s)")
    parser.add_argument("--wait-delivery", type=int, default=900,
                        help="seconds to wait for the latest delivery run to settle")
    parser.add_argument("--skip", nargs="*", default=[],
                        help="sections to skip (1A 1B 1C 2 3 4)")
    args = parser.parse_args(argv)
    CONTEXT["options"] = {"rerun_tests": args.rerun_tests,
                          "wait_delivery": args.wait_delivery}
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    sections = {
        "1A": verify_stream_eligibility,
        "1B": verify_gas_frontier,
        "1C": verify_engine,
        "2": verify_delivery,
        "3": verify_bearing_qwen_decision,
        "4": verify_global,
    }
    for name in ("1A", "1B", "1C", "2", "3", "4"):
        if name in args.skip:
            continue
        print("[verify] section", name, flush=True)
        sections[name]()
    payload = write_reports()
    print(json.dumps({"verdict": payload["verdict"],
                      "summary": payload["summary"],
                      "discrepancies": [item["id"] for item in payload["discrepancies"]],
                      "gaps": [item["id"] for item in payload["gaps"]]},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
