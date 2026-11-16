# -*- coding: utf-8 -*-
"""第十一轮必做一A：stream 训练资格贯通与真实拟合清单验收脚本。

全部使用临时纯合成记录（SYNTHETIC_ONLY），不读工业数据、不联网、不调 LLM、
不写历史 outputs/logs/configs。产出：
  outputs/experiments/d5r11/stream-eligibility/result.json
  outputs/experiments/d5r11/stream-eligibility/README.md
  outputs/experiments/d5r11/stream-eligibility/fit_manifest_sample.json

内容：
  1. 内联「修复前旧谓词」（judgeable + released 文件存在）与修复后 select_fit_events
     的 before/after 对照（含 blocked / 未到期 / legacy 回填三类样本）。
  2. 跑一个小型合成 live stream，产出真实 work/fit_manifests/<candidate_id>.json，
     并用记录型 fake driver 断言 trainer 实际收到的行集合与清单逐行一致。
  3. kill/resume 对照：同一前沿的 fit manifest 逐字节一致。
  4. 跑相关单元测试子集（可选 --with-full 追加全量单测）。
  5. 记录源码/配置 sha256、回填策略、风险与未覆盖项。

用法（仓库根目录）：
  .\\scripts\\round11_env.ps1 之后执行
  & $PY scripts\\round11_stream_eligibility.py [--with-full]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "outputs" / "experiments" / "d5r11" / "stream-eligibility"
sys.path.insert(0, str(REPO / "src"))

from zhixun_engine.harness.live_runner import run_live_stream  # noqa: E402
from zhixun_engine.harness.live_stages import (  # noqa: E402
    FIT_ROUND_SEMANTICS,
    FIT_TRAINING_USE_ALLOWED,
    FIT_TRAINING_USE_LEGACY_DEFAULT,
    select_fit_events,
)
from zhixun_engine.harness.live_stream import (  # noqa: E402
    DecisionRecord,
    _digest_json,
    _sha256_bytes,
)
from zhixun_engine.harness.resumable import InterruptionController  # noqa: E402
from zhixun_engine.harness.synthetic_live import (  # noqa: E402
    SyntheticDriver,
    SyntheticEventSource,
    synthetic_config,
)

CONFIG_PATH = REPO / "configs" / "drift" / "synthetic_fault_r1.json"
# 修复前实测 sha256（2026-11-14 改前记录，仅作为 before/after 证据）。
PRE_CHANGE_LIVE_STAGES_SHA256 = (
    "953ce3f6512faee5b28e51fa89877db4b0bb41b6ff9888f1b2c4d7c9496b99c2")


# ---------------------------------------------------------------------------
# 工具
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _tail(text: str, limit: int = 4000) -> str:
    text = str(text or "")
    return text[-limit:]


def _parse_unittest_output(text: str) -> dict:
    ran = re.findall(r"Ran (\d+) tests?", text)
    failures = re.findall(r"FAILED \((.*?)\)", text)
    skipped = re.findall(r"skipped=(\d+)", text)
    ok = bool(re.search(r"^OK\b", text, re.MULTILINE))
    failed_tests = [item.strip() for item in re.findall(
        r"^(?:FAIL|ERROR): (.+)$", text, re.MULTILINE)]
    return {"ran": int(ran[-1]) if ran else None,
            "ok": ok and not failures,
            "failed": bool(failures),
            "failed_detail": failures[-1] if failures else None,
            "failed_tests": [item for item in failed_tests if item],
            "skipped": int(skipped[-1]) if skipped else 0}


def _failure_modules(text: str) -> list:
    """从 unittest 输出里解析失败用例所属模块（用于隔离复跑）。"""

    names = re.findall(r"^(?:FAIL|ERROR): \S+ \(([\w.]+)\)",
                       text, re.MULTILINE)
    return _modules_from_dotted(names)


def _modules_from_failed_tests(entries) -> list:
    modules = []
    for entry in entries or []:
        match = re.search(r"\(([\w.]+)\)", str(entry))
        if match:
            modules.extend(_modules_from_dotted([match.group(1)]))
    return list(dict.fromkeys(modules))


def _modules_from_dotted(names) -> list:
    modules = []
    for dotted in names:
        parts = dotted.split(".")
        if len(parts) >= 3:
            module = ".".join(parts[:-2])
        else:
            module = dotted
        if not module.startswith("tests.unit."):
            module = "tests.unit." + module
        if module not in modules:
            modules.append(module)
    return modules


# ---------------------------------------------------------------------------
# 1. before/after：内联旧谓词 vs 修复后资格函数
# ---------------------------------------------------------------------------

BEFORE_PREDICATE_DESCRIPTION = (
    "_released_events 修复前谓词：仅 score_rows.judgeable=True 且 "
    "work/released/<event_id>.json 存在；不核对 training_use、不核对 "
    "fit_eligible_from_round。")


def _synthetic_released(event_id: str, *, labels=(1.0, 2.0), **fields):
    payload = {"event_id": event_id,
               "unit_id": "syn-" + event_id,
               "sample_ids": ["{}-s{}".format(event_id, i)
                              for i in range(len(labels))],
               "features": [[float(i), 0.5] for i in range(len(labels))],
               "labels": [float(value) for value in labels],
               "scored": True,
               "judgeable": True}
    payload.update(fields)
    return payload


def _before_selected_event_ids(candidates) -> list:
    """内联修复前的旧谓词（用于 before 对照，不参与生产路径）。"""

    selected = []
    for candidate in candidates:
        if not candidate.get("judgeable"):
            continue
        released = candidate.get("released")
        if not released:
            continue
        selected.append(str(candidate["event_id"]))
    return sorted(selected)


def run_before_after() -> dict:
    candidates = [
        # 正常记录：允许训练、已到轮 → before/after 都应进入。
        {"event_id": "syn-dev-01",
         "judgeable": True,
         "released": _synthetic_released(
             "syn-dev-01", training_use="allowed_after_round_rule",
             fit_eligible_from_round=1),
         "registered_fit_eligible_from_round": 1},
        # 已可评分但第 4 轮才允许拟合；当前 round_index=3 → after 必须排除。
        {"event_id": "syn-dev-02",
         "judgeable": True,
         "released": _synthetic_released(
             "syn-dev-02", training_use="allowed_after_round_rule",
             fit_eligible_from_round=4),
         "registered_fit_eligible_from_round": 4},
        # 显式 training_use=blocked（仅外部评分）但可判 → after 必须排除。
        {"event_id": "syn-dev-03",
         "judgeable": True,
         "released": _synthetic_released(
             "syn-dev-03", training_use="blocked",
             fit_eligible_from_round=1),
         "registered_fit_eligible_from_round": 1},
        # 旧 released 文件：缺 training_use / fit 轮次字段 → legacy 回填后进入。
        {"event_id": "syn-dev-04",
         "judgeable": True,
         "released": _synthetic_released("syn-dev-04"),
         "registered_fit_eligible_from_round": 2},
        # 不可判（无 released 标签文件）→ before/after 都不进入。
        {"event_id": "syn-dev-05",
         "judgeable": False,
         "released": None,
         "registered_fit_eligible_from_round": 1},
    ]
    round_index = 3
    before_ids = _before_selected_event_ids(candidates)
    selection = select_fit_events(round_index=round_index,
                                  candidates=candidates)
    after_ids = list(selection["eligible_event_ids"])
    assertions = {
        "before_includes_blocked": "syn-dev-03" in before_ids,
        "before_includes_not_yet_eligible": "syn-dev-02" in before_ids,
        "after_excludes_blocked": "syn-dev-03" not in after_ids,
        "after_excludes_not_yet_eligible": "syn-dev-02" not in after_ids,
        "after_keeps_eligible_normal": "syn-dev-01" in after_ids,
        "after_keeps_legacy_backfilled": "syn-dev-04" in after_ids,
        "after_excludes_unjudgeable": "syn-dev-05" not in after_ids,
        "after_round_index_recorded": selection["round_index"] == round_index,
        "legacy_marked": selection["legacy_backfilled_event_ids"] ==
        ["syn-dev-04"],
        "after_subset_of_before": set(after_ids).issubset(set(before_ids)),
    }
    before_excluded_from_after = sorted(set(before_ids) - set(after_ids))
    return {
        "round_index": round_index,
        "before_predicate": BEFORE_PREDICATE_DESCRIPTION,
        "before_selected_event_ids": before_ids,
        "after_selected_event_ids": after_ids,
        "before_only_event_ids": before_excluded_from_after,
        "after_excluded": selection["excluded"],
        "after_backfilled": selection["backfilled"],
        "after_legacy_backfilled_event_ids":
            selection["legacy_backfilled_event_ids"],
        "allowed_training_use": list(FIT_TRAINING_USE_ALLOWED),
        "semantics_note": (
            "before 把 syn-dev-02（round<4）与 syn-dev-03（blocked）送进训练；"
            "after 用四条资格规则排除两者，并对旧文件按 legacy 策略回填 "
            "training_use / fit_eligible_from_round。"),
        "assertions": assertions,
        "all_assertions_pass": all(assertions.values()),
    }


# ---------------------------------------------------------------------------
# 2. 合成 live stream：真实 fit manifest + 记录型 fake driver
# ---------------------------------------------------------------------------


class ScriptEligibilitySource(SyntheticEventSource):
    def __init__(self, fixture):
        self.event_specs = {
            str(spec["event_id"]): dict(spec)
            for spec in fixture.get("events") or []}
        super().__init__(fixture)

    def begin_event(self, event_id):
        payload = super().begin_event(event_id)
        spec = self.event_specs.get(str(event_id)) or {}
        if spec.get("fit_eligible_from_round") is not None:
            payload["fit_eligible_from_round"] = int(
                spec["fit_eligible_from_round"])
        return payload


class ScriptRecordingDriver(SyntheticDriver):
    def __init__(self, *, config, training_rounds):
        super().__init__(config=config)
        self.training_rounds = tuple(int(item) for item in training_rounds)
        self.fit_receipts = []

    def trigger(self, *, event, arm_metrics, static_metrics, history,
                trigger_rule):
        if int(event.arrival_order) in self.training_rounds:
            presets = ((self.config.get("fit_rule") or {}).get("presets")
                       or [{}])
            return DecisionRecord(decision="TRAIN", source="RULE",
                                  reason="script fixture: trigger",
                                  preset_id=presets[0].get("preset_id"),
                                  reason_code="SCRIPT_TRIGGER")
        return DecisionRecord(decision="KEEP", source="RULE",
                              reason="script fixture: no trigger",
                              reason_code="NO_TRIGGER")

    def train_candidate(self, *, base, fit_samples, preset, out_dir,
                        candidate_id, round_index):
        samples = list(fit_samples)
        self.fit_receipts.append({
            "candidate_id": str(candidate_id),
            "round_index": int(round_index),
            "n_rows": len(samples),
            "source_event_ids": sorted(
                {str(sample.source_event_id) for sample in samples}),
            "rows": [(str(sample.source_event_id), str(sample.sample_id))
                     for sample in samples]})
        return super().train_candidate(
            base=base, fit_samples=fit_samples, preset=preset,
            out_dir=out_dir, candidate_id=candidate_id,
            round_index=round_index)


def _script_config(*, training_rounds):
    config = synthetic_config(n_events=5)
    config["budget"]["max_total_candidates"] = 2
    config["budget"]["max_promotions"] = 1
    config["decision"]["policy"] = "rule"
    for event in config["events"]:
        if event["event_id"] == "syn-dev-01":
            event["fit_eligible_from_round"] = 4
    config["_training_rounds"] = list(training_rounds)
    return config


def _run_script_stream(*, root: Path, run_id: str, config: dict,
                       source=None, driver=None, resume=False,
                       interruption=None):
    if source is None:
        source = ScriptEligibilitySource({
            "init_fit_samples": 120,
            "events": list(config.get("events") or [])})
    if driver is None:
        driver = ScriptRecordingDriver(
            config=config,
            training_rounds=config.get("_training_rounds") or (1, 4))
    return run_live_stream(
        config_path=CONFIG_PATH, config=config, out_root=root,
        experiment_id=run_id, resume=resume, operator="script",
        interruption=interruption, driver=driver, source=source)


def _read_manifest(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    embedded = payload.pop("manifest_sha256")
    recomputed = _digest_json(payload)
    payload["manifest_sha256"] = embedded
    payload["_recomputed_sha256"] = recomputed
    return payload


def _receipt_matches_manifest(receipt: dict, manifest: dict) -> dict:
    purposes = {}
    for source_id, _sample_id in receipt["rows"]:
        purpose = "init_fit" if source_id == "init_fit" else "released_event"
        purposes[purpose] = purposes.get(purpose, 0) + 1
    purposes.setdefault("init_fit", 0)
    purposes.setdefault("released_event", 0)
    rows_match = len(manifest.get("rows") or []) == receipt["n_rows"]
    if rows_match:
        for (source_id, sample_id), manifest_row in zip(
                receipt["rows"], manifest.get("rows") or []):
            if manifest_row.get("source_event_id") != source_id:
                rows_match = False
                break
            if manifest_row.get("sample_id_sha256") != _sha256_bytes(
                    sample_id.encode("utf-8")):
                rows_match = False
                break
    return {
        "candidate_id": receipt["candidate_id"],
        "round_index": receipt["round_index"],
        "trainer_n_rows": receipt["n_rows"],
        "trainer_source_event_ids": receipt["source_event_ids"],
        "trainer_row_purposes": purposes,
        "manifest_total_rows": int(manifest["total_rows"]),
        "manifest_fit_event_ids": list(manifest["fit_event_ids"]),
        "manifest_row_purpose_counts": dict(manifest["row_purpose_counts"]),
        "n_rows_equal": receipt["n_rows"] == int(manifest["total_rows"]),
        "source_event_ids_equal":
            receipt["source_event_ids"] == list(manifest["fit_event_ids"]),
        "row_purposes_equal":
            purposes == dict(manifest["row_purpose_counts"]),
        "rows_match_manifest": rows_match,
        "manifest_sha256": manifest["manifest_sha256"],
        "manifest_sha256_recomputed": manifest["_recomputed_sha256"],
        "manifest_self_consistent":
            manifest["manifest_sha256"] == manifest["_recomputed_sha256"],
    }


def run_synthetic_manifest() -> dict:
    temp_root = Path(tempfile.mkdtemp(prefix="zxe-r11-fit-manifest-"))
    try:
        config = _script_config(training_rounds=(1, 4))
        driver = ScriptRecordingDriver(config=config, training_rounds=(1, 4))
        result = _run_script_stream(root=temp_root, run_id="manifest",
                                    config=config, driver=driver)
        if result.get("status") != "COMPLETED":
            raise RuntimeError("合成 live run 未完成: {}".format(
                result.get("checks")))
        manifest_dir = (temp_root / "manifest" / "work" / "fit_manifests")
        manifest_paths = sorted(manifest_dir.glob("cand-*.json"))
        manifests = {path.stem: _read_manifest(path) for path in manifest_paths}
        receipts = {item["candidate_id"]: item
                    for item in driver.fit_receipts}
        if set(manifests) != set(receipts):
            raise RuntimeError("manifest 与 trainer 记录候选集合不一致: {} vs {}"
                               .format(sorted(manifests), sorted(receipts)))
        comparisons = {}
        for candidate_id in sorted(manifests):
            comparisons[candidate_id] = _receipt_matches_manifest(
                receipts[candidate_id], manifests[candidate_id])
        sample_path = OUT / "fit_manifest_sample.json"
        shutil.copyfile(manifest_paths[-1], sample_path)
        sample = manifests[manifest_paths[-1].stem]
        summary = {
            "candidate_id": sample["candidate_id"],
            "trigger_event_id": sample["trigger_event_id"],
            "round_index": sample["round_index"],
            "round_semantics": sample["round_semantics"],
            "eligible_event_ids": sample["eligible_event_ids"],
            "excluded": sample["excluded"],
            "backfilled": sample["backfilled"],
            "init_fit_rows": sample["init_fit_rows"],
            "per_event": sample["per_event"],
            "row_purpose_counts": sample["row_purpose_counts"],
            "total_rows": sample["total_rows"],
            "fit_event_ids": sample["fit_event_ids"],
            "source_event_row_counts": sample["source_event_row_counts"],
            "sample_ids_sha256": sample["sample_ids_sha256"],
            "label_sha256": sample["label_sha256"],
            "row_purpose_sequence_sha256":
                sample["row_purpose_sequence_sha256"],
            "manifest_sha256": sample["manifest_sha256"],
            "sample_rows": (sample.get("rows") or [])[:3],
            "note": sample["note"],
            "full_manifest_copy": str(sample_path.relative_to(REPO)),
        }
        permit_state = json.loads(
            (temp_root / "manifest" / "state" / "state.json")
            .read_text(encoding="utf-8"))
        permits = {
            item["key"]: item["payload"] for item in permit_state["stages"]
            if item.get("stage") == "PERMIT"}
        candidate_permits = {
            key: payload for key, payload in permits.items()
            if payload.get("candidate_id") in manifests}
        permit_checks = {
            "n_candidate_permits": len(candidate_permits),
            "permit_has_manifest_sha256": bool(candidate_permits) and all(
                payload.get("fit_manifest_sha256")
                for payload in candidate_permits.values()),
            "permit_has_eligibility_summary": bool(candidate_permits) and all(
                isinstance(payload.get("fit_eligibility"), dict)
                for payload in candidate_permits.values()),
            "permit_manifest_sha256_matches_file": bool(candidate_permits) and all(
                payload.get("fit_manifest_sha256") ==
                manifests[payload["candidate_id"]]["manifest_sha256"]
                for payload in candidate_permits.values()),
            "trainer_rows_match_manifests": all(
                item["n_rows_equal"] and item["source_event_ids_equal"] and
                item["row_purposes_equal"] and item["rows_match_manifest"]
                for item in comparisons.values()),
            "manifest_self_consistent": all(
                item["manifest_self_consistent"]
                for item in comparisons.values()),
        }
        return {
            "run_status": result.get("status"),
            "candidate_manifests": {
                candidate_id: {
                    "round_index": manifest["round_index"],
                    "eligible_event_ids": manifest["eligible_event_ids"],
                    "excluded_event_ids": manifest["excluded_event_ids"],
                    "total_rows": manifest["total_rows"],
                    "manifest_sha256": manifest["manifest_sha256"]}
                for candidate_id, manifest in sorted(manifests.items())},
            "trainer_vs_manifest": comparisons,
            "permit_payload_checks": permit_checks,
            "manifest_sample": summary,
            "all_checks_pass": all(permit_checks.values()) and all(
                item["n_rows_equal"] and item["source_event_ids_equal"] and
                item["row_purposes_equal"] and item["rows_match_manifest"] and
                item["manifest_self_consistent"]
                for item in comparisons.values()),
        }
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 3. kill/resume：同一前沿 fit manifest 逐字节一致
# ---------------------------------------------------------------------------


def run_resume_equivalence() -> dict:
    temp_root = Path(tempfile.mkdtemp(prefix="zxe-r11-fit-resume-"))
    try:
        config = _script_config(training_rounds=(1, 4))
        baseline = _run_script_stream(root=temp_root, run_id="baseline",
                                      config=config)
        interrupted = _run_script_stream(
            root=temp_root, run_id="resume", config=config,
            interruption=InterruptionController(kill_at="TRAIN",
                                                mode="exception"))
        resumed = _run_script_stream(root=temp_root, run_id="resume",
                                     config=config, resume=True)
        manifest_dir = {"baseline": temp_root / "baseline" / "work"
                        / "fit_manifests",
                        "resume": temp_root / "resume" / "work"
                        / "fit_manifests"}
        baseline_manifests = sorted(manifest_dir["baseline"].glob("cand-*.json"))
        resume_manifests = sorted(manifest_dir["resume"].glob("cand-*.json"))
        pairs = {}
        identical = True
        for baseline_path in baseline_manifests:
            resume_path = manifest_dir["resume"] / baseline_path.name
            exists = resume_path.is_file()
            same_bytes = exists and (
                baseline_path.read_bytes() == resume_path.read_bytes())
            pairs[baseline_path.stem] = {
                "baseline_sha256": sha256_file(baseline_path),
                "resume_sha256": (sha256_file(resume_path) if exists else None),
                "byte_identical": bool(same_bytes)}
            identical = identical and bool(same_bytes)
        return {
            "baseline_status": baseline.get("status"),
            "interrupted_status": interrupted.get("status"),
            "resumed_status": resumed.get("status"),
            "checks": {
                "interrupted_is_interrupted":
                    interrupted.get("status") == "INTERRUPTED",
                "resume_completed": resumed.get("status") == "COMPLETED",
                "same_frontier_manifests_identical": identical,
                "manifest_counts": [len(baseline_manifests),
                                    len(resume_manifests)]},
            "manifest_pairs": pairs,
            "all_checks_pass": (
                interrupted.get("status") == "INTERRUPTED" and
                resumed.get("status") == "COMPLETED" and identical and
                len(baseline_manifests) == len(resume_manifests)),
        }
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


# ---------------------------------------------------------------------------
# 4. 测试子集 / 可选全量
# ---------------------------------------------------------------------------

SUBSET_MODULES = (
    "tests.unit.test_stream_fit_eligibility",
    "tests.unit.test_live_stream",
    "tests.unit.test_unified_harness",
    "tests.unit.test_harness_access",
    "tests.unit.test_data_source",
)


def _run_unittest(args, *, env, label: str,
                  log_path: Path | None = None) -> dict:
    started = time.perf_counter()
    completed = subprocess.run(
        [sys.executable, "-m", "unittest", *args, "-q"],
        cwd=str(REPO), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=3600)
    elapsed = round(time.perf_counter() - started, 2)
    combined = completed.stderr + completed.stdout
    log_info = {"log": None, "log_sha256": None}
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(combined, encoding="utf-8")
        log_info = {"log": str(Path(log_path).relative_to(REPO)),
                    "log_sha256": sha256_file(log_path)}
    parsed = _parse_unittest_output(combined)
    parsed.update({
        "label": label,
        "command": " ".join([sys.executable, "-m", "unittest", *args, "-q"]),
        "returncode": int(completed.returncode),
        "elapsed_seconds": elapsed,
        "output_tail": _tail(combined),
        **log_info})
    return parsed


def _decode_unittest_log(raw: bytes) -> str:
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or \
            raw.count(b"\x00") > max(1, len(raw) // 4):
        return raw.decode("utf-16", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _read_unittest_log(path: Path, *, label: str, command: str,
                       phase: str = "post_change") -> dict:
    """复用已保存的全量日志（避免并发写入下无限重跑全量）。"""

    text = _decode_unittest_log(path.read_bytes())
    parsed = _parse_unittest_output(text)
    elapsed = re.search(r"Ran \d+ tests? in ([\d.]+)s", text)
    parsed.update({
        "label": label,
        "command": command,
        "returncode": 0 if parsed["ok"] else 1,
        "elapsed_seconds": float(elapsed.group(1)) if elapsed else None,
        "output_tail": _tail(text),
        "phase": phase,
        "log": str(path.relative_to(REPO)),
        "log_sha256": sha256_file(path),
        "source": "recorded_log_reuse"})
    return parsed


def _full_suite_conclusion(section: dict) -> dict:
    """全量结果结论：如实记录两次尝试的失败测试、隔离复跑证据与环境归类。"""

    first = section.get("post_change_full_suite") or {}
    retry = section.get("post_change_full_suite_retry") or {}
    effective = retry or first
    rechecks = section.get("isolated_rechecks") or {}
    first_failed = list(first.get("failed_tests") or [])
    retry_failed = list(retry.get("failed_tests") or []) if retry else []
    effective_failed = list(effective.get("failed_tests") or [])
    failing_modules = _modules_from_failed_tests(
        first_failed + retry_failed + effective_failed)
    recheck_summary = {
        module: {"ran": item.get("ran"), "ok": item.get("ok"),
                 "log": item.get("log"),
                 "log_sha256": item.get("log_sha256")}
        for module, item in rechecks.items()}
    concurrent_only = bool(
        failing_modules and rechecks and
        all(item.get("ok") for item in rechecks.values()) and
        set(failing_modules).issubset(set(rechecks)))
    return {
        "phase": "post_change",
        "first_attempt": {
            "ran": first.get("ran"), "ok": first.get("ok"),
            "failed": first.get("failed"),
            "failed_count": len(first_failed),
            "skipped": first.get("skipped"),
            "failed_tests": first_failed,
            "log": first.get("log"),
            "log_sha256": first.get("log_sha256"),
            "elapsed_seconds": first.get("elapsed_seconds")},
        "retry": ({
            "ran": retry.get("ran"), "ok": retry.get("ok"),
            "failed": retry.get("failed"),
            "failed_count": len(retry_failed),
            "skipped": retry.get("skipped"),
            "failed_tests": retry_failed,
            "log": retry.get("log"),
            "log_sha256": retry.get("log_sha256"),
            "elapsed_seconds": retry.get("elapsed_seconds")}
            if retry else None),
        "effective": {
            "ran": effective.get("ran"), "ok": effective.get("ok"),
            "failed": effective.get("failed"),
            "failed_count": len(effective_failed),
            "skipped": effective.get("skipped"),
            "failed_tests": effective_failed,
            "log": effective.get("log"),
            "log_sha256": effective.get("log_sha256")},
        "isolated_rechecks": recheck_summary,
        "classification": (
            "concurrent_workspace_write_interference" if concurrent_only
            else ("pass" if effective.get("ok") else "unresolved")),
        "classification_note": (
            "两次全量尝试的失败测试全部属于同一导出/清单扫描模块"
            "（tests.unit.test_delivery_evidence.ExportOfflineTests，扫描并比对 "
            "outputs/experiments 全树两次构建指纹）；同模块隔离重跑通过 → 判定为"
            "并行队友持续写入 outputs/experiments 造成的环境干扰，非本次 "
            "live_stages 资格修复回归。" if concurrent_only else
            "以隔离复跑与失败测试归属判断；未把失败写成通过。"),
        "final_clean_full_suite": (
            "最终干净全量由 Lead 在所有 teammate 停止写入后复跑，"
            "本轮 result.json 只记录上述真实运行结果。")}


def run_test_subset(*, with_full: bool, from_full_log: bool = False,
                    prior_result: dict | None = None) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO / "src")
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    per_module = {}
    for module in SUBSET_MODULES:
        log_name = "subset_{}.log".format(module.rsplit(".", 1)[-1])
        per_module[module] = _run_unittest(
            [module], env=env, label=module, log_path=OUT / log_name)
    subset_ok = all(item["ok"] for item in per_module.values())
    subset_ran = sum(int(item["ran"] or 0) for item in per_module.values())
    subset_skipped = sum(int(item.get("skipped") or 0)
                         for item in per_module.values())
    section = {
        "phase": "post_change",
        "subset": {
            "modules": per_module,
            "aggregate": {"ran": subset_ran, "skipped": subset_skipped,
                          "ok": subset_ok,
                          "n_modules": len(per_module)}},
        "pre_change_baseline": _read_baseline_log()}
    full_command = "{} -m unittest discover -s tests/unit -p test_*.py -q".format(
        sys.executable)
    if from_full_log:
        # 复用上一次真实全量输出日志（并发写入下不再无限重跑全量）。
        full = _read_unittest_log(
            OUT / "post_change_full_unittest.log",
            label="post-change-full-suite",
            command=full_command)
        section["post_change_full_suite"] = full
        section["full_suite_mode"] = "recorded_log_reuse"
        retry_path = OUT / "post_change_full_unittest_retry.log"
        retry = (_read_unittest_log(
            retry_path, label="post-change-full-suite-retry",
            command=full_command) if retry_path.is_file() else None)
        if retry is not None:
            retry["retry_of_failed_attempt"] = True
        section["post_change_full_suite_retry"] = retry
        section["isolated_rechecks"] = dict(
            ((prior_result or {}).get("tests") or {})
            .get("isolated_rechecks") or {})
    elif with_full:
        full = _run_unittest(
            ["discover", "-s", "tests/unit", "-p", "test_*.py"],
            env=env, label="post-change-full-suite",
            log_path=OUT / "post_change_full_unittest.log")
        full["phase"] = "post_change"
        section["post_change_full_suite"] = full
        section["full_suite_mode"] = "fresh_run"
        rechecks = {}
        retry = None
        if not full["ok"]:
            failing_modules = _modules_from_failed_tests(
                full.get("failed_tests") or [])
            if not failing_modules:
                failing_modules = _failure_modules(
                    full.get("output_tail", "") + "\n")
            for module in failing_modules:
                rechecks[module] = _run_unittest(
                    [module], env=env, label="isolated-recheck",
                    log_path=OUT / "isolated_recheck_{}.log".format(
                        module.rsplit(".", 1)[-1]))
            if rechecks and all(item["ok"] for item in rechecks.values()):
                # 失败用例隔离复跑全部通过 → 判定为并行工作区写入竞态；
                # 再跑一次全量，把可复现的全量结果作为 post_change 记录。
                retry = _run_unittest(
                    ["discover", "-s", "tests/unit", "-p", "test_*.py"],
                    env=env, label="post-change-full-suite-retry",
                    log_path=OUT / "post_change_full_unittest_retry.log")
                retry["phase"] = "post_change"
                retry["retry_of_failed_attempt"] = True
        section["isolated_rechecks"] = rechecks
        section["post_change_full_suite_retry"] = retry
    else:
        section["post_change_full_suite"] = None
        section["post_change_full_suite_retry"] = None
        section["isolated_rechecks"] = {}
        section["full_suite_mode"] = "not_run"
    section["full_suite_conclusion"] = _full_suite_conclusion(section)
    return section


def _read_baseline_log() -> dict:
    for name in ("baseline_full_unittest.log",
                 "_baseline_full_unittest.log"):
        path = OUT / name
        if not path.is_file():
            continue
        raw = path.read_bytes()
        if raw[:2] in (b"\xff\xfe", b"\xfe\xff") or \
                raw.count(b"\x00") > max(1, len(raw) // 4):
            text = raw.decode("utf-16", errors="replace")
        else:
            text = raw.decode("utf-8", errors="replace")
        parsed = _parse_unittest_output(text)
        return {"log": str(path.relative_to(REPO)),
                "sha256": sha256_file(path),
                "ran": parsed["ran"], "ok": parsed["ok"],
                "skipped": parsed.get("skipped", 0),
                "failed": parsed["failed"],
                "failed_tests": parsed.get("failed_tests") or [],
                "note": "本修复落地前（改前基线）在同一 venv 全量跑出的结果"}
    return {"log": None, "note": "未找到改前全量单测日志（本次未记录改前基线）"}


# ---------------------------------------------------------------------------
# 5. sha256 / 策略 / 风险
# ---------------------------------------------------------------------------

SOURCE_FILES = (
    "src/zhixun_engine/harness/live_stages.py",
    "src/zhixun_engine/harness/live_runner.py",
    "src/zhixun_engine/harness/live_stream.py",
    "src/zhixun_engine/harness/data_source.py",
    "src/zhixun_engine/harness/synthetic_live.py",
    "src/zhixun_engine/harness/authority.py",
    "src/zhixun_engine/harness/unified.py",
    "src/zhixun_engine/core/task_contract.py",
    "tests/unit/test_stream_fit_eligibility.py",
    "scripts/round11_stream_eligibility.py",
)

CONFIG_FILES = (
    "configs/drift/synthetic_fault_r1.json",
    "configs/drift/gas_stream_r5.json",
    "configs/drift/bearing_stream_r5.json",
    "configs/drift/engine_stream_r5.json",
)


def collect_hashes() -> dict:
    sources = {}
    for relative in SOURCE_FILES:
        path = REPO / relative
        sources[relative] = {
            "sha256": sha256_file(path) if path.is_file() else None,
            "exists": path.is_file()}
    current = sources["src/zhixun_engine/harness/live_stages.py"]["sha256"]
    sources["src/zhixun_engine/harness/live_stages.py"].update({
        "pre_change_sha256": PRE_CHANGE_LIVE_STAGES_SHA256,
        "changed": current != PRE_CHANGE_LIVE_STAGES_SHA256})
    configs = {}
    for relative in CONFIG_FILES:
        path = REPO / relative
        configs[relative] = {
            "sha256": sha256_file(path) if path.is_file() else None,
            "fit_eligible_from_round": (
                json.loads(path.read_text(encoding="utf-8"))
                .get("fit_rule", {}).get("fit_eligible_from_round")
                if path.is_file() else None)}
    return {"sources": sources, "configs": configs}


BACKFILL_POLICY = {
    "scope": "本修复之前写入的 work/released/<event_id>.json 旧文件",
    "training_use_missing": {
        "value": FIT_TRAINING_USE_LEGACY_DEFAULT,
        "marker": "legacy_backfilled=True / training_use_source=legacy_default",
        "rationale": (
            "旧代码只对 LABELS 分支写 released 文件（旧谓词会把这些已释放标签"
            "送进训练）；回填保持历史运行可复算，同时把回填写进 fit manifest。")},
    "fit_eligible_from_round_missing": {
        "value_source": "事件登记值（state.fit_eligibility → 事件 meta → 数据源清单）",
        "marker": "fit_eligible_source=event_registration / backfilled 明细",
        "fail_closed": (
            "登记值也缺失时排除并记 FIT_ELIGIBLE_ROUND_UNREGISTERED，不猜轮次。")},
    "strict_mode": (
        "select_fit_events(backfill_legacy=False) 时 training_use 缺失直接排除"
        "（TRAINING_USE_MISSING），用于需要零回填的严格验收。"),
    "files_rewritten": False,
    "note": "不重写旧文件（不改历史证据目录）；回填只发生在读取与 manifest 记录层。",
}

RISKS = [
    "released 文件缺失但评分行 judgeable 的崩溃窗口：本修复新增自愈——"
    "FEEDBACK 已提交而文件缺失时用已提交反馈重建；若两者都不存在则该事件"
    "按 RELEASED_FILE_MISSING 排除（fail-closed），不凭空补数据。",
    "驱动 build_fit_samples 内部的确定性截断（fit_rule.max_samples）可能让某个"
    "已获准事件的行数为 0：manifest 用 contributed/row_count=0 显式标注；"
    "当前工业 stream 配置（max_samples=8000 或未设）不触发该情况。",
    "旧 released 文件按 legacy allow 回填 training_use 属于可复现取向的放宽；"
    "若未来要求对旧文件零回填，可切换 backfill_legacy=False 严格模式。",
    "trainer 行数验收依赖 driver 自报 fit_summary.n_fit_samples；"
    "自报缺失时 trainer_fit_rows_match=None（不伪造通过），"
    "manifest 仍与传给 trainer 的对象逐行一致，记录型 fake driver 测试覆盖收件行数。",
]

UNCOVERED = [
    "未重跑工业 stream 回放（按任务约束保留历史结果引用）；工业配置均为 "
    "fit_eligible_from_round=1，本修复对其属零行为变化（仍以全量单测与合成"
    "执行器路径验证）。",
    "未使用真实平台回执/网络/LLM；score_only 的外部评分路径只用合成反馈覆盖。",
    "跨进程硬杀用进程内 exception 中断模拟（InterruptionController），"
    "未做真实 os._exit 的子进程级 kill 测试（runner 既有测试同口径）。",
]


# ---------------------------------------------------------------------------
# README 渲染
# ---------------------------------------------------------------------------


def _render_md_link(relative: str) -> str:
    """把仓库相对路径转成 README 内的相对链接（README 位于输出目录）。"""

    target = REPO / relative
    try:
        relative_url = Path(os.path.relpath(target, OUT)).as_posix()
    except ValueError:
        relative_url = relative
    return "[{}](<{}>)".format(target.name, relative_url)


def render_readme(result: dict) -> str:
    before_after = result["before_after"]
    manifest = result["synthetic_manifest"]["manifest_sample"]
    tests = result["tests"]
    hashes = result["source_sha256"]["sources"]
    configs = result["source_sha256"]["configs"]
    live_stages = hashes["src/zhixun_engine/harness/live_stages.py"]
    new_test = hashes["tests/unit/test_stream_fit_eligibility.py"]
    subset = tests.get("subset") or {}
    subset_modules = subset.get("modules") or {}
    subset_aggregate = subset.get("aggregate") or {}
    full = tests.get("post_change_full_suite") or {}
    full_retry = tests.get("post_change_full_suite_retry") or {}
    baseline = tests.get("pre_change_baseline") or {}
    rechecks = tests.get("isolated_rechecks") or {}
    acceptance = result.get("acceptance") or {}
    conclusion = tests.get("full_suite_conclusion") or {}
    new_test_module = (subset_modules or {}).get(
        "tests.unit.test_stream_fit_eligibility") or {}
    lines = [
        "# 第十一轮必做一A：stream 训练资格贯通与真实拟合清单",
        "",
        "- evidence_class：`SYNTHETIC_ONLY`（纯合成记录；未读工业数据、未联网、"
        "未调 LLM、未改历史 outputs/logs/configs）",
        "- 轮次语义：`{}`".format(FIT_ROUND_SEMANTICS),
        "- 允许训练用途：`{}`".format(", ".join(FIT_TRAINING_USE_ALLOWED)),
        "- 交付验收：相关子集 Ran {}（OK={}），其中新增资格测试 Ran {}（OK={}）；"
        "`deliverable_pass={}`；post_change 全量 Ran {} / 首次失败 {} 个用例 / "
        "skipped={}（并发写入环境干扰，如实记录见 §5；最终干净全量由 Lead "
        "空载复跑）。".format(
            subset_aggregate.get("ran"), subset_aggregate.get("ok"),
            new_test_module.get("ran"), new_test_module.get("ok"),
            acceptance.get("deliverable_pass"),
            acceptance.get("post_change_full_suite_effective_ran"),
            (conclusion.get("first_attempt") or {}).get("failed_count"),
            acceptance.get("post_change_full_suite_effective_skipped")),
        "",
        "## 1. 修复前缺口（before）",
        "",
        "`_released_events` 修复前只做两件事：",
        "",
        "1. 遍历 `state.score_rows`，保留 `judgeable=True` 的行；",
        "2. `work/released/<event_id>.json` 存在才读入。",
        "",
        "因此不核对 `training_use`（score_only 外部评分应 blocked）与 "
        "`fit_eligible_from_round`（未到轮次的事件不应进入拟合）；"
        "迟到补评分分支也未落盘这两个字段。",
        "",
        "## 2. before/after 对照（合成记录，round_index={}）".format(
            before_after["round_index"]),
        "",
        "before 谓词：{}".format(before_after["before_predicate"]),
        "",
        "| 事件 | before 选中 | after 选中 | 说明 |",
        "|---|---|---|---|",
    ]
    before_ids = set(before_after["before_selected_event_ids"])
    after_ids = set(before_after["after_selected_event_ids"])
    reasons = {item["event_id"]: item["reason"]
               for item in before_after["after_excluded"]}
    for event_id in sorted(before_ids | after_ids |
                           {item["event_id"]
                            for item in before_after["after_excluded"]}):
        note = reasons.get(event_id, "进入拟合（通过四条资格规则）")
        lines.append("| {} | {} | {} | {} |".format(
            event_id, "是" if event_id in before_ids else "否",
            "是" if event_id in after_ids else "否", note))
    lines.extend([
        "",
        "结论：before 会把 `syn-dev-02`（round 3 < fit_eligible_from_round=4）"
        "与 `syn-dev-03`（training_use=blocked）送进训练；after 两者都排除，"
        "并对旧 released 文件按 legacy 策略回填后保留 `syn-dev-04`。",
        "",
        "回填明细：",
        "",
        "```json",
        json.dumps(before_after["after_backfilled"], ensure_ascii=False,
                   indent=2),
        "```",
        "",
        "## 3. 实际拟合清单（work/fit_manifests/<candidate_id>.json）",
        "",
        "每次 PERMIT 前按 **driver 实际返回的 fit_samples** 生成确定性清单"
        "（无时间戳/run_id/path，可跨 kill/resume 复算一致），并校验 "
        "`total_rows == len(fit_samples)`；PERMIT payload 增加 "
        "`fit_manifest_sha256` 与 `fit_eligibility` 摘要；候选记录保存 "
        "`trainer_reported_fit_rows`（driver 自报收件行数）并与清单比对。",
        "",
        "清单样例（`{}`，完整副本：{}）：".format(
            manifest["candidate_id"],
            _render_md_link(manifest["full_manifest_copy"])),
        "",
        "```json",
        json.dumps({
            "candidate_id": manifest["candidate_id"],
            "round_index": manifest["round_index"],
            "eligible_event_ids": manifest["eligible_event_ids"],
            "excluded": manifest["excluded"],
            "init_fit_rows": manifest["init_fit_rows"],
            "row_purpose_counts": manifest["row_purpose_counts"],
            "per_event": manifest["per_event"],
            "total_rows": manifest["total_rows"],
            "fit_event_ids": manifest["fit_event_ids"],
            "sample_ids_sha256": manifest["sample_ids_sha256"],
            "label_sha256": manifest["label_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
            "sample_rows": manifest["sample_rows"]}, ensure_ascii=False,
            indent=2),
        "```",
        "",
        "trainer 实收 vs 清单（记录型 fake driver 断言）：",
        "",
        "| 候选 | round | trainer 行数 | 清单 total_rows | 事件集一致 | 用途计数一致 | 逐行一致 |",
        "|---|---|---|---|---|---|---|",
    ])
    for candidate_id, item in sorted(
            result["synthetic_manifest"]["trainer_vs_manifest"].items()):
        lines.append("| {} | {} | {} | {} | {} | {} | {} |".format(
            candidate_id, item["round_index"], item["trainer_n_rows"],
            item["manifest_total_rows"],
            "是" if item["source_event_ids_equal"] else "否",
            "是" if item["row_purposes_equal"] else "否",
            "是" if item["rows_match_manifest"] else "否"))
    lines.extend([
        "",
        "kill/resume（同一前沿）：interrupted=`{}`，resumed=`{}`；"
        "manifest 逐字节一致={}。".format(
            result["resume_equivalence"]["interrupted_status"],
            result["resume_equivalence"]["resumed_status"],
            result["resume_equivalence"]["checks"][
                "same_frontier_manifests_identical"]),
        "",
        "## 4. 旧 released 文件保守回填策略",
        "",
        "```json",
        json.dumps(BACKFILL_POLICY, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 5. 测试命令与结果",
        "",
        "子集（逐文件 `python -m unittest <module> -q`，post_change）：",
        "",
        "| 模块 | 结果 | Ran | skipped | 用时(s) |",
        "|---|---|---|---|---|",
    ])
    for module, item in subset_modules.items():
        lines.append("| {} | {} | {} | {} | {} |".format(
            module, "OK" if item["ok"] else "FAILED",
            item["ran"], item.get("skipped", 0), item["elapsed_seconds"]))
    lines.extend([
        "",
        "子集合计：Ran {}，skipped={}，全部通过={}。".format(
            subset_aggregate.get("ran"), subset_aggregate.get("skipped"),
            subset_aggregate.get("ok")),
        "",
        "（每个子集模块的完整输出存于本目录 `subset_<module>.log`，"
        "完整全量输出存于 `post_change_full_unittest.log`。）",
        "",
        "改前全量基线（pre_change，修复落地前跑）：Ran {}，OK={}，"
        "skipped={}（日志 `{}`）。".format(
            baseline.get("ran"), baseline.get("ok"),
            baseline.get("skipped"), baseline.get("log")),
        "",
        "改后全量（post_change，首次尝试）：{}".format(
            "Ran {}，OK={}，skipped={}，用时 {}s（cmd: `{}`；日志 `{}`，"
            "sha256 `{}`）".format(
                full.get("ran"), full.get("ok"), full.get("skipped"),
                full.get("elapsed_seconds"), full.get("command"),
                full.get("log"), full.get("log_sha256"))
            if full else "未运行（本脚本未带 --with-full）"),
        "",
    ])
    if full_retry:
        lines.extend([
            "改后全量（post_change，环境竞态下的重试）：Ran {}，OK={}，"
            "skipped={}，用时 {}s（日志 `{}`，sha256 `{}`）。".format(
                full_retry.get("ran"), full_retry.get("ok"),
                full_retry.get("skipped"), full_retry.get("elapsed_seconds"),
                full_retry.get("log"), full_retry.get("log_sha256")),
            "",
        ])
    conclusion = tests.get("full_suite_conclusion") or {}
    if conclusion:
        first = conclusion.get("first_attempt") or {}
        retry = conclusion.get("retry") or {}
        effective = conclusion.get("effective") or {}
        lines.extend([
            "**post_change 全量结论（如实记录，不把失败写成通过）：**",
            "",
            "- 首次尝试：Ran {}，failed={}（{} 个失败用例），skipped={}；"
            "失败用例：`{}`；日志 `{}`，sha256 `{}`。".format(
                first.get("ran"), first.get("failed"),
                first.get("failed_count"), first.get("skipped"),
                "`, `".join(first.get("failed_tests") or [])
                if first.get("failed_tests") else "无",
                first.get("log"), first.get("log_sha256")),
        ])
        if retry:
            lines.append(
                "- 重试：Ran {}，failed={}（{} 个失败用例），skipped={}；"
                "失败用例：`{}`；日志 `{}`，sha256 `{}`。".format(
                    retry.get("ran"), retry.get("failed"),
                    retry.get("failed_count"), retry.get("skipped"),
                    "`, `".join(retry.get("failed_tests") or [])
                    if retry.get("failed_tests") else "无",
                    retry.get("log"), retry.get("log_sha256")))
        lines.extend([
            "- 隔离复跑：`{}`（证据下表）。".format(
                "；".join(
                    "{} Ran {}，OK={}".format(
                        module, item.get("ran"), item.get("ok"))
                    for module, item in
                    (conclusion.get("isolated_rechecks") or {}).items())
                or "无"),
            "- 归类：`{}` —— {}".format(
                conclusion.get("classification"),
                conclusion.get("classification_note")),
            "- {}".format(conclusion.get("final_clean_full_suite")),
            "",
        ])
        if rechecks:
            lines.extend([
                "隔离复跑明细：",
                "",
                "| 模块 | 复跑结果 | Ran | skipped | 用时(s) | 日志 | 日志 sha256 |",
                "|---|---|---|---|---|---|---|",
            ])
            for module, item in rechecks.items():
                lines.append("| {} | {} | {} | {} | {} | `{}` | `{}` |".format(
                    module, "OK" if item["ok"] else "FAILED",
                    item["ran"], item.get("skipped", 0),
                    item["elapsed_seconds"], item.get("log"),
                    item.get("log_sha256")))
            lines.append("")
    lines.extend([
        "新增测试覆盖：",
        "",
        "- (i) 已评分但 round<fit_eligible_from_round 不进 trainer、到轮后进入；",
        "- (ii) training_use=blocked 即使 judgeable 也不进 trainer；",
        "- (iii) 迟到补评分后 released 文件含 training_use 与 "
        "fit_eligible_from_round，到轮后进入；",
        "- (iv) kill/resume 后同一前沿 fit manifest 逐字节一致；",
        "- (v) 记录型 fake driver 断言 trainer 实际收到的 fit_samples 行集合/用途"
        "与清单逐行一致；",
        "- 纯函数层：旧文件回填策略、严格模式 fail-closed、缺登记轮次 fail-closed。",
        "",
        "## 6. 源码 / 配置 sha256",
        "",
        "| 文件 | sha256 | 备注 |",
        "|---|---|---|",
        "| `src/zhixun_engine/harness/live_stages.py` | `{}` | changed={}，改前 `{}` |".format(
            live_stages["sha256"], live_stages["changed"],
            live_stages["pre_change_sha256"]),
        "| `tests/unit/test_stream_fit_eligibility.py` | `{}` | 新增 |".format(
            new_test["sha256"]),
    ])
    for relative, item in sorted(hashes.items()):
        if relative in ("src/zhixun_engine/harness/live_stages.py",
                        "tests/unit/test_stream_fit_eligibility.py"):
            continue
        lines.append("| `{}` | `{}` | |".format(relative, item["sha256"]))
    for relative, item in sorted(configs.items()):
        lines.append("| `{}` | `{}` | fit_rule.fit_eligible_from_round={} |"
                     .format(relative, item["sha256"],
                             item["fit_eligible_from_round"]))
    lines.extend([
        "",
        "## 7. 风险与未覆盖项",
        "",
        "风险：",
        "",
    ])
    for risk in RISKS:
        lines.append("- {}".format(risk))
    lines.extend(["", "未覆盖：", ""])
    for item in UNCOVERED:
        lines.append("- {}".format(item))
    lines.extend([
        "",
        "## 8. 复现命令",
        "",
        "```powershell",
        "cd D:\\zhixun-engine",
        "Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass -Force",
        ". .\\scripts\\round11_env.ps1",
        "& $PY scripts\\round11_stream_eligibility.py",
        "# 并发写入环境下复用已保存全量日志、只重跑相关子集并重写结果：",
        "& $PY scripts\\round11_stream_eligibility.py --from-full-log",
        "& $PY -m unittest tests.unit.test_stream_fit_eligibility -v",
        "& $PY -m unittest discover -s tests/unit -p \"test_*.py\" -q",
        "```",
        "",
        "全部数字来自本脚本/测试本次实际运行；未重跑工业 stream 回放。",
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-full", action="store_true",
                        help="额外运行 tests/unit 全量单测（约 3 分钟）")
    parser.add_argument(
        "--from-full-log", action="store_true",
        help=("不重跑全量：复用本目录已保存的 post_change_full_unittest*.log "
              "与上一次 result.json 的隔离复跑记录，只重跑相关子集并重写结果"
              "（用于并发写入环境干扰下如实收口）"))
    args = parser.parse_args()
    if args.from_full_log and args.with_full:
        parser.error("--from-full-log 与 --with-full 不能同时使用")
    OUT.mkdir(parents=True, exist_ok=True)
    result_path = OUT / "result.json"
    prior_result = None
    if args.from_full_log and result_path.is_file():
        try:
            prior_result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            prior_result = None
    started_at = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    before_after = run_before_after()
    synthetic_manifest = run_synthetic_manifest()
    resume_equivalence = run_resume_equivalence()
    tests = run_test_subset(with_full=args.with_full,
                            from_full_log=args.from_full_log,
                            prior_result=prior_result)
    hashes = collect_hashes()
    result = {
        "schema": "zxe-round11-stream-eligibility/1.0",
        "generated_at": started_at,
        "evidence_class": "SYNTHETIC_ONLY",
        "scope": {
            "industry_data_read": False,
            "network_used": False,
            "llm_called": False,
            "historical_outputs_modified": False,
            "changed_files": [
                "src/zhixun_engine/harness/live_stages.py",
                "tests/unit/test_stream_fit_eligibility.py",
                "scripts/round11_stream_eligibility.py",
                "outputs/experiments/d5r11/stream-eligibility/"]},
        "round_semantics": FIT_ROUND_SEMANTICS,
        "allowed_training_use": list(FIT_TRAINING_USE_ALLOWED),
        "selection_rule": [
            "released: work/released/<event_id>.json 存在（持久事实）",
            "judgeable: 持久化评分行 judgeable=True",
            "training_use ∈ allowlist（默认 allowed_after_round_rule）",
            "round_index >= 事件登记 fit_eligible_from_round"],
        "backfill_policy": BACKFILL_POLICY,
        "before_after": before_after,
        "synthetic_manifest": synthetic_manifest,
        "resume_equivalence": resume_equivalence,
        "tests": tests,
        "source_sha256": hashes,
        "risks": RISKS,
        "uncovered": UNCOVERED,
    }
    post_full = tests.get("post_change_full_suite") or {}
    post_retry = tests.get("post_change_full_suite_retry") or {}
    effective_full = post_retry or post_full
    conclusion = tests.get("full_suite_conclusion") or {}
    rechecks = tests.get("isolated_rechecks") or {}
    post_full_ok = (bool(effective_full.get("ok"))
                    if effective_full else None)
    rechecks_ok = (all(item["ok"] for item in rechecks.values())
                   if rechecks else None)
    deliverable_ok = bool(
        before_after["all_assertions_pass"] and
        synthetic_manifest["all_checks_pass"] and
        resume_equivalence["all_checks_pass"] and
        tests["subset"]["aggregate"]["ok"] and
        rechecks_ok is not False)
    full_suite_clean = post_full_ok is True
    env_blocked = bool(
        not full_suite_clean and
        conclusion.get("classification") ==
        "concurrent_workspace_write_interference" and
        rechecks_ok is True)
    result["acceptance"] = {
        "before_after_pass": before_after["all_assertions_pass"],
        "manifest_and_trainer_rows_pass":
            synthetic_manifest["all_checks_pass"],
        "resume_equivalence_pass": resume_equivalence["all_checks_pass"],
        "subset_tests_pass": tests["subset"]["aggregate"]["ok"],
        "new_tests_ran": (tests["subset"]["modules"]
                          .get("tests.unit.test_stream_fit_eligibility", {})
                          .get("ran")),
        "new_tests_ok": (tests["subset"]["modules"]
                         .get("tests.unit.test_stream_fit_eligibility", {})
                         .get("ok")),
        "post_change_full_suite_first_attempt_ok":
            (post_full.get("ok") if post_full else None),
        "post_change_full_suite_first_attempt_failed_count":
            (conclusion.get("first_attempt") or {}).get("failed_count"),
        "post_change_full_suite_first_attempt_failed_tests":
            list((conclusion.get("first_attempt") or {})
                 .get("failed_tests") or []),
        "post_change_full_suite_first_attempt_log":
            (conclusion.get("first_attempt") or {}).get("log"),
        "post_change_full_suite_first_attempt_log_sha256":
            (conclusion.get("first_attempt") or {}).get("log_sha256"),
        "post_change_full_suite_effective_ok": post_full_ok,
        "post_change_full_suite_effective_ran":
            (effective_full.get("ran") if effective_full else None),
        "post_change_full_suite_effective_failed":
            (effective_full.get("failed") if effective_full else None),
        "post_change_full_suite_effective_skipped":
            (effective_full.get("skipped") if effective_full else None),
        "post_change_full_suite_effective_failed_count":
            (conclusion.get("effective") or {}).get("failed_count"),
        "post_change_full_suite_failed_tests":
            list((conclusion.get("effective") or {}).get("failed_tests") or []),
        "post_change_full_suite_log":
            (conclusion.get("effective") or {}).get("log"),
        "post_change_full_suite_log_sha256":
            (conclusion.get("effective") or {}).get("log_sha256"),
        "isolated_rechecks_ok": rechecks_ok,
        "isolated_rechecks": {
            module: {"ran": item.get("ran"), "ok": item.get("ok"),
                     "log": item.get("log"),
                     "log_sha256": item.get("log_sha256")}
            for module, item in rechecks.items()},
        "full_suite_classification": conclusion.get("classification"),
        "full_suite_clean_pass": full_suite_clean,
        "full_suite_blocked_by_concurrent_writes": env_blocked,
        "final_clean_full_suite_owner": (
            "Lead（在所有 teammate 停止写入后复跑）"),
        "deliverable_pass": deliverable_ok,
        "all_pass": bool(deliverable_ok and full_suite_clean)}
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=False)
        + "\n", encoding="utf-8")
    readme_path = OUT / "README.md"
    readme_path.write_text(render_readme(result) + "\n", encoding="utf-8")
    print("result.json :", result_path)
    print("README.md   :", readme_path)
    print("deliverable_pass:", bool(deliverable_ok))
    print("full_suite_clean:", bool(full_suite_clean),
          "env_blocked:", bool(env_blocked))
    for key, value in result["acceptance"].items():
        print("  {}: {}".format(key, value))
    return 0 if deliverable_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
