"""Minimal verification for the T5 delivery-evidence deliverables.

Checks (no network, no A-package raw data):

* offline export: 17 verified records referenced, pending manifest structure,
  stable fingerprints, sanitization, run -> experiment -> evidence chain;
* dependency lock: both environment sections parse and match the real
  interpreters (PASS), with the locked NumPy versions pinned;
* delivery index / requirements trace: referenced repository paths exist
  (planned ``待整合`` cells are excluded), table columns and coverage;
* Windows resource measurement artifacts: profile checks pass and the real
  profile reproduces the accepted D0-1 metrics.

Run from the repository root::

    ./.venv/Scripts/python.exe -m unittest tests.unit.test_delivery_evidence -q
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_dependencies import ENVS, LOCK_SCHEMA, parse_lock, verify  # noqa: E402
from zhixun_engine.adapters.experiment import export_offline  # noqa: E402

DOCS = ("docs/delivery-index.md", "docs/requirements-trace.md",
        "docs/round2-changelog.md")
PATH_RE = re.compile(r"`((?:outputs|docs|configs|scripts|src|tests)/[^`\s]+)`")
ROOT_FILE_RE = re.compile(r"`((?:requirements\.lock\.txt|README\.md|AGENTS\.md))`")
SKIP_MARKERS = ("待整合", "待核实", "待官方", "预期", "未做", "尚未做", "规划",
                "待补", "待填", "待解锁", "待补全")
REQUIRED_COLUMNS = ("来源", "需要实现并验证的能力", "工程入口", "可复现测试",
                    "证据路径", "当前状态", "证据类别")
EVIDENCE_CLASSES = {"A_SIMULATED", "SYNTHETIC_ONLY", "MOCK_PLATFORM", "PLATFORM"}
KIND_WORDS = {"A_SIMULATED", "SYNTHETIC_ONLY", "MOCK_PLATFORM", "PLATFORM", "待平台",
              "待官方", "无平台证据", "待整合"}


def read_text(relative: str) -> str:
    return (REPO_ROOT / relative).read_text(encoding="utf-8")


class ExportOfflineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out_dir = Path(cls.tmp.name) / "export"
        cls.summary = export_offline.write_exports(cls.out_dir)
        cls.synced = json.loads(
            (cls.out_dir / "synced-reference.json").read_text(encoding="utf-8"))
        cls.pending = json.loads(
            (cls.out_dir / "pending-sync.json").read_text(encoding="utf-8"))
        cls.checks = json.loads(
            (cls.out_dir / "checks.json").read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_17_verified_records_referenced_not_resubmitted(self):
        self.assertEqual(self.synced["cloud_record_count"], 17)
        self.assertEqual(self.pending["source_mapping"]["sha256"],
                         self.synced["source"]["mapping"]["sha256"])
        self.assertEqual(len(self.synced["native_sdk_logs"]), 17)
        for record in self.synced["records"]:
            self.assertEqual(record["sync_status"], "ALREADY_SUBMITTED_AND_VERIFIED")
            self.assertEqual(record["action"], "reference_only_do_not_resubmit")
            self.assertEqual(record["evidence_class"], "PLATFORM")
            self.assertEqual(record["metrics_scope"], "A_SIMULATED")
            self.assertTrue(record["cloud_run_id"])
            self.assertTrue(record["url"].startswith("https://swanlab.cn/@"))
            chain = record["chain"]
            for key in ("local_run", "original_native_sdk_log", "backfill_sdk_log",
                        "cloud_mapping", "allowlisted_exports"):
                self.assertIn(key, chain)
            self.assertRegex(chain["original_native_sdk_log"]["sha256"], r"^[0-9a-f]{64}$")

    def test_pending_manifest_structure_and_determinism(self):
        self.assertFalse(self.pending["cloud_write_performed"])
        self.assertTrue(self.checks["pending_fingerprints_stable"])
        self.assertTrue(self.checks["pending_mapping_unique"])
        self.assertEqual(set(self.pending["runs"]), {
            record["run"]["experiment_id"] for record in self.pending["records"]
        })
        required = {"run", "experiment", "evidence", "has_experiment_json",
                    "has_swanlab_mapping", "sync_status", "sync_target", "fingerprint",
                    "record_sha256"}
        allowed_status = {"PENDING_OFFLINE_SYNC", "PENDING_OFFLINE_SYNC_INCOMPLETE_RECORD",
                          "PENDING_OFFLINE_SYNC_DERIVED_RECORD"}
        for record in self.pending["records"]:
            self.assertIn(record["sync_status"], allowed_status)
            self.assertTrue(required.issubset(record), record["run"]["experiment_id"])
            self.assertRegex(record["fingerprint"], r"^[0-9a-f]{64}$")
            for item in record["evidence"]:
                self.assertTrue(item["path"].startswith("outputs/"))
                self.assertTrue(item["sha256"] is not None or "hash_note" in item)
            self.assertEqual(record["sync_target"]["authorization"],
                             "not_granted_this_round: local_only")
            if record["sync_status"] == "PENDING_OFFLINE_SYNC_DERIVED_RECORD":
                self.assertIn("derived_record", record)
                self.assertEqual(set(record["derived_record"]["standard"]),
                                 set(export_offline.STANDARD_FIELDS))
        # re-building must produce identical fingerprints (stable mapping)
        rebuilt = export_offline.build_pending(
            {record["experiment_id"] for record in self.synced["records"]})
        self.assertEqual({key: item["fingerprint"] for key, item in rebuilt["runs"].items()},
                         {key: item["fingerprint"] for key, item in self.pending["runs"].items()})

    def test_derived_records_are_read_only_and_cover_new_families(self):
        derived = [record["derived_record"] for record in self.pending["records"]
                   if record.get("derived_record")]
        self.assertTrue(derived, "expected derived standard records for new run families")
        for record in derived:
            self.assertEqual(record["schema"], export_offline.DERIVED_SCHEMA)
            self.assertEqual(set(record["standard"]), set(export_offline.STANDARD_FIELDS))
            self.assertIn("不改变工程原件", record["derivation_note"])
            self.assertRegex(record["derived_sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(record["derived_from"], "derived_from must bind source files")
            for entry in record["derived_from"]:
                self.assertTrue(entry["path"].startswith("outputs/"))
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
            self.assertTrue(record["standard"]["evidence_paths"])
            self.assertTrue(record["standard"]["conclusion"])
            self.assertTrue(record["standard"]["experiment_id"])
            self.assertTrue(record["standard"]["run_id"])
            self.assertTrue(record["standard"]["task"])
            self.assertTrue(record["standard"]["stage"])
            self.assertIn(record["standard"]["evidence_class"],
                          {"A_SIMULATED", "SYNTHETIC_ONLY", "MOCK_PLATFORM", "PLATFORM"})
        coverage = self.pending["summary"]["derived_coverage"]
        expected = (("d1-mlp-e0e2", "d2-training", "d2-llm", "d2-unified",
                     "d2-gas-strategy") + export_offline.ROUND2_STAGES)
        for family in expected:
            family_dir = REPO_ROOT / "outputs/experiments" / family
            if family_dir.is_dir():
                self.assertIn(family, coverage, f"missing derived coverage for {family}")
        self.assertEqual(self.pending["summary"]["families_missing"],
                         [family for family in expected if family not in coverage])

    def test_round2_family_derived_records(self):
        derived = [record["derived_record"] for record in self.pending["records"]
                   if record.get("derived_record")]
        by_id = {record["standard"]["experiment_id"]: record["standard"]
                 for record in derived}

        def checks_of(experiment_id):
            standard = by_id.get(experiment_id)
            self.assertIsNotNone(standard, f"missing derived record {experiment_id}")
            return standard["threshold_records"]["checks"]

        round2_checks = {
            "d2-datasource-acceptance-20261112": 16,
            "gas-diagnosis-batch56-20261112T062743Z-08e2e49c": 31,
            "engine-window-20261112T063828Z-f7c0d602": 25,
            "bearing-trend-20261112T061036Z-b4ad2c53": 14,
            "d2-explain-20261112T070504Z-ea9df0e5": 35,
            "gas-replay-20261112T062958Z-9e3a0833": 17,
        }
        for experiment_id, expected_checks in round2_checks.items():
            run_dir = None
            for stage in export_offline.ROUND2_STAGES:
                candidate = REPO_ROOT / "outputs/experiments" / stage / experiment_id
                if candidate.is_dir():
                    run_dir = candidate
                    break
            if run_dir is None:
                continue
            checks = checks_of(experiment_id)
            self.assertEqual(checks["total"], expected_checks, experiment_id)
            self.assertEqual(checks["pass"], expected_checks, experiment_id)
        superseded = [record for record in derived
                      if (record["standard"].get("config_summary") or {}).get(
                          "is_superseded")]
        self.assertGreaterEqual(len(superseded), 6, "expected superseded run markers")
        for record in superseded:
            summary = record["standard"]["config_summary"]
            self.assertTrue(summary.get("superseded_by"))
            self.assertIn("取代", record["standard"]["conclusion"])
        datasource = by_id.get("d2-datasource-summary-20261112061720")
        if datasource:
            self.assertGreaterEqual(
                datasource["key_metrics"]["aggregate_checks_total"], 8)
        explain = by_id.get("d2-explain-20261112T070504Z-ea9df0e5")
        if explain:
            self.assertEqual(explain["key_metrics"]["real_llm_calls_performed"], False)
            self.assertEqual(explain["key_metrics"]["network_used"], False)
            self.assertGreaterEqual(explain["key_metrics"]["scenarios"], 4)

    def test_final_family_derived_records(self):
        derived = [record["derived_record"] for record in self.pending["records"]
                   if record.get("derived_record")]

        def find(predicate):
            return next((record for record in derived if predicate(record)), None)

        unified = find(lambda record: record["derivation_kind"] == "family_adapter:d2-unified")
        if (REPO_ROOT / "outputs/experiments/d2-unified/summary.json").is_file():
            self.assertIsNotNone(unified, "missing d2-unified family derived record")
            standard = unified["standard"]
            self.assertEqual(standard["stage"], "d2-unified")
            self.assertEqual(standard["key_metrics"]["n_runs"], 30)
            self.assertEqual(standard["threshold_records"]["aggregate_checks"]["total"], 16)
            self.assertEqual(
                standard["threshold_records"]["aggregate_checks"]["pass"], 16)
            self.assertEqual(len(standard["threshold_records"]["recovery"]), 6)
            self.assertTrue(all(
                item["status"] == "PASS"
                for item in standard["threshold_records"]["recovery"]))
            self.assertEqual(
                standard["threshold_records"]["adapter_status"].get("A"),
                "VERIFIED_A_SIMULATED")
            self.assertTrue(any(path.endswith("summary.json")
                                for path in standard["evidence_paths"]))
        gas_full = find(lambda record:
                        record["standard"]["experiment_id"]
                        == "gas-mlp-e0e2-full-20261111T202231Z-c9782883")
        if gas_full is not None:
            records = gas_full["standard"]["threshold_records"]
            self.assertEqual(records["checks_total"], 23)
            self.assertEqual(records["checks_pass"], 23)
            self.assertEqual(records["promotions_used"], 1)
            self.assertGreater(gas_full["standard"]["key_metrics"]
                               ["summary/e2_minus_e0/mean_macro_f1_delta"], 0.1)
        canonical = {
            record["standard"]["experiment_id"]: record
            for record in derived
            if record["standard"]["experiment_id"].startswith("d2-training-")
        }
        for run_id in ("d2-training-bearing-20261111T201521Z-f0ca0bda",
                       "d2-training-engine-20261111T201554Z-217af39e"):
            if (REPO_ROOT / "outputs/experiments/d2-training" / run_id).is_dir():
                self.assertIn(run_id, canonical)
                decisions = canonical[run_id]["standard"]["threshold_records"]["decisions"]
                self.assertTrue(decisions)
                self.assertEqual(decisions[0]["conclusion"], "KEEP_ORIGINAL")

    def test_t1_formal_derived_record_has_key_fields(self):
        t1 = next((record["derived_record"] for record in self.pending["records"]
                   if record["run"]["experiment_id"]
                   == "gas-mlp-e0e2-20261111T200003Z-95c2f762"), None)
        if t1 is None:
            self.skipTest("T1 formal run not present in this checkout")
        standard = t1["standard"]
        self.assertEqual(standard["task"], "gas")
        self.assertEqual(standard["stage"], "d1-mlp-e0e2")
        self.assertEqual(standard["evidence_class"], "A_SIMULATED")
        self.assertTrue(standard["key_metrics"])
        self.assertEqual(standard["threshold_records"]["checks_total"], 19)
        self.assertEqual(standard["threshold_records"]["checks_pass"], 19)
        self.assertEqual(standard["threshold_records"]["gate_decisions"], {"REJECT": 3})
        self.assertEqual(standard["threshold_records"]["promotions_used"], 0)
        self.assertEqual(standard["threshold_records"]["locked_final_file_opens"], 0)
        self.assertIn("e2_minus_e0", " ".join(standard["key_metrics"]))

    def test_derived_sources_unchanged(self):
        self.assertEqual(self.checks["derived_source_files_unchanged"], True)
        source_check = export_offline.verify_derived_sources(self.pending)
        self.assertGreater(source_check["checked_sources"], 0)
        self.assertEqual(source_check["mismatched_sources"], 0)

    def test_pending_export_is_sanitized(self):
        serialized = json.dumps(self.pending, ensure_ascii=False, sort_keys=True)
        self.assertNotRegex(serialized, r"[A-Za-z]:[\\/]")
        self.assertNotRegex(serialized, r"https?://")
        self.assertNotRegex(serialized, r"(?i)(authorization\s*[:=]|api[_-]?key\s*[:=]|password\s*[:=])")
        self.assertEqual(self.checks["pending_export_sanitized"], True)

    def test_export_artifacts_written(self):
        for name in ("synced-reference.json", "pending-sync.json", "pending-mapping.json",
                     "sanitization-report.json", "derived-records.json",
                     "delivery-manifest.json", "checks.json", "README.md"):
            self.assertTrue((self.out_dir / name).is_file(), name)
        derived = json.loads(
            (self.out_dir / "derived-records.json").read_text(encoding="utf-8"))
        self.assertEqual(derived["record_count"],
                         self.pending["summary"]["pending_derived_records"])
        self.assertEqual(derived["coverage"], self.pending["summary"]["derived_coverage"])
        self.assertFalse(derived["cloud_write_performed"])
        self.assertTrue(self.checks["overall"])
        self.assertEqual(self.checks["cloud_write_performed"], False)
        self.assertEqual(self.checks["derived_standard_fields_12"], True)
        self.assertEqual(self.checks["derived_sources_hashed"], True)
        self.assertEqual(self.checks["delivery_manifest_pass"], True)
        self.assertGreater(self.checks["delivery_manifest_entries"], 40)

    def test_delivery_manifest_all_paths_exist(self):
        manifest = json.loads(
            (REPO_ROOT / "outputs/experiments/d2-evidence/export/delivery-manifest.json")
            .read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema"], "zxe-delivery-evidence/manifest-1.0")
        self.assertEqual(manifest["overall"], "PASS")
        self.assertEqual(manifest["missing"], [])
        self.assertGreater(manifest["entry_count"], 40)
        self.assertEqual(set(manifest["docs_scanned"]), set(DOCS))
        self.assertFalse(manifest["cloud_write_performed"])
        for entry in manifest["entries"]:
            self.assertTrue(entry["path"])
            self.assertFalse(entry["path"].startswith(("D:", "C:")), entry["path"])
            if not entry.get("self"):
                self.assertTrue((REPO_ROOT / entry["path"]).exists(), entry["path"])

    def test_documents_have_no_pending_marker_or_absolute_path(self):
        for doc in DOCS:
            text = read_text(doc)
            self.assertNotIn("待整合", text, f"{doc} still contains 待整合")
            self.assertNotIn("D:\\", text, f"{doc} contains an absolute Windows path")
            self.assertNotIn("D:/Users", text, f"{doc} contains an absolute user path")
            self.assertIn("PLATFORM", text)
            self.assertIn("A_SIMULATED", text)


class DependencyLockTests(unittest.TestCase):
    def test_lock_parses_with_two_environments(self):
        lock = parse_lock(REPO_ROOT / "requirements.lock.txt")
        self.assertEqual(lock["schema"], LOCK_SCHEMA)
        self.assertIsNotNone(lock["generated_utc"])
        self.assertTrue(set(ENVS).issubset(lock["sections"]))
        main = lock["sections"]["main"]
        worker = lock["sections"]["worker-d01"]
        self.assertEqual(main["metadata"].get("python"), "3.11.9")
        self.assertEqual(worker["metadata"].get("python"), "3.11.9")
        self.assertGreaterEqual(len(main["packages"]), 10)
        self.assertIn("numpy", worker["packages"])
        self.assertEqual(worker["packages"]["numpy"]["version"], "1.26.4")
        self.assertEqual(worker["metadata"].get("strict_extra"), "true")
        self.assertIn("psutil", main["packages"])
        self.assertIn("swanlab", main["packages"])

    def test_actual_versions_match_lock(self):
        missing = [name for name, spec in ENVS.items()
                   if not Path(spec["python"]).is_file()]
        if missing:
            self.skipTest(f"environments not created in this checkout: {missing}")
        report = verify(REPO_ROOT / "requirements.lock.txt")
        self.assertEqual(report["status"], "PASS", json.dumps(report, ensure_ascii=False)[:2000])
        self.assertTrue(report["checks"]["overall"])
        for name in ENVS:
            self.assertEqual(report["environments"][name]["status"], "PASS")
            self.assertEqual(report["environments"][name]["mismatched"], [])
            self.assertEqual(report["environments"][name]["missing"], [])


class DocumentIndexTests(unittest.TestCase):
    def test_referenced_repository_paths_exist(self):
        checked = set()
        missing = []
        for doc in DOCS:
            text = read_text(doc)
            self.assertGreater(len(text), 2000, f"{doc} looks empty")
            for line_number, line in enumerate(text.splitlines(), 1):
                for cell in line.split("|"):
                    if any(marker in cell for marker in SKIP_MARKERS):
                        continue
                    for match in PATH_RE.finditer(cell):
                        relative = match.group(1).rstrip(".,;:")
                        if any(token in relative for token in ("*", "<", ">", "...", "(")):
                            continue
                        checked.add(relative)
                        target = REPO_ROOT / relative
                        if not target.exists():
                            missing.append((doc, line_number, relative))
                    for match in ROOT_FILE_RE.finditer(cell):
                        checked.add(match.group(1))
                        if not (REPO_ROOT / match.group(1)).exists():
                            missing.append((doc, line_number, match.group(1)))
        self.assertGreaterEqual(len(checked), 20, "expected a broad path index")
        self.assertEqual(missing, [], f"missing referenced paths: {missing}")

    def test_requirements_trace_table_columns_and_coverage(self):
        text = read_text("docs/requirements-trace.md")
        table_rows = [line for line in text.splitlines()
                      if line.startswith("| ") and line.count("|") == 8]
        self.assertGreaterEqual(len(table_rows), 15, "main table rows missing")
        header = table_rows[0]
        for column in REQUIRED_COLUMNS:
            self.assertIn(column, header)
        self.assertIn("交接书", text)
        self.assertIn("第 3–5 页", text)
        self.assertIn("规则提取", text)
        categories_seen = set()
        for row in table_rows[1:]:
            cells = [cell.strip() for cell in row.strip().strip("|").split("|")]
            self.assertEqual(len(cells), 7, row[:120])
            source, capability, entry, tests, evidence, status, category = cells
            self.assertTrue(source and capability and entry and tests and evidence)
            self.assertTrue(status)
            self.assertNotIn("待整合", status)
            found = set(re.findall(r"[A-Z][A-Z_]{3,}", category))
            if not found:
                self.assertIn(category, {"无平台证据", "待平台复验", "待官方核实"},
                              f"bad category cell: {category!r}")
                continue
            for token in found:
                self.assertIn(token, EVIDENCE_CLASSES, f"bad category {token!r}")
            categories_seen.update(found)
        self.assertTrue(categories_seen & EVIDENCE_CLASSES)

    def test_delivery_index_sections_present(self):
        text = read_text("docs/delivery-index.md")
        for section in ("统一入口", "恢复", "三任务适配", "证据索引", "资源实测",
                        "依赖锁", "获准导出清单", "需真实平台复验"):
            self.assertIn(section, text, f"missing section: {section}")
        self.assertIn("SYNTHETIC_ONLY", text)
        self.assertIn("PLATFORM", text)
        self.assertIn("cloud_write_performed=false", text)
        self.assertIn("requirements.lock.txt", text)


class Round2DeliveryTests(unittest.TestCase):
    """Round-2 (2026-11-12 afternoon) delivery requirements."""

    def test_lock_contains_xgboost_3_2_0(self):
        lock = parse_lock(REPO_ROOT / "requirements.lock.txt")
        main = lock["sections"]["main"]
        worker = lock["sections"]["worker-d01"]
        self.assertIn("xgboost", main["packages"])
        self.assertEqual(main["packages"]["xgboost"]["version"], "3.2.0")
        self.assertGreaterEqual(len(main["packages"]), 44)
        self.assertNotIn("xgboost", worker["packages"])
        self.assertEqual(len(worker["packages"]), 3)
        self.assertIn("44", (REPO_ROOT / "docs/delivery-index.md").read_text(
            encoding="utf-8"))

    def test_dependency_verify_passes_with_xgboost(self):
        missing = [name for name, spec in ENVS.items()
                   if not Path(spec["python"]).is_file()]
        if missing:
            self.skipTest(f"environments not created in this checkout: {missing}")
        report = verify(REPO_ROOT / "requirements.lock.txt")
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["environments"]["main"]["locked_package_count"], 44)
        self.assertEqual(report["environments"]["main"]["mismatched"], [])
        self.assertEqual(report["environments"]["main"]["missing"], [])

    def test_frozen_decisions_and_metric_naming(self):
        texts = {doc: read_text(doc) for doc in DOCS}
        combined = "\n".join(texts.values())
        # 两处冻结决定
        self.assertIn("12 个 dev 事件", combined)
        self.assertIn("rul.json", combined)
        self.assertIn("既有对照构造", combined)
        self.assertIn("34 维", combined)
        self.assertIn("分钟级 RUL 回归", combined)
        self.assertIn("三分类", combined)  # 偏差说明保留
        # 指标命名冻结 + 占比≠精确率
        for name in ("support_share_c4", "precision_c4", "false_alarm_rate_c4"):
            self.assertIn(name, combined)
        self.assertIn("占比 ≠ 精确率", combined)
        for value in ("23.35%", "95.45%", "1.32%", "1.26%", "5.59%", "17.83%"):
            self.assertIn(value, combined)
        self.assertIn("405", combined)
        self.assertIn("399", combined)
        self.assertIn("甲苯", combined)
        # xgboost 与 learning/ 模块登记在 changelog
        changelog = texts["docs/round2-changelog.md"]
        self.assertIn("xgboost==3.2.0", changelog)
        self.assertIn("src/zhixun_engine/learning/", changelog)

    def test_r2_rollback_wording_corrected(self):
        combined = "\n".join(read_text(doc) for doc in DOCS)
        for stale in ("1 晋升 1 回滚", "1 晋升＋1 回滚", "晋升 1、回滚 1"):
            self.assertNotIn(stale, combined)
        self.assertIn("rollbacks[0].triggered=false", combined)
        self.assertIn("1 次晋升", combined)
        self.assertIn("Δ=+0.165958", combined)

    def test_round2_skeletons_present_and_path_safe(self):
        trace = read_text("docs/requirements-trace.md")
        index = read_text("docs/delivery-index.md")
        changelog = read_text("docs/round2-changelog.md")
        self.assertIn("本轮新增证据（第二轮", trace)
        self.assertIn("本轮新增证据（第二轮", index)
        self.assertIn("一之二、本轮冻结口径", trace)
        self.assertIn("本轮口径冻结（2026-11-12 下午）", index)
        self.assertIn("DEFERRED", changelog)
        round2_root = REPO_ROOT / "outputs/experiments/d2-evidence/round2"
        self.assertTrue(round2_root.is_dir())


    def _evidence_runs(self) -> list[Path]:
        root = REPO_ROOT / "outputs/experiments/d2-evidence"
        if not root.is_dir():
            return []
        return sorted(path for path in root.glob("evidence-*")
                      if (path / "measurements.json").is_file())

    def test_measurement_artifacts_and_checks(self):
        runs = self._evidence_runs()
        if not runs:
            self.skipTest("run scripts/measure_windows_resources.py once to create evidence")
        real_runs = [run for run in runs if (run / "real/resources.json").is_file()
                     and (run / "synthetic/resources.json").is_file()]
        if not real_runs:
            self.skipTest("no evidence run with the real+synthetic profiles")
        run = real_runs[-1]
        summary = json.loads((run / "measurements.json").read_text(encoding="utf-8"))
        self.assertTrue(summary["checks"]["overall"])
        self.assertFalse(summary["cloud_write_performed"])
        self.assertTrue({"real", "synthetic"}.issubset(summary["profiles"]))
        self.assertEqual(summary["profiles"]["real"]["evidence_class"], "A_SIMULATED")
        self.assertEqual(summary["profiles"]["synthetic"]["evidence_class"], "SYNTHETIC_ONLY")
        for name in ("real", "synthetic"):
            resources = json.loads((run / name / "resources.json").read_text(encoding="utf-8"))
            self.assertTrue(resources["checks"]["overall"], name)
            self.assertEqual(resources["checks"]["no_cloud_write"], True)
            self.assertTrue((run / name / "resources.md").is_file())
            self.assertGreater(resources["cold_start"]["cold_start_seconds"], 0)
            self.assertTrue(any(record["measurement"]["peak_process_tree_mb"]
                                for record in resources["rounds"]))
        real = json.loads((run / "real" / "resources.json").read_text(encoding="utf-8"))
        predict = [record for record in real["rounds"] if record["mode"] == "predict"]
        self.assertTrue(predict)
        self.assertTrue(predict[0]["metrics_match_d0_1"])
        self.assertAlmostEqual(predict[0]["metrics"]["accuracy"], 0.8786173633440515, places=12)
        self.assertAlmostEqual(predict[0]["metrics"]["macro_f1_fixed6"],
                               0.7140297220788709, places=12)
        self.assertEqual(real["usage"]["llm_token"]["total_tokens"], 0)
        synthetic = json.loads((run / "synthetic" / "resources.json").read_text(encoding="utf-8"))
        self.assertTrue(synthetic["determinism"]["identical"])

    def test_t1_formal_readonly_review(self):
        candidates = [run / "t1-formal/resources.json" for run in self._evidence_runs()]
        candidates = [path for path in candidates if path.is_file()]
        if not candidates:
            self.skipTest("run measure_windows_resources.py --profile t1 to create the review")
        reviews = [json.loads(path.read_text(encoding="utf-8")) for path in candidates]
        promotions_seen = set()
        for path, review in zip(candidates, reviews):
            self.assertEqual(review["profile"], "t1-formal")
            self.assertEqual(review["measurement_kind"],
                             "archived_readonly_review_plus_self_check")
            self.assertEqual(review["evidence_class"], "A_SIMULATED")
            self.assertTrue(review["checks"]["overall"], path)
            self.assertFalse(review["checks"]["rerun_performed"], path)
            self.assertTrue(review["checks"]["read_only_inputs_unchanged"], path)
            self.assertEqual(review["checks"]["cloud_writes_zero"], True)
            self.assertEqual(review["checks"]["qwen_calls_zero"], True)
            self.assertEqual(review["checks"]["locked_batch9_10_zero_opens"], True)
            self.assertTrue(review["checks"]["e2_state_matches_promotion_history"])
            self.assertGreater(review["existing_measurements"]["wall_seconds_total"], 0)
            self.assertGreater(review["existing_measurements"]["cpu_seconds_total"], 0)
            self.assertEqual(len(review["per_batch_metrics"]), 6)
            self_check = review["self_check"]
            self.assertTrue(self_check["all_pass"], path)
            self.assertEqual(self_check["seal_stats"]["checked"],
                             self_check["seal_stats"]["seal_files"])
            self.assertGreater(self_check["seal_stats"]["ledger_bound"], 0)
            self.assertTrue((path.parent / "resources.md").is_file())
            promotions_seen.add(review["training_and_gate"]["promotions_used"])
        self.assertIn(0, promotions_seen, "expected the r1 zero-promotion review")
        self.assertIn(1, promotions_seen, "expected the r2 one-promotion review")


class ScriptPresenceTests(unittest.TestCase):
    def test_delivery_scripts_and_sources_exist(self):
        for relative in ("scripts/measure_windows_resources.py",
                         "scripts/verify_dependencies.py",
                         "src/zhixun_engine/adapters/experiment/export_offline.py",
                         "requirements.lock.txt"):
            self.assertTrue((REPO_ROOT / relative).is_file(), relative)
        source = (REPO_ROOT / "src/zhixun_engine/adapters/experiment/export_offline.py"
                  ).read_text(encoding="utf-8")
        self.assertNotIn("import requests", source)
        self.assertNotIn("swanlab.init", source)
        self.assertIn("cloud_write_performed", source)


if __name__ == "__main__":
    unittest.main()
