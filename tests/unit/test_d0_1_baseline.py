"""D0-1 adapter unit checks: manifest helpers, alignment and repeat comparison.

These tests never touch the official ZIPs, the checkpoints or the network. The
end-to-end reproduction itself is exercised by ``scripts/run_d0_1.py``.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.d0_baseline import runner  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import (  # noqa: E402
    InputVerificationError,
    compare_metric_block,
    digest_hex,
    fixed_sample_indices,
    load_manifest,
    read_validation_records,
)


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


class ManifestHelperTest(unittest.TestCase):
    def test_manifest_is_the_frozen_contract(self):
        manifest = load_manifest()
        self.assertEqual(manifest["contract_version"], "zhixun-m0/2026-11-11-v1")
        self.assertEqual(set(manifest["tasks"]), {"A", "B", "C"})
        self.assertEqual(manifest["tasks"]["A"]["validation_rows"], 1244)
        self.assertEqual(manifest["tasks"]["B"]["validation_rows"], 1679)
        self.assertEqual(manifest["tasks"]["C"]["validation_rows"], 23049)

    def test_digest_hex_accepts_only_sha256_form(self):
        value = "sha256:" + "a" * 64
        self.assertEqual(digest_hex(value), "a" * 64)
        with self.assertRaises(InputVerificationError):
            digest_hex("a" * 64)
        with self.assertRaises(InputVerificationError):
            digest_hex("md5:" + "a" * 32)

    def test_fixed_sample_indices_are_unique_and_in_range(self):
        self.assertEqual(fixed_sample_indices(10), [0, 1, 2, 5, 8, 9])
        self.assertEqual(fixed_sample_indices(1), [0])
        for index in fixed_sample_indices(100):
            self.assertGreaterEqual(index, 0)
            self.assertLess(index, 100)

    def test_compare_metric_block_enforces_tolerance(self):
        passed = compare_metric_block(
            {"a": 1.0, "b": 2.0}, {"a": 1.0 + 5e-10, "b": 2.0}, 1e-9
        )
        self.assertTrue(passed["all_pass"])
        failed = compare_metric_block(
            {"a": 1.0, "b": 2.0}, {"a": 1.0, "b": 2.0 + 2e-9}, 1e-9
        )
        self.assertFalse(failed["all_pass"])
        with self.assertRaises(InputVerificationError):
            compare_metric_block({"a": 1.0}, {"a": 1.0, "b": 2.0}, 1e-9)


class ValidationRecordTest(unittest.TestCase):
    def test_reads_id_inputs_answer_and_rejects_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.jsonl"
            rows = [
                {"id": "s1", "inputs": {"features": [0.0, 1.0]}, "answer": "Ethanol"},
                {"id": "s2", "inputs": {"features": [1.0, 0.0]}, "answer": "Toluene"},
            ]
            _write_jsonl(path, rows)
            records = read_validation_records(path)
            self.assertEqual([row["id"] for row in records], ["s1", "s2"])
            self.assertEqual(records[0]["answer"], "Ethanol")

            _write_jsonl(path, [rows[0], rows[0]])
            with self.assertRaises(InputVerificationError):
                read_validation_records(path)

    def test_rejects_labels_missing_from_the_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "validation.jsonl"
            _write_jsonl(path, [{"id": "s1", "inputs": {"features": [0.0]}}])
            with self.assertRaises(InputVerificationError):
                read_validation_records(path)


class RepeatComparisonTest(unittest.TestCase):
    def _sealed(self, path: Path, rows) -> None:
        _write_jsonl(path, rows)

    def test_sealed_prediction_alignment_and_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first.jsonl"
            second = Path(tmp) / "second.jsonl"
            third = Path(tmp) / "third.jsonl"
            self._sealed(
                first,
                [{"id": "s1", "outputs": {"value": 1.5}},
                 {"id": "s2", "outputs": {"value": 2.5}}],
            )
            self._sealed(
                second,
                [{"id": "s1", "outputs": {"value": 1.5}},
                 {"id": "s2", "outputs": {"value": 2.5}}],
            )
            self._sealed(
                third,
                [{"id": "s1", "outputs": {"value": 1.5}},
                 {"id": "s2", "outputs": {"value": 2.5000001}}],
            )
            same = runner._compare_sealed_predictions(first, second, "regression", 1e-9)
            self.assertTrue(same["pass"])
            self.assertEqual(same["max_abs_value_diff"], 0.0)
            shifted = runner._compare_sealed_predictions(first, third, "regression", 1e-9)
            self.assertFalse(shifted["pass"])
            self.assertGreater(shifted["max_abs_value_diff"], 0.0)

    def test_compare_repeats_detects_metric_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            sealed_a = Path(tmp) / "a.jsonl"
            sealed_b = Path(tmp) / "b.jsonl"
            rows = [{"id": "s1", "outputs": {"value": 1.0}}]
            self._sealed(sealed_a, rows)
            self._sealed(sealed_b, rows)

            def run(experiment_id, metrics, sealed):
                return {
                    "experiment_id": experiment_id,
                    "status": "PASS",
                    "prediction": {"ids_sha256": "ids", "sealed_sha256": "sealed"},
                    "checkpoint": {"before": "sha256:a", "after": "sha256:a"},
                    "metrics": metrics,
                    "artifacts": {"sealed": str(sealed)},
                }

            first = run("d0-1-gas-1", {"mae": 1.0, "rmse": 2.0}, sealed_a)
            same = run("d0-1-gas-2", {"mae": 1.0, "rmse": 2.0}, sealed_b)
            consistent = runner.compare_repeats([first, same], "regression", 1e-9)
            self.assertTrue(consistent["consistent"])

            drifted = run("d0-1-gas-3", {"mae": 1.0000001, "rmse": 2.0}, sealed_b)
            inconsistent = runner.compare_repeats([first, drifted], "regression", 1e-9)
            self.assertFalse(inconsistent["consistent"])

    def test_metric_view_selects_task_specific_keys(self):
        metrics = {"accuracy": 0.9, "macro_f1": 0.8, "macro_f1_fixed6": 0.8}
        self.assertEqual(
            set(runner._metric_view(metrics, "classification")),
            {"accuracy", "macro_f1", "macro_f1_fixed6"},
        )
        self.assertEqual(
            set(runner._metric_view({"mae": 1.0, "rmse": 2.0}, "regression")),
            {"mae", "rmse"},
        )


if __name__ == "__main__":
    unittest.main()
