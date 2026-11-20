"""D0-2 checks plus the D0-1 sealed-prediction digest hardening.

The scoring side must hash the exact sealed bytes it parses. These tests cover
that gate directly (including a negative case that aborts before any scoring),
the packaged-history comparison helpers and the report/prediction comparators.
No official ZIP, checkpoint or D0-1 record is modified.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from zhixun_engine.tasks.d0_baseline import worker  # noqa: E402
from zhixun_engine.tasks.d0_baseline.manifest import (  # noqa: E402
    InputVerificationError,
    read_verified_bytes,
    sha256_bytes,
)
from zhixun_engine.tasks.d0_baseline.train_runner import (  # noqa: E402
    compare_history,
    compare_predictions,
    compare_training_reports,
)


def _write(path: Path, content: str) -> None:
    path.write_text(content, encoding="utf-8")


class SealedDigestGateTest(unittest.TestCase):
    def test_read_verified_bytes_accepts_bare_and_prefixed_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sealed.jsonl"
            raw = b'{"id": "s1", "outputs": {"value": 1.0}}\n'
            path.write_bytes(raw)
            digest = sha256_bytes(raw)
            self.assertEqual(read_verified_bytes(path, digest), raw)
            self.assertEqual(read_verified_bytes(path, "sha256:" + digest), raw)

    def test_read_verified_bytes_rejects_tampered_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sealed.jsonl"
            original = b'{"id": "s1", "outputs": {"value": 1.0}}\n'
            path.write_bytes(original)
            expected = sha256_bytes(original)
            path.write_bytes(original.replace(b"1.0", b"2.0"))
            with self.assertRaises(InputVerificationError):
                read_verified_bytes(path, expected)

    def test_scoring_worker_aborts_before_scoring_when_sealed_digest_differs(self):
        """The digest gate runs before package loading, validation parsing or metrics."""

        with tempfile.TemporaryDirectory() as tmp:
            sealed = Path(tmp) / "sealed.jsonl"
            original = b'{"id": "s1", "outputs": {"value": 1.0}}\n'
            sealed.write_bytes(original)
            sealed.write_bytes(original + b"\n")  # valid JSONL, different bytes
            job = {
                "mode": "score",
                "sealed": str(sealed),
                "report_path": str(Path(tmp) / "report.json"),
                "expected": {
                    "sealed_sha256": sha256_bytes(original),
                    "numpy_version": np.__version__,
                    "python_min": [3, 10],
                    "python_max": [3, 13],
                },
                # Deliberately absent: baseline_dir/validation. A correct gate fails
                # before touching them, proving no metric was computed.
            }
            with self.assertRaises(InputVerificationError):
                worker.run_score(job)
            self.assertFalse((Path(tmp) / "report.json").exists())


class HistoryComparisonTest(unittest.TestCase):
    def _rows(self):
        return [
            {"stage_id": "baseline", "seed": 42, "epoch": 1, "step": 4, "loss": 0.5,
             "validation": {"accuracy": 0.5, "macro_f1": 0.4}},
            {"stage_id": "baseline", "seed": 42, "epoch": 2, "step": 8, "loss": 0.4,
             "validation": {"accuracy": 0.6, "macro_f1": 0.5}},
        ]

    def test_identical_history_passes_and_tampering_fails(self):
        packaged = self._rows()
        retrained = self._rows()
        same = compare_history(packaged, retrained, ["accuracy", "macro_f1"], 1e-9)
        self.assertTrue(same["pass"])
        self.assertEqual(same["loss"]["max_abs_diff"], 0.0)

        retrained[1]["loss"] = 0.400001
        retrained[1]["validation"]["accuracy"] = 0.600001
        changed = compare_history(packaged, retrained, ["accuracy", "macro_f1"], 1e-9)
        self.assertFalse(changed["pass"])
        self.assertGreater(changed["loss"]["max_abs_diff"], 0.0)
        self.assertGreater(changed["validation"]["per_metric"]["accuracy"]["max_abs_diff"], 0.0)

    def test_row_or_epoch_mismatch_fails(self):
        packaged = self._rows()
        missing = compare_history(packaged, self._rows()[:1], ["accuracy"], 1e-9)
        self.assertFalse(missing["pass"])
        changed_step = self._rows()
        changed_step[1]["step"] = 9
        self.assertFalse(compare_history(packaged, changed_step, ["accuracy"], 1e-9)["pass"])


class TrainingReportComparisonTest(unittest.TestCase):
    def _reports(self):
        packaged = {
            "profile": "A", "task": "classification", "seed": 42, "parameter_count": 4326,
            "input_features": 128, "train_rows": 445, "validation_rows": 1244,
            "train_sha256": "sha256:train", "validation_sha256": "sha256:val",
            "profile_sha256": "sha256:profile", "parent_checkpoint_sha256": None,
            "initial_steps": 0, "initial_epochs": 0, "final_steps": 80, "final_epochs": 20,
            "learning_rate": 0.003, "batch_size": 128,
            "configuration": {"hidden": 32, "requested_epochs": 20, "classes": ["a", "b"]},
            "numpy_version": "1.26.4", "python_version": "3.12.3", "machine": "x86_64",
            "training_seconds": 0.24, "created_at": "t0", "stage_id": "baseline",
            "checkpoint_sha256": "sha256:official",
            "validation_before": {"accuracy": 0.27},
            "validation_after": {"accuracy": 0.87},
        }
        retrained = dict(packaged)
        retrained.update({
            "checkpoint_sha256": "sha256:retrained",
            "python_version": "3.11.9",
            "machine": "AMD64",
            "training_seconds": 0.08,
            "created_at": "t1",
            "stage_id": "d0-2-gas",
            "validation_after": {"accuracy": 0.8700000000001},
        })
        return packaged, retrained

    def test_report_comparison_uses_tolerance_for_metrics_and_ignores_env(self):
        packaged, retrained = self._reports()
        result = compare_training_reports(
            packaged, retrained, ["accuracy"], 1e-9
        )
        self.assertTrue(result["pass"])
        self.assertFalse(
            result["environment_expected"]["checkpoint_bytes_expected_to_differ"]["identical"]
        )

    def test_changed_steps_or_metric_break_comparison(self):
        packaged, retrained = self._reports()
        retrained["final_steps"] = 79
        self.assertFalse(
            compare_training_reports(packaged, retrained, ["accuracy"], 1e-9)["pass"]
        )
        retrained = dict(packaged)
        retrained["validation_after"] = {"accuracy": 0.88}
        self.assertFalse(
            compare_training_reports(packaged, retrained, ["accuracy"], 1e-9)["pass"]
        )


class PredictionComparisonTest(unittest.TestCase):
    def _write_sealed(self, path: Path, rows) -> None:
        _write(path, "".join(json.dumps(row) + "\n" for row in rows))

    def test_classification_labels_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "ref.jsonl"
            retrained = Path(tmp) / "new.jsonl"
            rows = [{"id": "s1", "outputs": [
                {"label": "a", "score": 0.75}, {"label": "b", "score": 0.25}]}]
            self._write_sealed(reference, rows)
            self._write_sealed(retrained, rows)
            same = compare_predictions(reference, retrained, "classification", 1e-9)
            self.assertTrue(same["pass"])

            changed = [{"id": "s1", "outputs": [
                {"label": "b", "score": 0.75}, {"label": "a", "score": 0.25}]}]
            self._write_sealed(retrained, changed)
            self.assertFalse(
                compare_predictions(reference, retrained, "classification", 1e-9)["pass"]
            )

    def test_regression_value_tolerance(self):
        with tempfile.TemporaryDirectory() as tmp:
            reference = Path(tmp) / "ref.jsonl"
            retrained = Path(tmp) / "new.jsonl"
            self._write_sealed(reference, [{"id": "s1", "outputs": {"value": 2.0}}])
            self._write_sealed(retrained, [{"id": "s1", "outputs": {"value": 2.0 + 1e-10}}])
            self.assertTrue(
                compare_predictions(reference, retrained, "regression", 1e-6)["pass"]
            )
            self._write_sealed(retrained, [{"id": "s1", "outputs": {"value": 2.1}}])
            self.assertFalse(
                compare_predictions(reference, retrained, "regression", 1e-6)["pass"]
            )


if __name__ == "__main__":
    unittest.main()
