"""Exercise the batch3 file/label boundary with synthetic input."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from scripts.run_gas_batch3_acceptance import UNIT, read_features, read_verified_labels
from zhixun_engine.core.contracts import FeatureView
from zhixun_engine.harness.authority import AccessAudit, AccessDenied, SealRegistry, sample_set_hash_of
from zhixun_engine.harness.ledger import Ledger
from zhixun_engine.harness.runtime import FileAccessRecorder, predictor_spec


class Batch3BoundaryTests(unittest.TestCase):
    def test_first_pass_only_decodes_features(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch3.dat"
            tokens = " ".join(f"{i}:0.25" for i in range(1, 129)).encode("ascii")
            path.write_bytes(b"\xff " + tokens + b"\n")
            ids, features, _ = read_features(path)
        self.assertEqual(ids, ["gas.batch3#row00000"])
        self.assertEqual(features, [(0.25,) * 128])

    def test_tampered_seal_rejected_before_opening_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            ledger = Ledger(work / "ledger.sqlite", work / "events.jsonl")
            try:
                ledger.add_run("run", "run", "gas", {})
                registry = SealRegistry("run", AccessAudit("run", ledger, ledger.trace))
                view = FeatureView("D1", UNIT, 1, "fixture", ("row-0",), ((0.0,) * 128,), "features")
                path = work / "sealed.json"
                path.write_text('{"sample_ids": ["row-0"]}', encoding="utf-8")
                seal = registry.register(
                    seal_id="seal", event_id="D1", arm_id="arm-E0", model_sha256="model",
                    feature_hash=view.feature_hash,
                    sample_set_hash=sample_set_hash_of(view.sample_ids, view.feature_hash),
                    n_samples=1, path=path,
                )
                path.write_text("{}", encoding="utf-8")
                labels = work / "batch3.dat"
                with FileAccessRecorder() as recorder:
                    with self.assertRaises(AccessDenied) as caught:
                        read_verified_labels(labels, view, "source", registry, predictor_spec(seal))
                    self.assertEqual(recorder.opened(labels), 0)
                self.assertEqual(caught.exception.code, "SEAL_FILE_TAMPERED")
            finally:
                ledger.close()


if __name__ == "__main__":
    unittest.main()
