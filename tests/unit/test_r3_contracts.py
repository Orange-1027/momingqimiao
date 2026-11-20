"""Synthetic-only checks for R3 protocol, history and blind evaluation."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / d) for d in ("scripts", "platform_sdk", "platform_sdk/sdk")]
import r3_batch9 as batch
import r3_batch9_custody as custody
from baselines import history
from contest_harness.errors import HarnessError
from contest_harness.round import Round
from r3_history_guard import assess
import r3_host_probe as probe


def current(*rows):
    return {"ids": [r[0] for r in rows], "x": [[r[1], r[1] + 1] for r in rows],
            "y": [r[2] for r in rows]}


class TestHistoryGuard(unittest.TestCase):
    def setUp(self):
        profile = ROOT / "platform_sdk/baselines/configs/A.json"
        self.config = history.pool_config(json.loads(profile.read_bytes()))
        self.parent = {"artifact_id": "parent", "checkpoint_sha256": "abc"}
        self.first = current(("a", 1, 0))
        self.second = current(("b", 2, 1))
        self.third = current(("c", 3, 2))
        self.p1, _ = self.check(1, self.first)
        self.p2, _ = self.check(2, self.second, self.record(1, self.p1),
                                [self.recover("state", self.p1)])

    def record(self, n, p, **overrides):
        return {"ack_accepted": True, "round": n, "selected_parent": self.parent,
                "campaign": "synthetic", "dataset": "A", "history_complete": True,
                "pool_fingerprint": history.pool_manifest(p)["pool_fingerprint"], **overrides}

    def recover(self, source, p):
        return (source, p, history.pool_manifest(p))

    def check(self, round_, rows, previous=None, recovered=(), mode="incremental", cfg=None):
        pool, evidence = assess(round_index=round_, dataset="A", campaign="synthetic",
                                parent=self.parent, previous=previous, recovered=recovered,
                                current=rows, config=cfg if cfg is not None else self.config, mode=mode)
        print("R3_HISTORY", self._testMethodName, json.dumps(evidence, sort_keys=True))
        return pool, evidence

    def test_keep_keep_missing_state_and_parent(self):
        _, e = self.check(3, self.third, self.record(2, self.p2), [("state", None, None)])
        self.assertEqual(e["status"], "DEGRADED")

    def test_keep_keep_stale_parent_even_with_valid_bytes(self):
        pool, e = self.check(3, self.third, self.record(2, self.p2), [self.recover("parent", self.p1)])
        self.assertIsNone(pool)
        self.assertEqual(e["attempts"][0]["status"], "different_frontier_or_config")

    def test_promote_parent_and_state_change(self):
        self.parent = {"artifact_id": "promoted", "checkpoint_sha256": "def"}
        pool, e = self.check(3, self.third, self.record(2, self.p2),
                             [self.recover("state", self.p2), self.recover("parent", self.p2)])
        self.assertEqual(pool.ids.tolist(), ["a", "b", "c"])
        self.assertEqual(e["source"], "state")

    def test_rollback_model_and_history_are_separate(self):
        self.parent = {"artifact_id": "rolled-back", "checkpoint_sha256": "older"}
        pool, e = self.check(3, self.third, self.record(2, self.p2),
                             [self.recover("state", self.p2), self.recover("parent", self.p1)])
        self.assertEqual(e["status"], "COMPLETE")
        self.assertEqual(pool.ids.tolist(), ["a", "b", "c"])
        _, e = self.check(3, self.third, self.record(2, self.p2), [self.recover("parent", self.p1)])
        self.assertEqual(e["status"], "DEGRADED")

    def test_corrupt_state_exact_parent_can_recover(self):
        with tempfile.TemporaryDirectory() as stage:
            state = Path(stage) / "state"
            good = Path(stage) / "parent"
            history.save_pool(state, self.p2)
            history.save_pool(good, self.p2)
            (state / "gas_history/pool.npz").write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                history.load_pool(state)
            pool, manifest = history.load_pool(good)
            self.assertTrue(self.check(3, self.third, self.record(2, self.p2),
                                       [("state", None, None), ("parent", pool, manifest)])[1]["fit_allowed"])

    def test_failed_ack_and_future_state(self):
        previous = self.record(2, self.p2) | {"ack_accepted": False}
        _, e = self.check(3, self.third, previous, [self.recover("state", self.p2)])
        self.assertEqual(e["reason"], "missing_committed_prior_round")
        _, e = self.check(2, self.second, self.record(1, self.p1), [self.recover("state", self.p2)])
        self.assertEqual(e["attempts"][0]["status"], "uncommitted_or_future_rows")

    def test_parent_mismatch(self):
        previous = self.record(2, self.p2) | {"selected_parent": {"artifact_id": "other"}}
        _, e = self.check(3, self.third, previous, [self.recover("state", self.p2)])
        self.assertEqual(e["reason"], "parent_differs_from_acked_selection")

    def test_cumulative_and_incremental_same_frontier(self):
        recovered = [self.recover("state", self.p2)]
        p_inc, _ = self.check(3, self.third, self.record(2, self.p2), recovered)
        p_cum, _ = self.check(3, current(("b", 2, 1), ("a", 1, 0), ("c", 3, 2)),
                              self.record(2, self.p2), recovered, "cumulative")
        self.assertTrue(history.pools_equal(p_inc, p_cum))
        _, e = self.check(3, self.third, self.record(2, self.p2), recovered, "cumulative")
        self.assertEqual(e["reason"], "cumulative_projection_missing_prior_rows")
        _, e = self.check(3, current(("a", 1, 0), ("b", 2, 1), ("c", 3, 2)),
                          self.record(2, self.p2), [], "cumulative")
        self.assertEqual(e["status"], "DEGRADED")

    def test_duplicates_conflicts_and_pruning(self):
        recovered = [self.recover("state", self.p2)]
        previous = self.record(2, self.p2)
        pool, e = self.check(3, current(("a", 1, 0), ("alias", 2, 1), ("c", 3, 2)),
                             previous, recovered)
        self.assertEqual(pool.ids.tolist(), ["a", "b", "c"])
        self.assertEqual(e["merge"]["dedupe"], {"added": 1, "duplicate_id": 1,
                                                "duplicate_content": 1, "conflict": 0})
        # The old fit_rows appends a differently named current duplicate again.
        original = history.fit_rows(pool, [[1, 2], [2, 3], [3, 4]], [0, 1, 2], ["a", "alias", "c"])
        self.assertEqual(original["n_merged"], 4)
        print("R3_R2B_FIT_ROWS_DUPLICATE", json.dumps(original["ids"]))
        _, e = self.check(3, current(("a", 99, 0)), previous, recovered)
        self.assertEqual(e["reason"], "sample_id_content_conflict")
        _, e = self.check(3, current(("c", 3, 2), ("c", 3, 2)), previous, recovered)
        self.assertEqual(e["reason"], "invalid_current_train")
        _, e = self.check(1, current(("a", 1, 0), ("b", 2, 1)),
                          cfg=self.config | {"max_samples": 1, "per_class_cap": 1})
        self.assertEqual(e["reason"], "authorized_rows_pruned")


class TestProbe(unittest.TestCase):
    def test_actual_sdk_frames_and_state_readback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint.npz"
            checkpoint.write_bytes(b"synthetic unchanged checkpoint")
            paths = {name: root / (name + ".jsonl") for name in ("train", "validation")}
            state = None
            prior_sha = ""
            for n, accepted in ((1, True), (2, False)):
                for name, p in paths.items():
                    p.write_bytes(b"\n".join(probe.canonical({"id": f"{name}-{j}", "inputs": [j],
                                                               "answer": "Ethanol"}) for j in range(n)))
                frame = {"dataset_key": "A", "round_index": n, "prompt": "", "prompt_version": "mock",
                         "task_contract": {"public_projection": {k + "_path": str(p) for k, p in paths.items()}},
                         "model_name": "mock", "max_output_tokens": 32, "artifacts": [],
                         "parent_checkpoint_sha256": probe.sha(checkpoint.read_bytes()),
                         "parent_artifact": {"artifact_id": "p", "artifact": {"checkpoint_paths": ["checkpoint.npz"],
                                                                             "code_paths": []}},
                         "state_path": str(state) if state else None, "state_sha256": prior_sha,
                         "resource_limits": {"max_state_bytes": 1048576}}
                replies = [{"type": "state_response", "id": 0, "state_sha256": f"sha256:state-{n}"},
                           {"type": "history_response", "id": 1, "records": []},
                           {"type": "candidate_response", "id": 2, "artifact_id": "diagnostic",
                            "summary": {"metrics": {"macro_f1": .31}}},
                           {"type": "model_response", "id": 3, "call_id": "mock-receipt",
                            "response": {"choices": [{"message": {"content": "KEEP"}}]}},
                           {"type": "round_ack", "accepted": accepted}]
                wire = io.StringIO()
                rnd = Round(frame, io.StringIO("".join(json.dumps(r) + "\n" for r in replies)), wire)
                log = io.StringIO()
                with patch.dict(os.environ, {"ZHIXUN_R3_PROBE_MODE": "hosted",
                                             "ZHIXUN_R3_PROBE_CAMPAIGN": "synth",
                                             "CONTEST_WORK": temp}), patch.object(
                        probe, "parent_checkpoint", return_value=checkpoint), redirect_stderr(log):
                    if accepted:
                        probe.train(rnd)
                    else:
                        with self.assertRaisesRegex(HarnessError, "ROUND_ACK_MISSING"):
                            probe.train(rnd)
                print(log.getvalue(), end="")
                outgoing = [json.loads(line) for line in wire.getvalue().splitlines()]
                self.assertEqual([r["type"] for r in outgoing], ["state_request", "history_request",
                                                                 "candidate_request", "model_request", "round_complete"])
                self.assertEqual(outgoing[-1]["record"]["selected_artifact_id"], "p")
                self.assertEqual(rnd._finished, accepted)
                if accepted:
                    state = next(root.glob("r3-host-probe-*/state"))
                    prior_sha = rnd.state_sha256
                    self.assertIn('"event": "r3_ack"', log.getvalue())
                else:
                    self.assertIn("FULL_PRIOR_SUBSET_CONSISTENT_WITH_CUMULATIVE", log.getvalue())
                    self.assertIn('"event": "r3_ack_failed"', log.getvalue())

    def test_no_gateway_in_observation_modes(self):
        p = {"rows_by_id_digest": {"a": "A"}}
        self.assertEqual(probe.overlap(p, {"rows_by_id_digest": {"b": "B"}})["observation"],
                         "DISJOINT_CONSISTENT_WITH_INCREMENTAL")
        self.assertEqual(probe.overlap(p, {"rows_by_id_digest": {"a": "B"}})["changed_common_rows"], 1)


class TestBatch9Workflow(unittest.TestCase):
    def test_scores_support_and_risk_boundaries(self):
        config = json.loads(batch.read(batch.FREEZE))
        rule = config["decision"]
        rule["bootstrap_draws"] = 50
        config["expected_rows"] = 120
        y = [1, 2, 3, 4, 5, 6] * 20
        ids = [f"synth-{i:03d}" for i in range(len(y))]
        raw = b"".join(batch.encoded({"id": i, "label": v}) for i, v in reversed(list(zip(ids, y))))
        ref = [v if i % 7 else v % 6 + 1 for i, v in enumerate(y)]
        seal = {"ids": ids, "arms": {"R6": {"classes": y}, "A0": {"classes": ref}, "H1": {"classes": ref}}}
        self.assertEqual(batch.score(config, seal, raw)["verdict"], "PASS")
        seal["arms"]["H1"]["classes"] = y
        self.assertEqual(batch.score(config, seal, raw)["verdict"], "FAIL")
        seal["arms"]["R6"]["classes"] = [1 if c == 6 else c for c in y]
        self.assertEqual(batch.score(config, seal, raw)["verdict"], "FAIL")
        seal["arms"]["R6"]["classes"][-1] = 6
        self.assertEqual(batch.score(config, seal, raw)["verdict"], "INCONCLUSIVE_PREDICTED_SUPPORT")
        thin = b"".join(batch.encoded({"id": i, "label": 1}) for i in ids)
        weak = batch.score(config, seal, thin)
        self.assertEqual(weak["verdict"], "INCONCLUSIVE_TRUE_SUPPORT")
        self.assertIsNone(weak["arms"]["R6"]["recall"][5])

    def test_custodian_format_and_full_one_time_cli(self):
        tokens = " ".join(f"{i}:{i / 100}" for i in range(1, 129))
        raw = ("not-a-label " + tokens).encode()
        row = json.loads(next(custody.project(raw, 1, "features")))
        self.assertEqual(list(sorted(row)), ["features", "id"])
        with self.assertRaises(ValueError):
            list(custody.project(raw, 1, "labels"))
        with self.assertRaises(ValueError):
            list(custody.project(b"1 2:0", 1, "features"))
        freeze = batch.sha(batch.read(batch.FREEZE))
        config = batch.load_freeze(freeze)
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            features = root / "synthetic-features.jsonl"
            labels = root / "synthetic-labels.jsonl"
            raw = "".join(f"{1+i%6} {tokens}\n" for i in range(config["expected_rows"])).encode()
            features.write_bytes(b"".join(custody.project(raw, config["expected_rows"], "features")))
            label_raw = b"".join(custody.project(raw, config["expected_rows"], "labels"))
            run_dir = root / "ledger"
            run_dir.mkdir()
            grant_base = {"run_id": config["run_id"], "batch": "Batch9", "freeze_sha256": freeze,
                          "approval_ref": "SYNTHETIC-UNIT-TEST"}

            def cli(phase, source, **grant):
                p = root / f"{phase}-grant.json"
                p.write_bytes(batch.encoded({**grant_base, **grant, "phase": phase}))
                return subprocess.run([sys.executable, str(ROOT / "scripts/r3_batch9.py"), phase,
                                       "--freeze-sha", freeze, "--run-dir", str(run_dir),
                                       "--grant", str(p), "--input", str(source)],
                                      capture_output=True, text=True, timeout=30)

            before = cli("score", labels, input_sha256=batch.sha(label_raw))
            self.assertNotEqual(before.returncode, 0)
            self.assertFalse((run_dir / "score.started.json").exists())
            x_hash = batch.sha(features.read_bytes())
            made = cli("predict", features, input_sha256=x_hash)
            self.assertEqual(made.returncode, 0, made.stderr)
            self.assertNotEqual(cli("predict", features, input_sha256=x_hash).returncode, 0)
            labels.write_bytes(label_raw)
            y_hash = batch.sha(label_raw)
            wrong = cli("score", labels, input_sha256=y_hash, prediction_sha256="0" * 64)
            self.assertNotEqual(wrong.returncode, 0)
            result = cli("score", labels, input_sha256=y_hash, prediction_sha256=made.stdout.strip())
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((run_dir / "evaluation.json").read_bytes())["verdict"], "FAIL")
            self.assertNotEqual(cli("score", labels, input_sha256=y_hash,
                                   prediction_sha256=made.stdout.strip()).returncode, 0)


if __name__ == "__main__":
    unittest.main()
