"""SwanLab route checks without remote calls or model/data access."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from zhixun_engine.adapters.experiment import swanlab as routing


class SwanLabRoutingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "repo"
        repo_patch = patch.object(routing, "REPO_ROOT", self.repo)
        repo_patch.start()
        self.addCleanup(repo_patch.stop)
        self.sdk = Mock()
        self.sdk.init.return_value.id = "fakeid"
        sdk_patch = patch.dict(sys.modules, {"swanlab": self.sdk})
        sdk_patch.start()
        self.addCleanup(sdk_patch.stop)
        self.record = {
            "config": {"project": "spoof", "workspace": "spoof",
                       **dict.fromkeys(routing.RECORD_FIELDS)},
            "tags": [], "description": "test", "emit": lambda sdk: sdk.log({"test": 1}),
        }

    def test_new_uses_active_project_offline_and_allocated_path(self):
        exp, out = routing.new_experiment("d0-1", "gas")
        result = routing.log_new(exp, out, **self.record)
        call = self.sdk.init.call_args.kwargs
        self.assertEqual(call["workspace"], "zhixun-momingqimiao-2026")
        self.assertEqual(call["project"], "zhixun-engine")
        self.assertEqual(call["config"]["project"], call["project"])
        self.assertEqual(call["mode"], "offline")
        self.assertEqual(call["log_dir"], str(out / "swanlab"))
        self.assertEqual(out, self.repo / "outputs/experiments/d0-1/gas" / exp)
        self.assertTrue(exp.startswith("d0-1-gas-"))
        self.assertEqual(json.loads((out / "swanlab_mapping.json").read_text()), result)
        self.assertEqual(json.loads((out / "experiment.json").read_text())["task"], "gas")

    def test_legacy_routes_only_to_pre_or_no_sdk(self):
        out = self.root / "replay"
        legacy = "gas-e0-20261110T195134Z-seed42"
        result = routing.log_historical(legacy, out, mode="online", **self.record)
        call = self.sdk.init.call_args.kwargs
        self.assertEqual(call["project"], "zhixun-engine-pre")
        self.assertEqual(result["project"], call["config"]["project"])
        self.sdk.init.reset_mock()
        result = routing.log_historical(legacy, out, mode="none", **self.record)
        self.assertEqual(result["run_status"], "SKIPPED_BY_REQUEST")
        self.sdk.init.assert_not_called()

    def test_cross_routes_and_archived_replay_are_rejected(self):
        exp, out = routing.new_experiment("d1-dn", "engine")
        with self.assertRaises(ValueError):
            routing.log_historical(exp, self.root / "replay", **self.record)
        with self.assertRaises(ValueError):
            routing.log_new("gas-e0-20261110T195134Z-seed42", out, **self.record)
        archive = self.root / "archive"
        with patch.dict("os.environ", {"ZHIXUN_HISTORY_ROOT": str(archive)}):
            with self.assertRaises(ValueError):
                routing.log_historical("old-run", archive / "old-run", **self.record)
        self.sdk.init.assert_not_called()

    def test_sdk_failure_keeps_local_record_without_online_retry(self):
        self.sdk.init.side_effect = ConnectionError("mock network failure")
        exp, out = routing.new_experiment("system", "system")
        result = routing.log_new(exp, out, mode="online", **self.record)
        self.assertEqual(result["sync_status"], "CLOUD_STATUS_UNVERIFIED")
        self.assertTrue((out / "experiment.json").is_file())
        with self.assertRaises(FileExistsError):
            routing.log_new(exp, out, mode="online", **self.record)
        self.sdk.init.assert_called_once()
