from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from knowledge import PROTOCOL, retrieve


class LogicalReleaseTests(unittest.TestCase):
    def test_only_permitted_prior_compatible_case_is_returned(self):
        with TemporaryDirectory() as scratch:
            db = Path(scratch) / "knowledge.sqlite"
            cap = {"dataset": "B", "round": 5, "features": {"id": "v1"},
                   "registry": {"planner": {"mlp": {}}}, "unavailable": {}}
            projection = {"round": 5, "protocol_sha256": PROTOCOL, "profile": "high_utilization",
                          "terminal_rows_exposed_to_harness": 0, "validation_groups": ["bearing"],
                          "valid_id_sha256": "current"}
            previous = {"round": 4, "fit_id_sha256": "prior-fit", "valid_id_sha256": "prior-val",
                        "validation_groups": ["bearing"]}
            case = {"id": "allowed", "release_event": 4, "family": "mlp", "sampling": "natural",
                    "validation_groups": ["bearing"], "validation_id": "prior-val", "fit_id": "prior-fit",
                    "comparison": {"parent": 3, "candidate": 2, "in_service": 3},
                    "guard_reason": "device_risk", "promoted": False, "work": 1, "feature_contract": "v1"}
            with closing(sqlite3.connect(db)) as con, con:
                con.execute("""CREATE TABLE runtime_methods (
                    id, task, priority, topic, polarity, statement, condition, family, min_event, source)""")
                con.execute("""CREATE TABLE runtime_cases (
                    id, task, protocol, release_event, permission, validation_id, evidence_json)""")
                for patch, permission, protocol in (
                        ({}, "public_development_aggregate", PROTOCOL),
                        ({"id": "future", "release_event": 6}, "public_development_aggregate", PROTOCOL),
                        ({"id": "unknown-timing", "release_event": None}, "public_development_aggregate", PROTOCOL),
                        ({"id": "unknown-permission"}, "unknown", PROTOCOL),
                        ({"id": "legacy"}, "public_development_aggregate", "legacy"),
                        ({"id": "same-validation", "validation_id": "current"}, "public_development_aggregate", PROTOCOL),
                        ({"id": "wrong-fit", "fit_id": "unknown"}, "public_development_aggregate", PROTOCOL),
                        ({"id": "wrong-tool", "family": "cnn"}, "public_development_aggregate", PROTOCOL),
                        ({"id": "wrong-condition", "validation_groups": ["other"]},
                         "public_development_aggregate", PROTOCOL)):
                    record = {**case, **patch}
                    con.execute("INSERT INTO runtime_cases VALUES (?,?,?,?,?,?,?)",
                                (record["id"], "B", protocol, record["release_event"], permission,
                                 record["validation_id"], json.dumps(record)))
            self.assertEqual([c["id"] for c in retrieve(db, cap, projection, prior_releases=[previous])], ["allowed"])
            self.assertEqual(retrieve(db, cap, projection), [])
            with self.assertRaises(ValueError):
                retrieve(db, cap, {**projection, "terminal_rows_exposed_to_harness": 1})


if __name__ == "__main__":
    unittest.main()
