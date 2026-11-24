"""Read the R32 audited method cards and legally released case evidence."""
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

PROTOCOL = "8156c71a36c6582cd5e03da5bfd2623e6113ac63043606cf17aa121f2e778857"


def retrieve(db, cap, projection, *, prior_releases=(), limit=5):
    if not 1 <= limit <= 20:
        raise ValueError("Invalid retrieval size")
    task, event = cap["dataset"], cap["round"]
    contract = cap["features"]["id"]
    families = set(cap["registry"]["planner"]) - cap["unavailable"].keys()
    valid_groups = set(projection["validation_groups"])
    if (projection["round"] != event or projection["protocol_sha256"] != PROTOCOL
            or projection["profile"] != "high_utilization" or projection.get("terminal_rows_exposed_to_harness") != 0
            or not valid_groups):
        raise ValueError("Unverified R20 release")
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)) as con:
        case_exists = con.execute("SELECT 1 FROM sqlite_master WHERE name='runtime_cases'").fetchone()
        cases = (_find_cases(con, cap, projection, families, valid_groups, prior_releases)[:limit - 1]
                 if case_exists else [])
        rows = con.execute(
            """SELECT id, topic, polarity, statement, condition, family, min_event, source
               FROM runtime_methods WHERE task IN (?, 'common') ORDER BY priority, id""", (task,))
        result = []
        for key, topic, polarity, statement, condition, family, minimum, source in rows:
            if not source or type(minimum) is not int or minimum > event or (family and family not in families):
                continue
            result.append({"id": key, "topic": topic, "polarity": polarity, "statement": statement,
                           "condition": condition, "scope": "method_only", "feature_contract": contract})
            if len(result) == limit - len(cases):
                break
    return result + cases


def _find_cases(con, cap, projection, families, groups, prior_releases):
    task, event = cap["dataset"], cap["round"]
    rows = con.execute("""SELECT evidence_json FROM runtime_cases
        WHERE task=? AND protocol=? AND release_event < ?
          AND permission='public_development_aggregate' AND validation_id<>? ORDER BY id""",
        (task, PROTOCOL, event, projection["valid_id_sha256"]))
    releases = {row["round"]: row for row in prior_releases if row["round"] < event}
    ranked = []
    for (payload,) in rows:
        case = json.loads(payload)
        released = releases.get(case["release_event"])
        if (not released or case["fit_id"] != released["fit_id_sha256"]
                or case["validation_id"] != released["valid_id_sha256"]
                or case["validation_groups"] != released["validation_groups"]):
            continue
        coverage = set(case["validation_groups"]) & groups
        if not coverage or case["family"] not in families or case["feature_contract"] != cap["features"]["id"]:
            continue
        priority = (-len(coverage), -case["release_event"], case["id"])
        ranked.append((priority, case))
    matches = []
    # Include the two outcome directions when both are available.
    for _, case in sorted(ranked):
        if any(row["promoted"] == case["promoted"] for row in matches):
            continue
        matches.append({k: case[k] for k in ("id", "release_event", "family", "sampling", "comparison",
                                               "promoted", "guard_reason", "work", "feature_contract")})
        if len(matches) == 2:
            break
    return matches


def build_methods(con):
    con.execute("""CREATE TABLE runtime_methods (
        id TEXT PRIMARY KEY, task TEXT, priority INTEGER, topic TEXT, polarity TEXT,
        statement TEXT, condition TEXT, family TEXT, min_event INTEGER, source TEXT NOT NULL)""")
    cards = [
        ("A", "sampling", "positive", "Test a bounded minority-class quota against natural sampling on the same parent and release. Judge fixed-six F1 and supported class recall.",
         "Authorized FIT has examples from the affected class and validation has enough class support.", "mlp", "kb-A-012"),
        ("A", "replay", "boundary", "Limit older-batch exposure when testing replay. Check both vulnerable-class recall and the newest batch. A historical recipe is a hypothesis.",
         "Batch provenance and all replay rows are available from the authorized FIT release.", "mlp", "kb-A-016,kb-A-017"),
        ("A", "fusion", "negative", "Check paired error complementarity before testing a blend. A high incumbent score or a different model family does not establish useful error diversity.",
         "The tool menu permits a blend and both predictors use the current feature contract.", "extra_trees", "kb-A-005,kb-A-022"),
        ("B", "sampling", "positive", "Compare device-balanced and natural resampling at equal draw count and update budget. Report both pooled RMSE and per-device risk, including supported long-life cases.",
         "Authorized FIT has device identifiers and sufficient device coverage.", "mlp", "kb-B-008,kb-B-010"),
        ("B", "fusion", "boundary", "A square-root target ensemble is an auxiliary challenger. Back-transform to minutes before scoring and keep the incumbent when the device guard fails.",
         "Auxiliary budget exists and the adapter can verify its incumbent blend.", "mlp_sqrt_ens3", "kb-B-015,kb-B-016"),
        ("B", "adaptation", "negative", "A single affine scale may trade one device or condition against another. Inspect signed error by supported condition and life stage before proposing a calibration.",
         "Evaluation contains meaningful condition and life-stage support.", "mlp", "kb-B-004,kb-B-005"),
        ("C", "adaptation", "positive", "Compare condition-aware models against the same parent. Fit a condition representation on authorized FIT and disaggregate validation by FD and stage.",
         "Settings are available at inference and the feature contract supports the candidate.", "", "kb-C-004,kb-C-006"),
        ("C", "risk", "negative", "A reduction in MAE can accompany deterioration in NASA score. Check RMSE, NASA score and signed overestimation before selecting an action.",
         "Use identical validation units, score definitions and prediction alignment.", "mlp", "kb-C-009"),
        ("C", "architecture", "boundary", "Treat a condition-aware tree as an auxiliary hypothesis. Carry over the actual in-service predictor as reference, and confirm the selected adapter and fallback both load.",
         "The current registry offers the family and the runtime has the required inputs.", "", "kb-H-033"),
        ("common", "evaluation", "boundary", "Separate candidate, eligible candidate and deployed predictor. Score the deployed artifact on the same validation projection after the gate.",
         "Use immutable parent, projection and artifact identities.", "", "kb-H-037,kb-H-040"),
        ("common", "budget", "boundary", "A rejected candidate can support a distinct next hypothesis. Check the failed guard, cost and remaining work before either retrying or stopping.",
         "Only use completed current feedback for a sequential revision.", "", "kb-H-040"),
    ]
    known = {key for key, in con.execute("SELECT id FROM knowledge_items")}
    for pos, (task, topic, polarity, statement, condition, family, source) in enumerate(cards):
        if not set(source.split(",")) <= known:
            raise ValueError(source)
        con.execute("INSERT INTO runtime_methods VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (f"p1-method-{pos + 1:02d}", task, pos, topic, polarity, statement,
                     condition, family, 1, source))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cases", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output exists")
    with closing(sqlite3.connect(args.source.resolve().as_uri() + "?mode=ro", uri=True)) as source:
        with closing(sqlite3.connect(args.output)) as target, target:
            source.backup(target)
            build_methods(target)
            if args.cases:
                target.execute("""CREATE TABLE runtime_cases (
                    id TEXT PRIMARY KEY, task TEXT, protocol TEXT, release_event INTEGER,
                    permission TEXT, validation_id TEXT, evidence_json TEXT NOT NULL)""")
                with args.cases.open(encoding="utf8") as handle:
                    for raw in handle:
                        row = json.loads(raw)
                        target.execute("INSERT INTO runtime_cases VALUES (?,?,?,?,?,?,?)",
                                       (row["id"], row["task"], row["protocol"], row["release_event"],
                                        row["permission"], row["validation_id"], raw))

            target.execute("""CREATE VIEW runtime_quarantined_legacy AS
                SELECT id, 'unknown_release_or_permission' AS reason FROM knowledge_items""")
            assert target.execute("PRAGMA integrity_check").fetchone() == ("ok",)


if __name__ == "__main__":
    main()
