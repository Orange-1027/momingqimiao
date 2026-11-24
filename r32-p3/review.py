"""Attach metric and reviewer receipts without modifying sealed experiment bundles."""
import argparse
from contextlib import closing
from pathlib import Path

import ledger as l


def attach_swanlab(db, doc):
    data = l.load(doc)
    status = data["status"]
    l.require(status["run_status"] == "COMPLETED" and status.get("swanlab_run_id")
              and status.get("workspace") and status.get("project"), "Missing completed SwanLab run")
    identity = "/".join(status[k] for k in ("workspace", "project", "swanlab_run_id"))
    with closing(l.connect(db, None)) as con, con:
        con.execute("""CREATE TABLE IF NOT EXISTS p3_swanlab_links (
            id TEXT NOT NULL REFERENCES p3_experiments(id), run TEXT NOT NULL,
            step INTEGER NOT NULL, status_json TEXT NOT NULL, PRIMARY KEY(id, run))""")
        for row in data["links"]:
            require_present(con, row["bundle_id"])
            row_id, step = row["bundle_id"], row["step"]
            prior = con.execute("SELECT step FROM p3_swanlab_links WHERE id=? AND run=?", (row_id, identity)).fetchone()
            l.require(prior is None or prior[0] == step, "Conflicting SwanLab step")
            con.execute("INSERT OR IGNORE INTO p3_swanlab_links VALUES (?,?,?,?)",
                        (row_id, identity, step, l.canonical(status)))
    print(identity, len(data["links"]))


def require_present(con, experiment):
    l.require(con.execute("SELECT 1 FROM p3_experiments WHERE id=?", (experiment,)).fetchone(),
              f"Unknown imported experiment: {experiment}")


def review(db, doc):
    review = l.load(doc)
    for key in ("bundle_id", "reviewer", "technical_conclusion", "risk_boundary", "next_hypothesis"):
        l.require(isinstance(review.get(key), str) and review[key].strip(), f"Review field required: {key}")
    l.require(review.get("disposition") in ("development_only", "needs_evidence", "holdout_only", "rejected"),
              "Unsupported approval decision")
    checksum = l.sha(l.canonical(review).encode())
    with closing(l.connect(db, None)) as con, con:
        require_present(con, review["bundle_id"])
        con.execute("""CREATE TABLE IF NOT EXISTS p3_expert_reviews (
            review_sha256 TEXT PRIMARY KEY, id TEXT NOT NULL, recorded_at TEXT NOT NULL,
            disposition TEXT NOT NULL, review_json TEXT NOT NULL)""")
        con.execute("INSERT OR IGNORE INTO p3_expert_reviews VALUES (?,?,?,?,?)",
                    (checksum, review["bundle_id"], l.stamp(), review["disposition"], l.canonical(review)))
    print(checksum)


def isolation(db):
    with closing(l.connect(db, None)) as connection:
        return isolation_rows(connection)


def isolation_rows(connection):
    import json
    source_to_partitions = {}
    for (payload,) in connection.execute("SELECT data_json FROM p3_experiments"):
        bundle = json.loads(payload)
        plan = bundle["registration"]["plan"]
        keys = [(plan["task"], "source", source) for source in plan["source_groups"]]
        keys += [(plan["task"], "projection", plan["projection"][role]) for role in ("fit_id_sha256", "valid_id_sha256")]
        lineage = plan.get("lineage_group")
        keys.append((plan["task"], "lineage", l.canonical(lineage)))
        for key in keys:
            source_to_partitions.setdefault(key, set()).add(plan["partition"])
    return {"group_count": len(source_to_partitions),
            "conflicts": [{"group": key, "partitions": sorted(parts)}
                          for key, parts in sorted(source_to_partitions.items()) if len(parts) > 1]}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    subs = ap.add_subparsers(dest="command", required=True)
    for name in ("swanlab", "review", "isolation"):
        cmd = subs.add_parser(name)
        cmd.add_argument("--db", type=Path, required=True)
        if name != "isolation":
            cmd.add_argument("document", type=Path)
    args = ap.parse_args()
    if args.command == "swanlab":
        attach_swanlab(args.db, args.document)
    elif args.command == "review":
        review(args.db, args.document)
    else:
        result = isolation(args.db)
        print(l.canonical(result))
        return 1 if result["conflicts"] else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
