"""Replay the frozen R20 A-package projections through the existing SDK Harness."""
import argparse
from collections import defaultdict
from contextlib import redirect_stderr
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil

# Reuse the feature readers and path bootstrap of the existing local preparation tool.
from prepare_a_simulated import gas, gas_lookup, public
import numpy as np
from zhixun_engine.tasks.bearing.training import snapshot_feature_record
import contest_submission as submission
from baselines.model import Model
from offline_history_check import HostArtifact, HostRound, MockHost

R20_PROTOCOL_SHA256 = "8156c71a36c6582cd5e03da5bfd2623e6113ac63043606cf17aa121f2e778857"
MODES = {"high_utilization": "default_fit_start", "official_rhythm": "control_fit_start"}
ARMS = {"A": "historical_f1", "B": "teammate_rmse", "C": "guarded_current"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def id_sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def encode(row):
    return json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode() + b"\n"


def checked_source(path, checksum):
    require(sha(path) == checksum, f"Frozen R20 digest mismatch: {path.name}")
    return path


class Protocol:
    def __init__(self, folder, mode, task, baseline, data):
        self.folder, self.mode, self.task, self.data = folder, mode, task, data
        protocol_path = folder / "r20_data_protocol.json"
        self.protocol_sha = R20_PROTOCOL_SHA256
        protocol = json.loads(checked_source(protocol_path, self.protocol_sha).read_bytes())
        require(protocol["schema"] == "zhixun.r20-local-data-design/2"
                and protocol["scope"] == "A_SIMULATED" and protocol["round_count"] == 10,
                "Expected frozen R20 protocol v2")
        self.spec = protocol["task"][task]
        self.profile = self.spec["profiles"][mode]
        self.fit_at, self.valid_at = defaultdict(set), defaultdict(set)
        self.source, self.terminal, primary = {}, set(), set()
        manifest = checked_source(folder / self.spec["manifest"], self.spec["manifest_sha256"])
        with manifest.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                sid, group = row["sample_id"], row["source_group"]
                require(sid not in self.source, f"Duplicate R20 ID {sid}")
                self.source[sid] = group
                first_fit = row[MODES[mode]]
                valid_rounds = [int(r) for r in row["validation_rounds"].split(",") if r]
                if row["final_score"]:
                    require(not first_fit and not valid_rounds, f"Released terminal ID {sid}")
                    self.terminal.add(sid)
                    if row["final_score"] == "primary":
                        primary.add(sid)
                if first_fit:
                    start = int(first_fit)
                    require(1 <= start <= 10 and all(0 < r < start for r in valid_rounds),
                            f"Overlapping or unauthorized FIT release: {sid}")
                    self.fit_at[start].add(sid)
                for number in valid_rounds:
                    require(1 <= number <= 10, f"Invalid validation release: {sid}")
                    self.valid_at[number].add(sid)
        require(id_sha(primary) == self.spec["final_primary_id_sha256"]
                and len(primary) == self.spec["final_primary_rows"]
                and id_sha(self.terminal) == self.profile["final_id_sha256"]
                and len(self.terminal) == self.profile["final_rows"], "Terminal manifest mismatch")
        r1 = self.spec["R1"]
        self.package = baseline / r1["package"]
        self.checkpoint = checked_source(self.package / r1["checkpoint"], r1["checkpoint_sha256"])
        self.official = {
            "train": checked_source(self.package / r1["fit_src"], r1["train_sha256"]),
            "validation": checked_source(self.package / r1["eval_src"], r1["validation_sha256"]),
        }
        self.model = Model.load(self.checkpoint)
        require(self.model.meta["steps"] == r1["checkpoint_steps"], "Initial checkpoint step mismatch")
        self.rows, self.original_ids, self.source_files = {}, {}, {}
        for role, path in self.official.items():
            self.original_ids[role] = set()
            with path.open("rb") as handle:
                for line in handle:
                    sid = json.loads(line)["id"]
                    require(sid not in self.rows, f"Duplicate official projection ID {sid}")
                    self.rows[sid] = line
                    self.original_ids[role].add(sid)
        self.fit, self.valid_union = set(), set()
        self.next_round = 1

    def raw(self, relative):
        if relative not in self.source_files:
            self.source_files[relative] = checked_source(
                self.data / relative, self.spec["raw_source_sha256"][relative])
        return self.source_files[relative]

    def acquire(self, ids):
        groups = defaultdict(set)
        for sid in ids - self.rows.keys():
            groups[self.source[sid]].add(sid)
        require(not ids & self.terminal, "Terminal ID in development projection")
        if self.task == "A":
            mapping = {int(k): self.model.meta["classes"].index(v)
                       for k, v in self.spec["class_mapping"].items()}
            require(mapping == gas_lookup(self.data, public(self.official["train"], self.model, "A")),
                    "Gas class mapping differs from the official projection")
            for group, wanted in groups.items():
                batch = int(group.removeprefix("batch"))
                self.raw(self.spec["source_mapping"].format(batch))
                row_ids, x, labels, _ = gas(self.data, batch, mapping)
                for index, (sid, features, label) in enumerate(zip(row_ids, x, labels, strict=True), 1):
                    if sid in wanted:
                        self.rows[sid] = encode({"id": sid, "inputs": {"features": features.tolist()},
                            "answer": self.model.meta["classes"][label],
                            "meta": {"source_batch": batch, "source_index": index}})
        elif self.task == "B":
            for group, wanted in groups.items():
                spec = self.spec["source_mapping"][group]
                require(len(list((self.data / spec["path"]).glob("*.csv"))) == spec["count"],
                        f"B bearing source length mismatch: {group}")
                for sid in wanted:
                    index = int(sid.rsplit("_s", 1)[1])
                    relative = f"{spec['path']}/{index}.csv"
                    self.rows[sid] = encode({"id": sid, "inputs": snapshot_feature_record(self.data / relative),
                        "answer": spec["count"] - index,
                        "meta": {"bearing": group, "snapshot": index, "source": relative}})
        elif groups:
            by_file = defaultdict(dict)
            for group, wanted in groups.items():
                fd, split, unit = group.split("/")
                by_file[fd, split][int(unit)] = wanted
            for (fd, split), units in by_file.items():
                relative = f"CMAPSSData/{split}_{fd}.txt"
                key = fd, split
                if key not in self.source_files:
                    self.source_files[key] = np.loadtxt(self.raw(relative))
                rows = self.source_files[key]
                if split == "test":
                    labels_path = self.raw(f"CMAPSSData/RUL_{fd}.txt")
                    labels = np.loadtxt(labels_path, ndmin=1)
                for unit, wanted in units.items():
                    trajectory = rows[rows[:, 0] == unit]
                    for values in trajectory:
                        cycle = int(values[1])
                        sid = f"{fd.lower()}_{split}_u{unit:04d}_c{cycle:05d}"
                        if sid in wanted:
                            endpoint = int(labels[unit - 1]) if split == "test" else 0
                            self.rows[sid] = encode({"id": sid, "inputs": {"settings": values[2:5].tolist(),
                                "sensors": values[5:26].tolist()},
                                "answer": endpoint + int(trajectory[-1, 1]) - cycle,
                                "meta": {"source_subset": fd, "source_split": split, "unit": unit,
                                         "cycle": cycle, "window_size": 1}})
        require(ids <= self.rows.keys(), f"Missing authorized {self.task} source rows")

    def project(self, number, output):
        require(number == self.next_round <= 10, "R20 must release rounds in sequence")
        new, valid = self.fit_at[number], self.valid_at[number]
        fit = self.fit | new
        valid_union = self.valid_union | valid
        frozen = self.profile["rounds"][number - 1]
        require(frozen["round"] == number and not fit & valid, "Invalid round or simultaneous FIT/validation")
        require(not (fit | valid) & self.terminal, "Terminal row in development")
        for key, ids, count in (("new_fit", new, "new_fit_rows"), ("fit", fit, "cumulative_fit_rows"),
                                ("valid", valid, "validation_rows")):
            require(id_sha(ids) == frozen[f"{key}_id_sha256"] and len(ids) == frozen[count],
                    f"{self.task} R{number} {key} differs from frozen R20")
        require(len(valid_union) == frozen["validation_union_to_date"], "Validation union size mismatch")
        if number == 10:
            require(id_sha(valid_union) == self.profile["validation_union_id_sha256"],
                    "Final validation union digest mismatch")
        censored = {}
        if self.task == "C":
            censored_ids = [sid for sid in new if self.source[sid].split("/")[1] == "test"]
            expected = self.spec["censored_projection_check"]["rounds"].get(str(number), {})
            if self.mode == "high_utilization":
                require(len(censored_ids) == expected.get("rows", 0)
                        and len({self.source[sid] for sid in censored_ids}) == expected.get("units", 0),
                        "C censored release differs from R20")
            censored = {"censored_new_fit_rows": len(censored_ids),
                        "censored_new_fit_engines": len({self.source[sid] for sid in censored_ids})}
        self.acquire(fit | valid)
        output.mkdir(parents=True)
        paths = {}
        for role, ids in (("train", fit), ("validation", valid)):
            if ids == self.original_ids[role]:
                paths[role] = self.official[role]
            else:
                paths[role] = output / f"{role}.jsonl"
                with paths[role].open("wb") as handle:
                    handle.writelines(self.rows[sid] for sid in sorted(ids))
        evidence = {**frozen, **censored, "scope": "A_SIMULATED", "profile": self.mode,
                    "protocol_sha256": self.protocol_sha, "terminal_rows_exposed_to_harness": 0,
                    "train_file_sha256": sha(paths["train"]), "validation_file_sha256": sha(paths["validation"])}
        self.fit, self.valid_union = fit, valid_union
        self.next_round += 1
        return paths, evidence


class ReplayHost(MockHost):
    def __init__(self, protocol, root):
        super().__init__(package=protocol.package, scratch=root, classes=protocol.model.meta["classes"])
        self.history = []
        self.task = protocol.task
        directory = root / "initial"
        directory.mkdir()
        shutil.copyfile(protocol.checkpoint, directory / "checkpoint.npz")
        descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                      "predict_argv": list(submission.PREDICT_ARGV)}
        self.parent_id = f"r20-{self.task}-initial"
        self.artifacts[self.parent_id] = HostArtifact(self.parent_id, directory, descriptor)


class ReplayRound(HostRound):
    def history(self):
        return list(self.host.history)

    def model(self, messages, **options):
        # The existing rule gate still decides admissibility. A replay receipt is
        # synthetic and cannot be confused with an actual model invocation.
        self._reply = "PROMOTE" if '{"action":"PROMOTE"}' in messages[-1]["content"] else "KEEP"
        return super().model(messages, **options)


def replay(protocol, root):
    root.mkdir()
    work = root / "work"
    work.mkdir()
    host = ReplayHost(protocol, root)
    os.environ.update(CONTEST_WORK=str(work), CONTEST_TRIAL2="1", CONTEST_TRAINING_POLICY="legacy",
                      CONTEST_GAS_HISTORY="off", CONTEST_AUX_MODE="off")
    os.environ[f"CONTEST_R19_ARM_{protocol.task}"] = ARMS[protocol.task]
    with (root / "rounds.jsonl").open("xb") as results, (root / "events.jsonl").open("x", encoding="utf-8") as events:
        for number in range(1, 11):
            directory = root / f"projection-{number:02d}"
            paths, evidence = protocol.project(number, directory)
            rnd = ReplayRound(host, round_index=number, parent_artifact=host.artifacts[host.parent_id],
                train_path=paths["train"], validation_path=paths["validation"],
                state_source=host.state_source(number), reply="KEEP", call_prefix=f"r20-{protocol.task}")
            rnd.dataset_key = protocol.task
            rnd.task = {"task": protocol.model.meta["task"]}
            rnd.r20_projection = evidence
            with redirect_stderr(events):
                submission.train(rnd)
            require(len(rnd.finish_calls) == 1 and rnd.state_saved is not None, "Round did not finish")
            finish = rnd.finish_calls[0]
            expected = [row["id"] for row in host.history]
            require(finish["history_ids"] == expected, "Official reference list differs from host history")
            decision = json.loads((rnd.state_saved / f"{protocol.task}-r{number:02d}/decision.json").read_bytes())
            require(decision["experiment"]["hypothesis"] == finish["hypothesis"]
                    and decision["experiment"]["change_summary"] == finish["change_summary"],
                    "Final report differs from saved experiment")
            require(rnd.submission is not None,
                    f"{protocol.task} R{number} fixed-policy continuation did not produce a candidate: {decision['reason']}")
            for role in ("train", "validation"):
                require(decision["projection"][f"{role}_sha256"] == "sha256:" + evidence[f"{role}_file_sha256"],
                        f"Harness consumed a different {role} projection")
            require(rnd.submission["hypothesis"] == finish["hypothesis"]
                    and rnd.submission["change_summary"] == decision["experiment"]["candidate_change_summary"],
                    "Candidate report differs from saved experiment")
            require(decision["lineage"]["continuation"]["passed"] is True, "Continuation failed")
            if number > 1:
                require(decision["lineage"]["inheritance"]["status"] == submission.lineage.MATCH, "Parent inheritance failed")
            host.parent_id = finish["selected_artifact_id"]
            host.state_sources[number + 1] = rnd.state_saved
            host.history.append({"id": f"r20-{protocol.task}-r{number:02d}", "round": number,
                                 "accepted": True, **finish})
            results.write(encode({"evidence": evidence, "finish": finish, "decision": decision,
                                  "candidate_request": rnd.submission, "ack": "LOCAL_HOST_STUB_ACCEPTED"}))
            results.flush()
            for path in paths.values():
                if path.parent == directory:
                    path.unlink()
            directory.rmdir()
            print(f"{protocol.task} R{number}: {evidence['cumulative_fit_rows']} FIT / "
                  f"{evidence['validation_rows']} validation; {len(expected)} prior refs; "
                  f"{decision['experiment']['selection_action']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-dir", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--mode", choices=MODES, default="high_utilization")
    parser.add_argument("--tasks", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--projections-only", action="store_true", help="verify releases without fitting")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for dataset in args.tasks:
        protocol = Protocol(args.protocol_dir, args.mode, dataset, args.baseline, args.data)
        root = args.output / dataset
        if not args.projections_only:
            replay(protocol, root)
            continue
        root.mkdir()
        with (root / "projections.jsonl").open("xb") as output:
            for number in range(1, 11):
                directory = root / f"projection-{number:02d}"
                paths, evidence = protocol.project(number, directory)
                output.write(encode(evidence))
                output.flush()
                for path in paths.values():
                    if path.parent == directory:
                        path.unlink()
                directory.rmdir()


if __name__ == "__main__":
    main()
