"""Task-specific executors for the R15 A-package development replay."""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict
from pathlib import Path

import numpy as np

from paired_bc_development import candidate, report, sdk_predict
from r14_iterations import BASE_CONFIG, digest, read_json
from baselines.model import Model
from zhixun_engine.harness.live_stream import ArmModel, ArmPrediction
from zhixun_engine.tasks.gas.round6 import Round6GasDriver
from zhixun_engine.tasks.regression_stream_source import BearingLiveSource, EngineLiveSource

ANSWER = re.compile(rb'"answer"\s*:\s*-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?')
BEARING_DEVICES = ("Bearing2_1", "Bearing3_1", "Bearing3_2", "Bearing3_3", "Bearing3_4")
BEARING_OLD = ("Bearing1_3", "Bearing2_2", "Bearing2_3")


class BearingDevelopmentSource(BearingLiveSource):
    kind = "bearing_verified_extracted_development"

    def __init__(self, facts, **kwargs):
        super().__init__(**kwargs)
        self._facts = facts

    def list_events_unmarked(self):
        rows = []
        for order, name in enumerate(BEARING_DEVICES, 1):
            rows.append(self.spec(name, order, "dev_stream"))
        return rows + [self.spec(name, 0, "historical_gate") for name in BEARING_OLD]

    @staticmethod
    def spec(name, order, role):
        domain = "40Hz" if name.startswith("Bearing3") else (
            "37.5Hz" if name.startswith("Bearing2") else "35Hz")
        return {"event_id": name, "unit_id": name, "arrival_order": order, "role": role,
                "meta": {"bearing": name, "domain": domain}}

    def list_events(self):
        with self.audit_log.use_phase("startup"):
            self._mark(unit_id="__manifest__", operation="list_events", opened=False)
        return self.list_events_unmarked()

    def _read_public_unit(self, split, bearing, with_labels):
        # The extracted participants' public JSONL has co-located features and
        # labels. Mask answer tokens before JSON parsing outside released rows.
        split = "validation" if bearing == "Bearing3_4" else "train"
        path = self._jsonl_path(split)
        ids, features, labels, snapshots = [], [], [], []
        hasher = hashlib.sha256()
        with path.open("rb") as stream:
            for line in stream:
                hasher.update(line)
                if not line.strip():
                    continue
                masked, count = ANSWER.subn(b'"answer":null', line)
                if count != 1:
                    raise ValueError("Unexpected B public answer format")
                row = json.loads(masked)
                if row["meta"]["bearing"] != bearing:
                    continue
                ids.append(str(row["id"]))
                features.append(self._flatten(row["inputs"]))
                snapshots.append(int(row["meta"]["snapshot"]))
                if with_labels:
                    labels.append(float(json.loads(line)["answer"]))
        actual = hasher.hexdigest()
        if actual != self._facts[split]["sha256"] or not ids:
            raise ValueError("B public source changed or registered device missing")
        return {"sample_ids": ids, "features": features, "labels": labels,
                "snapshots": snapshots, "file_sha256": actual, "path": str(path)}

    def load_init_fit(self):
        rows = []
        with self.audit_log.use_phase("load"):
            for name in ("Bearing1_1", "Bearing1_2"):
                data = self._read_public_unit("train", name, with_labels=True)
                self._mark(unit_id=name, operation="open_init_fit", opened=True,
                           parsed_label=True, file_sha256=data["file_sha256"], path=data["path"])
                rows.extend({"sample_id": sid, "features": x, "label": y, "group": name}
                            for sid, x, y in zip(data["sample_ids"], data["features"], data["labels"]))
        return {"init_fit": rows}


class EngineDevelopmentSource(EngineLiveSource):
    kind = "engine_verified_raw_development"

    def __init__(self, facts, raw_hashes, **kwargs):
        super().__init__(**kwargs)
        self._facts = facts
        self.raw_hashes = raw_hashes

    def _parse_units(self, subset, units):
        result = super()._parse_units(subset, units)
        if result["file_sha256"] != self.raw_hashes[subset]:
            raise ValueError(f"C raw training provenance mismatch for {subset}")
        for rows in result["table"].values():
            if any(expected != row[0] for expected, row in enumerate(rows, 1)):
                raise ValueError("C training trajectory cycles must be consecutive")
        return result


def extracted_facts(repo, baseline, task):
    manifest = repo / "configs/m0/manifest.v1.json"
    spec = read_json(manifest)["tasks"][task]
    package = baseline / Path(spec["zip_name"]).stem
    facts = {"feature_paths": spec["feature_paths"]}
    for key in ("checkpoint", "train", "validation") if task == "B" else ("checkpoint",):
        entry = spec["files"][key]
        path = package / entry["member"]
        actual = digest(path)
        if actual != entry["sha256"].removeprefix("sha256:"):
            raise ValueError(f"Manifest mismatch for extracted {task} {key}")
        facts[key] = {"path": str(path), "sha256": actual}
    provenance = {"scope": "A_SIMULATED", "manifest_sha256": digest(manifest),
                  "zip_present": (baseline / spec["zip_name"]).is_file(),
                  "verified_members": {key: val for key, val in facts.items() if key != "feature_paths"}}
    return facts, provenance


class RegressionExecutor:
    def __init__(self, task, settings, repo, baseline, raw, root, raw_hashes):
        self.task, self.settings = task, settings
        facts, self.provenance = extracted_facts(repo, baseline, task)
        if task == "B":
            self.source = BearingDevelopmentSource(facts, baseline_root=baseline, data_root=raw)
            self.recipes = {"replay": "uniform replay with matched updates",
                            "conservative": "uniform replay at half learning rate",
                            "anchor": "uniform replay with parent prediction anchoring"}
            self.unit = "minutes"
        else:
            self.source = EngineDevelopmentSource(facts, raw_hashes, baseline_root=baseline, data_root=raw)
            self.provenance["verified_train_hash_allowlist"] = raw_hashes
            self.recipes = {"replay": "uniform replay with matched updates",
                            "conservative": "uniform replay at half learning rate",
                            "recent": "half most recent release and half historical replay"}
            self.unit = "cycles"
        checkpoint = Path(facts["checkpoint"]["path"])
        model = Model.load(checkpoint)
        if model.meta["paths"] != facts["feature_paths"] or model.meta["task"] != "regression":
            raise ValueError("Regression checkpoint schema mismatch")
        self.initial = ArmModel(arm_id="initial", artifact_path=str(checkpoint),
                                sha256=facts["checkpoint"]["sha256"], digests={},
                                meta={"steps": model.meta["steps"], "epochs": model.meta["epochs"]})
        loaded = self.source.load_init_fit()
        self.init = loaded["init_fit"]
        if task == "C":
            rows = loaded["validation"]
            self.initial_validation = {
                "sample_ids": [row["sample_id"] for row in rows],
                "features": [row["features"] for row in rows],
                "labels": [row["label"] for row in rows],
                "groups": [row["group"] for row in rows],
            }
        self.gates = {}
        self.root = root
        self.sdk_checked = set()
        self.metric = "rmse"
        self.reverse = False

    def events(self):
        return [row for row in self.source.list_events() if row["role"] == "dev_stream"]

    def gate_specs(self):
        return [row for row in self.source.list_events() if row["role"] != "dev_stream"]

    def domain(self, spec):
        return spec["meta"].get("domain") or spec["meta"]["subset"]

    def predict(self, model, event, scratch):
        matrix = np.asarray(event["features"])
        if digest(model.artifact_path) != model.sha256:
            raise ValueError("Regression checkpoint changed before prediction")
        fitted = Model.load(model.artifact_path)
        values = fitted.predict(matrix)
        if model.sha256 not in self.sdk_checked:
            from zhixun_engine.tasks.regression_stream_driver import build_inputs

            value = sdk_predict(Path(model.artifact_path), self.task, "regression",
                                build_inputs(fitted.meta["paths"], matrix[0]))["value"]
            if not np.isclose(value, values[0], rtol=0, atol=1e-9):
                raise ValueError("SDK forward differs from the CPU baseline")
            self.sdk_checked.add(model.sha256)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite regression predictions")
        return ArmPrediction(task_type="regression", values=values.tolist(), unit=self.unit)

    def score(self, prediction, event):
        target, values = np.asarray(event["labels"]), np.asarray(prediction.values)
        metrics = report(target, values)
        metrics["bias"] = float(np.mean(values - target))
        groups = np.asarray(event.get("groups") or [event.get("bearing")] * len(target))
        metrics["groups"] = {str(group): report(target[groups == group], values[groups == group])
                             for group in np.unique(groups)}
        if self.task == "C":
            metrics["stages"] = {stage: report(target[mask], values[mask]) for stage, mask in
                                 (("short", target < 30), ("mid", (target >= 30) & (target < 100)),
                                  ("long", target >= 100)) if mask.any()}
        elif self.task == "B":
            metrics["stages"] = {stage: report(target[mask], values[mask]) for stage, mask in
                                 (("late_lt30min", target < 30),
                                  ("mid_30to119min", (target >= 30) & (target < 120)),
                                  ("early_ge120min", target >= 120)) if mask.any()}
        return metrics

    def diagnose(self, event, baseline):
        matrix = np.asarray(event["features"])
        normalizer = Model.load(self.initial.artifact_path)
        z = (matrix - normalizer.mean) / normalizer.scale
        return {"n": baseline["n"], "rmse": round(baseline["rmse"], 3),
                "device": event.get("bearing"),
                "bias": round(baseline["bias"], 3),
                "over_p95": round(baseline["over_p95"] or 0, 3),
                "feature_z_gt_4": round(float(np.mean(np.abs(z) > 4)), 4),
                "stage": {key: round(value["rmse"], 3) for key, value in baseline.get("stages", {}).items()},
                "device_rmse_range": [round(fn(row["rmse"] for row in baseline["groups"].values()), 3)
                                      for fn in (min, max)]}

    def primary(self, metrics):
        return metrics[self.metric]

    def risk(self, old, new, limit):
        return new["rmse"] <= old["rmse"] * (1 + limit) + 1e-9

    def checks(self, scores, support, elapsed):
        old, new = scores["current"]
        relative = self.settings["old_rmse_relative_limit"]
        checks = {"support": new["n"] >= 100, "overall_improved": new["rmse"] < old["rmse"] * .995,
                  "fit_domain_observed": support,
                  "training_wall": elapsed <= self.settings["max_candidate_wall_seconds"]}
        for key, stats in old["groups"].items():
            checks[f"current:{key}"] = self.risk(stats, new["groups"][key], relative)
        for name, (old_gate, new_gate) in scores["gates"].items():
            checks[name] = self.risk(old_gate, new_gate, relative)
            if self.task == "B":
                for group, stats in old_gate["groups"].items():
                    checks[f"{name}:{group}"] = self.risk(stats, new_gate["groups"][group], relative)
        if self.task == "C":
            for name, (before, after) in {"current": (old, new), **scores["gates"]}.items():
                short = before["stages"].get("short")
                checks[f"{name}:short_lt30"] = bool(
                    short and self.risk(short, after["stages"]["short"], 0))
        return checks

    def train(self, parent, preset, fit_events, directory):
        directory.mkdir()
        x, y, ids, recent = [], [], [], []
        for row in self.init:
            x.append(row["features"])
            y.append(row["label"])
            ids.append(row["sample_id"])
            recent.append(False)
        for index, event in enumerate(fit_events):
            x.extend(event["features"])
            y.extend(event["labels"])
            ids.extend(event["sample_ids"])
            recent.extend([index == len(fit_events) - 1] * len(event["labels"]))
        path = directory / "checkpoint.npz"
        if digest(parent.artifact_path) != parent.sha256:
            raise ValueError("Regression parent changed before training")
        fitted, detail = candidate(Path(parent.artifact_path), path, np.asarray(x), np.asarray(y),
                                   np.asarray(ids), self.settings["steps"],
                                   self.settings["lr"] * (.5 if preset == "conservative" else 1),
                                   "E3" if preset in ("anchor", "recent") else "E2",
                                   self.task, np.asarray(recent))
        model = ArmModel(arm_id=directory.parent.name, artifact_path=str(path),
                         sha256=detail["checkpoint_sha256"], digests={"parent_sha256": parent.sha256},
                         meta={"steps": fitted.meta["steps"], "epochs": fitted.meta["epochs"]})
        return model, detail

    def aggregate(self, parts):
        grouped = {}
        for domain in sorted({domain for domain, _, _ in parts}):
            selected = [(target, pred) for key, target, pred in parts if key == domain]
            grouped[domain] = report(np.concatenate([row[0] for row in selected]),
                                     np.concatenate([row[1].values for row in selected]))
        target = np.concatenate([target for _, target, _ in parts])
        pred = np.concatenate([pred.values for _, _, pred in parts])
        result = {"overall": report(target, pred), "by_domain": grouped}
        if self.task == "C":
            result["short_lt30"] = report(target[target < 30], pred[target < 30])
        return result


class GasExecutor:
    metric = "macro_f1_fixed6"
    reverse = True

    def __init__(self, settings, baseline, raw, root):
        self.settings = settings
        self.config = read_json(BASE_CONFIG)
        self.driver = Round6GasDriver(config=self.config, baseline_root=baseline)
        self.source = self.driver.build_source(config=self.config, data_root=raw, baseline_root=baseline)
        self.initial = self.driver.initial_arms(config=self.config, baseline_root=baseline,
                                                out_dir=root / "parents")["E2"]
        self.init = self.source.load_init_fit()
        self.driver._init_payload = self.init
        self.provenance = {"scope": "A_SIMULATED", "gas_config": digest(BASE_CONFIG),
                           "init_units": self.init["unit_file_sha256"]}
        self.presets = {row["preset_id"]: {**row, "epochs": settings["epochs"]}
                        for row in self.config["fit_rule"]["presets"]}
        self.recipes = {key: key for key in self.presets}

    def events(self):
        return [row for row in self.source.list_events() if row["role"] == "dev_stream"]

    def gate_specs(self):
        return []

    def old_gate(self):
        rows = self.init["init_fit"]
        return {"historical_fit_retention_only": {
            "sample_ids": [row["sample_id"] for row in rows],
            "features": [row["features"] for row in rows], "labels": [row["label"] for row in rows]}}

    def domain(self, spec):
        return spec["unit_id"]

    def predict(self, model, event, scratch):
        return self.driver.predict(model=model, features=event["features"],
                                   sample_ids=event["sample_ids"], scratch_dir=scratch)

    def score(self, prediction, event):
        return self.driver.score(prediction=prediction, labels=event["labels"], set_name="r15")

    def diagnose(self, event, metrics):
        return {"n": len(event["labels"]), "macro_f1": round(metrics[self.metric], 4),
                "class4": {key: metrics["classes"]["4"][key] for key in ("support", "recall", "precision")}}

    def primary(self, metrics):
        return metrics[self.metric]

    def checks(self, scores, support, elapsed):
        old, new = scores["current"]
        verdict = self.driver.gate(candidate=new, incumbent=old, static=old,
                                   support={}, gate_rule=self.config["gate_rule"])
        checks = {row["id"]: row["satisfied"] for row in verdict.detail["conditions"]}
        for name, (before, after) in scores["gates"].items():
            checks[name] = (after[self.metric] >= before[self.metric] - self.settings["old_macro_f1_drop"]
                            and after["recall_c4"] >= before["recall_c4"] - self.settings["old_class4_recall_drop"])
        checks["training_wall"] = elapsed <= self.settings["max_candidate_wall_seconds"]
        return checks

    def train(self, parent, preset, fit_events, directory):
        samples = self.driver.build_fit_samples(init_fit={},
                                                released={row["event_id"]: row for row in fit_events},
                                                fit_rule=self.config["fit_rule"])
        detail = self.driver.train_candidate(base=parent, fit_samples=samples,
                                             preset=self.presets[preset], out_dir=directory,
                                             candidate_id=directory.parent.name,
                                             round_index=fit_events[-1]["arrival_order"] + 1)
        return self.driver.artifact_from_candidate(detail), asdict(detail)

    def aggregate(self, parts):
        values = [value for _, _, pred in parts for value in pred.values]
        probabilities = [row for _, _, pred in parts for row in pred.probabilities]
        pred = ArmPrediction(task_type="classification", values=values, probabilities=probabilities)
        return {"overall": self.score(pred, {"labels": np.concatenate([labels for _, labels, _ in parts])})}
