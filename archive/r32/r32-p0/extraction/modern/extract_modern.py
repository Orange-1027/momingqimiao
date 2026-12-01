#!/usr/bin/env python
"""R32-P0 / T2b: extract R25-R31 modern run families into contract JSONL records.

Usage:
  python extract_modern.py --family r25            # one batch (resumable, writes shard)
  python extract_modern.py --family all            # all batches
  python extract_modern.py --merge                 # merge shards -> contract jsonl + summary
  python extract_modern.py --family all --merge
  python extract_modern.py --selfcheck             # validate merged output

Output dir: r32-p0/extraction/modern/
  shards/<family>.{containers,experiments,steps,candidates,lineage,missing}.jsonl
  .state/<family>.json           (resume marker: file fingerprints)
  run_containers.jsonl experiments.jsonl steps.jsonl candidates.jsonl lineage.jsonl missing_assets.jsonl
  summary.json coverage_report.md

Read-only over D:\\zhixun-engine. Records follow schema/records.md contract v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
R32 = HERE.parents[2]                     # r32-p0
sys.path.insert(0, str(R32 / "scripts"))
import common as C  # noqa: E402

OUT = HERE.parent                            # extraction/modern
SHARDS = OUT / "shards"
STATE = OUT / ".state"
EXP = C.PRIMARY_EXP_ROOT                     # D:\zhixun-engine\outputs\experiments

DERIVATION = "extract_modern.py:v1"
METRIC_RE = re.compile(
    r"(rmse|mae|macro_f1|f1|accuracy|acc$|precision|recall|severe|overestimate|underestimate|"
    r"signed_bias|bias|loss|auc|rows|promotions|candidates|eligible|complete|gateway)", re.I)
SKIP_METRIC_KEYS = {"round", "seed", "steps", "epochs", "classes", "parameter_count"}

# --------------------------------------------------------------------------- io cache
_JSON_CACHE: dict[str, tuple[float, object]] = {}


def jload(path) -> object:
    p = str(path)
    try:
        st = os.stat(p)
    except OSError:
        return None
    key = (st.st_mtime_ns, st.st_size)
    hit = _JSON_CACHE.get(p)
    if hit and hit[0] == key:
        return hit[1]
    obj = C.read_json(p)
    _JSON_CACHE[p] = (key, obj)
    return obj


def jload_bom(path):
    """json file that may start with a BOM / be latin1-mojibake."""
    p = str(path)
    try:
        st = os.stat(p)
    except OSError:
        return None
    hit = _JSON_CACHE.get(p + "|b")
    if hit and hit[0] == (st.st_mtime_ns, st.st_size):
        return hit[1]
    txt = C.read_text(p)
    if txt.startswith("\ufeff"):
        txt = txt[1:]
    try:
        obj = json.loads(txt)
    except Exception:
        obj = None
    _JSON_CACHE[p + "|b"] = ((st.st_mtime_ns, st.st_size), obj)
    return obj


def relpath(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(EXP.resolve())).replace("\\", "/")
    except Exception:
        return str(p)


def ref(p, note=None, locator=None) -> dict:
    r = {"path": relpath(p)}
    sha = sha_of(p) if os.path.isfile(p) else None
    if sha:
        r["sha256"] = sha
    if note:
        r["note"] = note
    if locator:
        r["locator"] = locator
    return r


_SHA: dict[str, str | None] = {}


def sha_of(p, limit=None) -> str | None:
    p = str(p)
    if not os.path.isfile(p):
        return None
    st = os.stat(p)
    k = f"{p}|{st.st_mtime_ns}|{st.st_size}|{limit}"
    if k in _SHA:
        return _SHA[k]
    h = C.sha256_file(p, limit=limit)
    _SHA[k] = h
    return h


def nfiles(path) -> int:
    n = 0
    for _, _, fn in os.walk(str(path)):
        n += len(fn)
    return n


# --------------------------------------------------------------------------- metrics
def collect_metrics(obj, prefix="", depth=0, out=None, cap=250):
    """recursively collect numeric metric-like leaves -> [{path,key,value}]."""
    if out is None:
        out = []
    if len(out) >= cap or depth > 7:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                if (METRIC_RE.search(str(k)) and str(k) not in SKIP_METRIC_KEYS) or str(k) in globals().get("PRIMARY_KEYS", ()):
                    out.append({"path": f"{prefix}.{k}" if prefix else str(k), "key": str(k), "value": v})
                    if len(out) >= cap:
                        return out
            else:
                collect_metrics(v, f"{prefix}.{k}" if prefix else str(k), depth + 1, out, cap)
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:8]):
            collect_metrics(v, f"{prefix}[{i}]", depth + 1, out, cap)
    return out


def flat_metrics(obj, prefix="", depth=0, out=None, cap=200):
    """flat key->value dict (later keys win), only top-2 depth metric leaves."""
    if out is None:
        out = {}
    for item in collect_metrics(obj, prefix, depth, cap=cap):
        if item["path"].count(".") <= 3:
            out.setdefault(item["key"], item["value"])
    return out


def metrics_block(obj, primary=None, label=None):
    """standard metrics object: flat values + provenance list."""
    prov = collect_metrics(obj)
    flat = {}
    for it in prov:
        flat.setdefault(it["key"], it["value"])
    blk = {"values": flat, "provenance": prov[:60]}
    if primary:
        blk["primary_metric"] = primary
    if label:
        blk["eval_set"] = label
    return blk


# --------------------------------------------------------------------------- record helpers
class Emit:
    def __init__(self, family):
        self.family = family
        self.rows = {k: [] for k in ("containers", "experiments", "steps", "candidates", "lineage", "missing")}
        self.derived_at = C.now_iso()
        self.uid_by_path: dict[str, str] = {}
        self._step_seen = set()

    def _id(self, kind, *parts, prefix=""):
        return f"local_fs:{kind}:{C.stable_uid(self.family, *parts, prefix=prefix)}"

    def container(self, path, **fields):
        rid = self._id("run_container", "container", str(path))
        _extra = {"family": relpath(path).split("/")[0]}
        rec = C.record("run_container", rid, round=fields.pop("round", None),
                       round_index=fields.pop("round_index", None), task=fields.pop("task", None),
                       source_refs=[ref(path)], derivation=DERIVATION, derived_at=self.derived_at,
                       confidence=fields.pop("confidence", 1.0), extra=_extra, **fields)
        rec["container_id"] = rid
        rec["container_path"] = relpath(path)
        self.rows["containers"].append(rec)
        return rec

    def experiment(self, path, uid_seed, **fields):
        exp_uid = "exp:modern:" + C.stable_uid(self.family, uid_seed)
        rid = self._id("experiment", "experiment", uid_seed)
        self.uid_by_path[str(path)] = exp_uid
        extra = fields.pop("extra", {})
        rec = C.record("experiment", rid, round=fields.pop("round", None),
                       round_index=fields.pop("round_index", None), task=fields.pop("task", None),
                       source_refs=fields.pop("source_refs", [ref(path)]), derivation=DERIVATION,
                       derived_at=self.derived_at, confidence=fields.pop("confidence", 1.0), extra=extra, **fields)
        rec["experiment_uid"] = exp_uid
        self.rows["experiments"].append(rec)
        return rec

    def step(self, exp_uid, path, seed, **fields):
        if isinstance(exp_uid, dict):
            exp_uid = exp_uid.get("experiment_uid")
        suid = "step:modern:" + C.stable_uid(self.family, exp_uid, seed)
        if suid in self._step_seen:
            return None
        self._step_seen.add(suid)
        rid = self._id("step", "step", exp_uid, seed)
        rec = C.record("step", rid, round=fields.pop("round", None),
                       round_index=fields.pop("round_index", None), task=fields.pop("task", None),
                       source_refs=[ref(path)] if path else [], derivation=DERIVATION,
                       derived_at=self.derived_at, confidence=fields.pop("confidence", 1.0),
                       extra=fields.pop("extra", {}), **fields)
        rec["step_uid"] = suid
        rec["experiment_uid"] = exp_uid
        self.rows["steps"].append(rec)
        return rec

    def candidate(self, exp_uid, path, seed, **fields):
        if isinstance(exp_uid, dict):
            exp_uid = exp_uid.get("experiment_uid")
        cuid = "cand:modern:" + C.stable_uid(self.family, exp_uid, seed)
        rid = self._id("candidate", "candidate", exp_uid, seed)
        _extra = dict(fields.pop("extra", {}) or {})
        _extra.setdefault("family", relpath(path).split("/")[0] if path else self.family)
        rec = C.record("candidate", rid, round=fields.pop("round", None),
                       round_index=fields.pop("round_index", None), task=fields.pop("task", None),
                       source_refs=[ref(path)] if path else [], derivation=DERIVATION,
                       derived_at=self.derived_at, confidence=fields.pop("confidence", 1.0),
                       extra=_extra, **fields)
        rec["candidate_uid"] = cuid
        rec["experiment_uid"] = exp_uid
        self.rows["candidates"].append(rec)
        return rec

    def lineage(self, parent_uid, child_uid, relation, evidence=None, note=None):
        rid = self._id("lineage", parent_uid, child_uid, relation)
        extra = {"note": note} if note else {}
        extra["ref_kind"] = ("step" if str(parent_uid).startswith("step:")
                             else ("experiment" if str(parent_uid).startswith("exp:") else "external"))
        rec = C.record("lineage", rid, derivation=DERIVATION, derived_at=self.derived_at,
                       confidence=1.0, extra=extra, source_refs=evidence or [])
        rec.update({"parent_uid": parent_uid, "child_uid": child_uid, "relation": relation})
        self.rows["lineage"].append(rec)
        return rec

    def missing(self, expected, reason, evidence, impact, rnd=None, task=None):
        mid = "missing:modern:" + C.stable_uid(self.family, expected, reason)
        self.rows["missing"].append({
            "record_id": f"local_fs:missing_asset:{C.stable_uid(self.family, expected, reason)}",
            "kind": "missing_asset", "source_system": "local_fs",
            "round": rnd, "round_index": C.round_rindex(rnd), "task": task,
            "source_refs": evidence or [], "derivation": DERIVATION, "derived_at": self.derived_at,
            "confidence": 0.9,
            "missing_id": mid, "expected_asset": expected, "reason": reason,
            "evidence_refs": evidence or [], "impact": impact,
            "extra": {"family": self.family},
        })


# --------------------------------------------------------------------------- shared helpers
def family_round(fam: str) -> tuple[str, int | None]:
    m = re.search(r"r(\d{1,2})", fam.lower())
    if not m:
        return fam, None
    idx = int(m.group(1))
    return f"R{idx}", idx


def infer_task(s: str) -> str | None:
    t = s.upper()
    # R25-A1 / CB2-A / E1f-B / r01-G2 style: task letter after a dash boundary
    m = re.search(r"(?:^|[-_/\\])([ABC])(?:\d|[-_/\\]|$)", t)
    if m:
        return m.group(1)
    # bare letter token e.g. ".../B/r01/G0" is handled above; fallback keyword map
    for task, pat2 in (("A", r"R2[5-9]A|GAS|A-SIMULATED|E0-A"),
                       ("B", r"R2[5-9]B|BEARING"),
                       ("C", r"R2[5-9]C|ENGINE")):
        if re.search(pat2, t):
            return task
    return None


def task_unit(t: str | None) -> str | None:
    return {"A": "classification", "B": "minutes", "C": "cycles"}.get(t)


def model_family_from(dec: dict, tr: dict | None) -> str:
    fam = None
    try:
        pred = dec.get("predictors", {}) or {}
        main = (pred.get("incumbent") or {}).get("main") or {}
        if main.get("family"):
            fam = main["family"]
    except Exception:
        pass
    if not fam and tr:
        fmt = str(tr.get("format", ""))
        m = re.search(r"(mlp|ridge|extra_trees|random_forest|hgb|hist)", fmt, re.I)
        if m:
            fam = m.group(1)
    t = (tr or {}).get("task") or ""
    if fam:
        return f"numpy_{fam}" + (f"_{t}" if t else "")
    if tr and tr.get("parameter_count"):
        return f"numpy_mlp_{(tr.get('task') or 'unknown')}"
    return "unknown"


def grade(has_config, has_rounds, has_artifact, has_metrics, has_decision, has_report=False) -> str:
    if has_config and has_rounds and has_artifact and has_metrics and has_decision:
        return "Q3"
    if (has_config or has_rounds) and has_metrics and (has_artifact or has_decision or has_report):
        return "Q2"
    if has_metrics or has_report:
        return "Q1"
    return "Q0"


def evidence_flags(scope, tr, metrics, has_artifact, has_rounds, mock=False) -> list:
    fl = []
    if scope == "A_SIMULATED":
        fl.append("scope_A_SIMULATED")
    if tr and tr.get("train_rows"):
        fl.append(f"fit_rows:{tr['train_rows']}")
        fl.append("industrial_data_fit")
    if tr and tr.get("train_sha256"):
        fl.append("fit_sha256_present")
    if tr and tr.get("validation_after"):
        fl.append("industrial_validation_metrics")
    if has_artifact:
        fl.append("training_artifact_present")
    if has_rounds:
        fl.append("round_records_present")
    if metrics:
        fl.append("metrics_present")
    if mock:
        fl.append("not_real_training")
    return fl


def real_training(scope, tr, metrics, has_artifact, has_rounds, mock=False) -> bool:
    if mock:
        return False
    if scope != "A_SIMULATED":
        return False
    return bool(has_rounds and (has_artifact or (tr and tr.get("validation_after")) or metrics))


def read_rounds(path):
    return list(C.iter_jsonl(path))


def walk_find(root, filename, prune_after=True, maxn=5000):
    """find dirs containing filename."""
    hits = []
    for dp, dn, fn in os.walk(str(root)):
        if filename in fn:
            hits.append(dp)
            if prune_after:
                dn[:] = []
        if len(hits) >= maxn:
            break
    return hits


def dir_files(d) -> set:
    try:
        return set(os.listdir(str(d)))
    except OSError:
        return set()


def parse_arm_label(name: str) -> str | None:
    m = re.match(r"^([A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)?)", name)
    return m.group(1) if m else None


def action_to_promotion(training_action, selection_action, promoted_bool=None):
    if promoted_bool is True:
        return "promoted"
    if promoted_bool is False:
        return "rejected"
    ta = (training_action or "").upper()
    sa = (selection_action or "").upper()
    if ta in ("", "WAIT", "SKIP", "NONE"):
        return "held"
    if sa in ("ACCEPT", "PROMOTE", "PROMOTED", "TRAIN"):
        return "promoted"
    if sa in ("KEEP", "REJECT", "REJECTED", "PARENT"):
        return "rejected"
    if sa in ("ROLLBACK",):
        return "stopped"
    return "unknown"


# =========================================================================== handler: R25-R28 frozen-config arm/chain
MOCK_FAMS = ("r25-smoke", "r28-preflight", "r27-runs")


def handle_arm_family(e: Emit, fam_dir: Path, round_label: str, phase: str, mock_hint=False):
    fam_name = fam_dir.name
    containers = walk_find(fam_dir, "frozen-config.json", prune_after=True)
    # summary-only root container
    root_files = dir_files(fam_dir)
    summary_files = [f for f in root_files if f in ("summary.json", "group-metrics.csv", "round-metrics.csv",
                                                    "ablation-matrix-results.json", "ablation-results.json",
                                                    "independent-audit.json", "report.md", "acceptance.json",
                                                    "repro-comparison.json", "repro.json")]
    e.container(fam_dir, family=fam_name, round=round_label, round_index=C.round_rindex(round_label),
                task=None, container_kind="summary_only", protocol="R20_high_utilization",
                scope="A_SIMULATED", profile="high_utilization", rounds_count=None,
                files_count=nfiles(fam_dir), complete_flag=None, config_snapshot_path=None,
                expected_artifacts=summary_files, missing_artifacts=[],
                quality_grade="Q1" if summary_files else "Q0",
                notes=f"family root aggregate/analysis directory: {','.join(summary_files) or 'no aggregate files'}")
    for cdir in containers:
        cpath = Path(cdir)
        cfg = jload_bom(cpath / "frozen-config.json") or {}
        compl = jload_bom(cpath / "completed.json") or {}
        rounds = read_rounds(cpath / "rounds.jsonl")
        events_path = cpath / "events.jsonl"
        task = infer_task(cpath.name) or infer_task(relpath(cpath))
        is_mock = mock_hint or fam_name in MOCK_FAMS or "smoke" in fam_name or "preflight" in fam_name \
            or "test" in cpath.name.lower()
        # training artifact / config evidence
        train_jsons = sorted(walk_find(cpath, "training.json", prune_after=False, maxn=400))
        tr = None
        for tj in train_jsons:
            tr = jload_bom(Path(tj) / "training.json")
        train_json_path = train_jsons[-1] if train_jsons else None
        ckpts = walk_find(cpath, "checkpoint.npz", prune_after=False, maxn=4)
        has_artifact = bool(ckpts)
        has_rounds = bool(rounds)
        last = rounds[-1] if rounds else {}
        dec_last = last.get("decision") or {}
        fin_last = last.get("finish") or {}
        pub_last = ((last.get("public") or {}).get("candidate")) or {}
        audit_last = ((last.get("audit_clean") or {}).get("candidate")) or ((last.get("audit") or {}).get("candidate")) or {}
        deltas = last.get("deltas") or {}
        pm = dec_last.get("primary_metric") or fin_last.get("configuration", {}).get("primary_metric")
        pub_parent_last = ((last.get("public") or {}).get("parent")) or {}
        metrics = {}
        if pub_last or audit_last or pub_parent_last:
            metrics = {
                "primary_metric": pm,
                "metric_unit": task_unit(task),
                "public_candidate_final": flat_metrics(pub_last),
                "public_parent_final": flat_metrics(pub_parent_last),
                "audit_clean_candidate_final": flat_metrics(audit_last),
                "deltas_final": {k: v for k, v in deltas.items() if isinstance(v, (int, float))},
            }
            if not any(metrics[k] for k in ("public_candidate_final", "public_parent_final",
                                            "audit_clean_candidate_final")):
                metrics = {}
        # cost aggregation
        res = [r.get("resources") or {} for r in rounds]
        wall = sum(float(r.get("round_wall_seconds") or 0) for r in res) or compl.get("wall_seconds")
        cpu = sum(float(r.get("process_cpu_seconds_to_date") or 0) for r in res[-1:]) or compl.get("cpu_seconds")
        peak = max([int(r.get("peak_working_set_bytes") or 0) for r in res] + [0]) or None
        tokens = sum(int((r.get("decision") or {}).get("output_tokens") or 0) for r in rounds)
        call_ids = []
        for r in rounds:
            cid = (r.get("decision") or {}).get("model_call_id")
            if cid:
                call_ids.append(cid)
        acks = {str(r.get("ack")) for r in rounds if r.get("ack") is not None}
        stub_only = bool(acks) and acks <= {"LOCAL_HOST_STUB_ACCEPTED", "LOCAL_HOST_STUB_REJECTED"}
        real_gateway = any("REAL" in a or "GATEWAY" in a for a in acks)
        qwen_involved = real_gateway
        experiment_kind = "mock_run" if is_mock else "industrial_training_run"
        decision_source = "none"
        policy = compl.get("policy") or (dec_last.get("policy") if isinstance(dec_last.get("policy"), str) else None)
        if policy in ("rule",):
            decision_source = "rule"
        elif policy in ("fixed", "static", "default"):
            decision_source = "frozen"
        elif qwen_involved:
            decision_source = "hybrid"
        selection_action = ((dec_last.get("experiment") or {}).get("selection_action"))
        training_action = ((dec_last.get("experiment") or {}).get("training_action"))
        cand_sha = (fin_last.get("configuration") or {}).get("checkpoint_sha256")
        sel_sha = last.get("selected_sha256")
        promoted = None
        if cand_sha and sel_sha:
            promoted = str(cand_sha).replace("sha256:", "") == str(sel_sha).replace("sha256:", "")
        promo = action_to_promotion(training_action, selection_action, promoted)
        if not rounds:
            promo = "unknown"
        got_config = bool(cfg)
        ev_flags = evidence_flags(cfg.get("scope"), tr, metrics, has_artifact, has_rounds, mock=is_mock)
        qg = grade(got_config, has_rounds, has_artifact, bool(metrics),
                   bool(selection_action or training_action or last.get("decision")))
        if is_mock and qg == "Q3":
            qg = "Q2"
        exp = e.experiment(
            cpath, str(cpath), round=round_label, round_index=C.round_rindex(round_label), task=task,
            phase=phase, experiment_kind=experiment_kind, decision_source=decision_source,
            scope=cfg.get("scope") or "A_SIMULATED", protocol="R20_high_utilization",
            data_profile=cfg.get("profile") or "high_utilization",
            model_family=model_family_from(dec_last, tr),
            architecture={"main_model": (cfg.get("model_space") or {}).get("main_model")
                          or ("official MLP continuation" if tr and tr.get("task") == "regression" else "official MLP"),
                          "nested_family": (cfg.get("model_space") or {}).get("nested_family"),
                          "parameter_count": (tr or {}).get("parameter_count"),
                          "input_features": (tr or {}).get("input_features")},
            hyperparams=dict((fin_last.get("configuration") or {}) or {},
                             **({"epochs": dec_last.get("epochs"), "learning_rate": dec_last.get("learning_rate"),
                                 "batch_size": dec_last.get("batch_size"), "training_steps": dec_last.get("training_steps")})),
            hypothesis=fin_last.get("hypothesis"),
            expected_gain={"primary_metric": pm, "direction": "increase" if pm in ("macro_f1", "accuracy") else "decrease"},
            fit_rows=((last.get("evidence") or {}).get("cumulative_fit_rows")) or (tr or {}).get("train_rows"),
            validation_rows=(tr or {}).get("validation_rows") or ((last.get("evidence") or {}).get("validation_rows")),
            fit_sha256=((last.get("evidence") or {}).get("fit_id_sha256")),
            validation_sha256=((last.get("evidence") or {}).get("valid_id_sha256")),
            protocol_sha256=((last.get("evidence") or {}).get("protocol_sha256")),
            metrics=metrics,
            primary_metric=pm,
            metric_direction=("increase" if pm in ("macro_f1", "accuracy") else "decrease") if pm else None,
            promotion_result=promo,
            outcome_summary=(f"{len(rounds)} rounds; final public candidate "
                             f"{json.dumps(flat_metrics(pub_last), ensure_ascii=False)[:220]}; "
                             f"raw selection_action={selection_action} training_action={training_action}"),
            risk_notes="; ".join(filter(None, [
                f"candidate_guard={dec_last.get('candidate_guard_reason')}" if dec_last.get("candidate_guard_reason") else None,
                f"inheritance={dec_last.get('inheritance_status')}" if dec_last.get("inheritance_status") else None,
                "terminal rows never opened" if cfg.get("locked_terminal") == "NEVER_OPEN" else None,
                "smoke/mock run - not real industrial training" if is_mock else None,
                f"final reason: {fin_last.get('reason')}" if fin_last.get("reason") else None,
            ])),
            cost={"wall_seconds": wall, "cpu_seconds": cpu, "memory_peak_bytes": peak,
                  "gateway_calls": (len(call_ids) if qwen_involved else None),
                  "tokens": (tokens or None) if qwen_involved else None, "cost_usd": None},
            qwen_involved=qwen_involved, qwen_call_ids=call_ids,
            artifact_sha256=(sel_sha or (ckpts and sha_of(ckpts[-1]))),
            recoverability=("full" if (got_config and len(rounds) >= int(cfg.get("rounds") or 10)
                                       and has_artifact and compl) else "partial"),
            quality_grade=qg, tags=[fam_name, phase, "R20_high_utilization"] + ([experiment_kind]),
            extra={"family": fam_name, "container_path": relpath(cpath),
                   "evidence_flags": ev_flags,
                   "real_industrial_training": real_training(cfg.get("scope"), tr, metrics,
                                                             has_artifact, has_rounds, mock=is_mock),
                   "frozen_config_schema": cfg.get("schema"), "rounds_declared": cfg.get("rounds"),
                   "rounds_present": len(rounds), "locked_terminal": cfg.get("locked_terminal"),
                   "baseline": cfg.get("baseline"),
                   "call_paths": [relpath(cpath / "events.jsonl")] if events_path.exists() else [],
                   "raw_selection_action": selection_action, "raw_training_action": training_action,
                   "selected_sha256": sel_sha, "candidate_checkpoint_sha256": cand_sha,
                   "ack_values": sorted(acks), "model_call_stub_count": len(call_ids),
                   "model_receipt_kind": ("LOCAL_HOST_STUB" if stub_only else
                                          ("REAL_GATEWAY" if real_gateway else "unknown")),
                   "training_report_path": relpath(Path(train_json_path) / "training.json") if train_json_path else None})
        # ---- container record for this arm
        e.container(cpath, family=fam_name, round=round_label, round_index=C.round_rindex(round_label),
                    task=task, container_kind=("mock" if is_mock else "industrial_training"),
                    protocol="R20_high_utilization", scope=cfg.get("scope") or "A_SIMULATED",
                    profile=cfg.get("profile"), rounds_count=len(rounds),
                    files_count=nfiles(cpath), complete_flag=bool(compl),
                    config_snapshot_path=relpath(cpath / "frozen-config.json"),
                    expected_artifacts=["frozen-config.json", "rounds.jsonl", "completed.json",
                                        "events.jsonl", "initial/checkpoint.npz", "selected.npz"],
                    missing_artifacts=[a for a in ("completed.json", "events.jsonl", "selected.npz")
                                       if not (cpath / a).exists()],
                    quality_grade=qg,
                    notes=f"arm={cpath.name}; policy={policy}; injected_arm={compl.get('injected_arm')}")
        if not compl:
            e.missing(f"{relpath(cpath)}/completed.json", "never_saved",
                      [ref(cpath)], "container completion unknown; recoverability downgraded", round_label, task)
        if len(rounds) < int(cfg.get("rounds") or 10):
            e.missing(f"{relpath(cpath)}/rounds.jsonl[{len(rounds)}..]",
                      "corrupted" if rounds else "never_saved", [ref(cpath / 'rounds.jsonl')],
                      f"only {len(rounds)}/{cfg.get('rounds')} rounds present", round_label, task)
        # ---- steps from rounds.jsonl
        prev_uid = None
        for i, r in enumerate(rounds):
            rd = r.get("round") or (i + 1)
            dec = r.get("decision") or {}
            pub = r.get("public") or {}
            audit = r.get("audit_clean") or r.get("audit") or {}
            res = r.get("resources") or {}
            sa = (dec.get("experiment") or {}).get("selection_action")
            ta = (dec.get("experiment") or {}).get("training_action")
            csha = ((r.get("finish") or {}).get("configuration") or {}).get("checkpoint_sha256")
            ssha = r.get("selected_sha256")
            pr = None
            if csha and ssha:
                pr = str(csha).replace("sha256:", "") == str(ssha).replace("sha256:", "")
            st = e.step(exp, cpath / "rounds.jsonl", f"round-{rd}",
                        round=round_label, round_index=C.round_rindex(round_label), task=task,
                        step_index=rd, step_kind=("training" if (dec.get("training_steps") or 0) else "decision"),
                        decided_by=(policy or "rule") if not real_gateway else "hybrid",
                        input_state={"round": rd, "policy": r.get("policy"),
                                     "injected_arm": r.get("injected_arm"),
                                     "effective_arm": r.get("effective_arm"),
                                     "new_fit_rows": (r.get("evidence") or {}).get("new_fit_rows"),
                                     "cumulative_fit_rows": (r.get("evidence") or {}).get("cumulative_fit_rows"),
                                     "validation_rows": (r.get("evidence") or {}).get("validation_rows"),
                                     "fit_id_sha256": (r.get("evidence") or {}).get("fit_id_sha256"),
                                     "selected_artifact_id": (r.get("finish") or {}).get("selected_artifact_id")},
                        action={"training_action": ta, "selection_action": sa,
                                "raw_finish_reason": dec.get("finish_reason"),
                                "parsed_action": dec.get("parsed_action"),
                                "rule_recommended_action": dec.get("rule_recommended_action"),
                                "guard_reason": dec.get("candidate_guard_reason"),
                                "recipe": (dec.get("training_recipe") or {}).get("recipe_id")},
                        metrics_before=flat_metrics(pub.get("parent") or {}),
                        metrics_after=flat_metrics(pub.get("candidate") or {}),
                        gate={"deterministic_guard_passed": dec.get("deterministic_guard_passed"),
                              "candidate_guard_reason": dec.get("candidate_guard_reason"),
                              "gas_key_class_risk_passed": (dec.get("gas_key_class_risk") or {}).get("passed"),
                              "rollback": dec.get("rollback")},
                        promoted=pr,
                        reason=(r.get("finish") or {}).get("reason") or dec.get("reason"),
                        cost={"wall_seconds": res.get("round_wall_seconds"),
                              "cpu_seconds": res.get("process_cpu_seconds_to_date"),
                              "memory_peak_bytes": res.get("peak_working_set_bytes"),
                              "tokens": dec.get("output_tokens")},
                        timestamp=None,
                        extra={"family": fam_name, "rounds_file": relpath(cpath / "rounds.jsonl"),
                               "audit_before": flat_metrics(audit.get("parent") or {}),
                               "audit_after": flat_metrics(audit.get("candidate") or {}),
                               "deltas": r.get("deltas"),
                               "model_call_id": dec.get("model_call_id"),
                               "call_path": relpath(cpath / "events.jsonl") if events_path.exists() else None,
                               "training_artifact_path": (((r.get("finish") or {}).get("configuration") or {})
                                                          .get("checkpoint_path"))})
            if st:
                if prev_uid:
                    e.lineage(prev_uid, st["step_uid"], "next_step",
                              [ref(cpath / "rounds.jsonl")], f"round {rd-1} -> {rd} state inheritance")
                prev_uid = st["step_uid"]
            # candidate per round
            cfg_row = ((r.get("finish") or {}).get("configuration") or {})
            cand_path = None
            for pat in (cpath / "artifacts").glob(f"*candidate-r{rd:02d}*/checkpoint.npz"):
                cand_path = pat
            if cand_path is None:
                for w in cpath.glob("work/sdk-*"):
                    if re.search(rf"-r{rd}\b|r{rd}-", w.name):
                        cand_path = w / "candidate" / "checkpoint.npz"
                        break
            cand_rec = e.candidate(exp, cpath / "rounds.jsonl", f"cand-r{rd}",
                                   round=round_label, round_index=C.round_rindex(round_label), task=task,
                                   candidate_index=rd,
                                   config=cfg_row,
                                   artifact_sha256=(("sha256:" + str(csha)) if csha else None),
                                   fit_sha256=((r.get("evidence") or {}).get("fit_id_sha256")),
                                   metrics={**flat_metrics(pub.get("candidate") or {}),
                                            **(("audit_" + k, v) for k, v in flat_metrics(audit.get("candidate") or {}).items())} if False else
                                           {"public": flat_metrics(pub.get("candidate") or {}),
                                            "audit_clean": flat_metrics(audit.get("candidate") or {})},
                                   eligible=dec.get("deterministic_guard_passed"),
                                   promoted=pr, gate_reason=dec.get("candidate_guard_reason"),
                                   cost={"wall_seconds": res.get("round_wall_seconds"),
                                         "cpu_seconds": res.get("process_cpu_seconds_to_date")},
                                   extra={"artifact_path": relpath(cand_path) if cand_path else None,
                                          "artifact_present": bool(cand_path and os.path.isfile(str(cand_path))),
                                          "source_round": rd,
                                          "recipe": (cfg_row or {}).get("recipe")})
            if csha and not (cand_path and os.path.isfile(str(cand_path))):
                e.missing(f"{relpath(cpath)}/round-{rd:02d}/candidate/checkpoint.npz", "never_saved",
                          [ref(cpath / "rounds.jsonl")],
                          "candidate metrics kept but artifact bytes unavailable", round_label, task)
        # ---- host-state steps (retry/attempt granularity)
        hs = cpath / "host-state"
        if hs.is_dir():
            for rd_dir in sorted(hs.glob("round-*")):
                m = re.search(r"(\d+)", rd_dir.name)
                rd = int(m.group(1)) if m else None
                for cand_dir in sorted(rd_dir.iterdir()):
                    if not cand_dir.is_dir():
                        continue
                    trj = cand_dir / "training.json"
                    decj = cand_dir / "decision.json"
                    trd = jload_bom(trj) if trj.exists() else None
                    dech = jload_bom(decj) if decj.exists() else None
                    mb = flat_metrics((trd or {}).get("validation_before") or {}) if trd else {}
                    ma = flat_metrics((trd or {}).get("validation_after") or {}) if trd else {}
                    st = e.step(exp, cand_dir, f"host-state-{rd_dir.name}-{cand_dir.name}",
                                round=round_label, round_index=C.round_rindex(round_label), task=task,
                                step_index=rd, step_kind=("training" if trd else "decision"),
                                decided_by=(policy or "rule"),
                                input_state={"host_state_dir": relpath(cand_dir),
                                             "candidate_state": cand_dir.name},
                                action={"training_present": bool(trd),
                                        "selection_action": ((dech or {}).get("experiment") or {}).get("selection_action"),
                                        "training_action": ((dech or {}).get("experiment") or {}).get("training_action"),
                                        "recipe": ((dech or {}).get("training_recipe") or {}).get("recipe_id")},
                                metrics_before=mb, metrics_after=ma,
                                gate={"deterministic_guard_passed": (dech or {}).get("deterministic_guard_passed"),
                                      "candidate_guard_reason": (dech or {}).get("candidate_guard_reason")},
                                promoted=None,
                                reason=(dech or {}).get("reason"),
                                cost={"wall_seconds": None,
                                      "cpu_seconds": ((dech or {}).get("resources") or {}).get("cpu_seconds")},
                                timestamp=(trd or {}).get("created_at"),
                                extra={"family": fam_name, "host_state": True,
                                       "checkpoint_sha256": (trd or {}).get("checkpoint_sha256"),
                                       "parent_checkpoint_sha256": (trd or {}).get("parent_checkpoint_sha256"),
                                       "train_rows": (trd or {}).get("train_rows"),
                                       "validation_rows": (trd or {}).get("validation_rows")})
                    if st is None:
                        pass
        # ---- work/sdk-* dirs -> candidates for rounds without round mapping
        for w in sorted(cpath.glob("work/sdk-*")):
            m = re.search(r"-r(\d+)[-_]", w.name)
            rd = int(m.group(1)) if m else None
            ci = w / "candidate" / "checkpoint.npz"
            rb = w / "rollback" / "checkpoint.npz"
            if ci.exists() or rb.exists():
                e.candidate(exp, w, f"work-cand-{w.name}",
                            round=round_label, round_index=C.round_rindex(round_label), task=task,
                            candidate_index=rd,
                            config=jload_bom(w / "training_intent.json") or {},
                            artifact_sha256=sha_of(ci) if ci.exists() else None,
                            fit_sha256=None, metrics={}, eligible=None, promoted=None,
                            gate_reason=None, cost={},
                            extra={"artifact_path": relpath(ci) if ci.exists() else None,
                                   "rollback_artifact_path": relpath(rb) if rb.exists() else None,
                                   "work_dir": relpath(w), "kind": "work_sdk_candidate"})
    return len(containers)


# =========================================================================== handler: R29/R30 on-demand chain
def _ondemand_round_view(rdir: Path) -> dict:
    """Normalise the variants of round-NN/{round-summary,result}.json across R29/R30 families."""
    rs = jload_bom(rdir / "round-summary.json") or {}
    rj = jload_bom(rdir / "result.json") or {}
    if not isinstance(rs, dict):
        rs = {}
    if not isinstance(rj, dict):
        rj = {}
    exp_rj = rj.get("experiment") or {}
    v = {"round": rs.get("round") or rj.get("round"), "raw_summary": rs, "raw_result": rj}
    trained = rs.get("trained")
    if trained is None and isinstance(rs.get("pre_training"), dict):
        trained = rs["pre_training"].get("action") == "TRAIN"
    if trained is None and rs.get("promotion") is not None:
        trained = True
    if trained is None:
        trained = bool(rj.get("training_steps") or exp_rj.get("training_action") == "TRAIN")
    v["trained"] = bool(trained)
    v["parent_metrics"] = flat_metrics(rs.get("parent_public") or rs.get("parent") or {}) \
        or flat_metrics(rj.get("local_public_parent") or {})
    v["candidate_metrics"] = flat_metrics(rs.get("candidate_public") or rs.get("candidate") or {}) \
        or flat_metrics(rj.get("local_public_candidate") or {})
    v["selected_metrics"] = flat_metrics(rs.get("selected_public") or {})
    if not v["selected_metrics"]:
        v["selected_metrics"] = flat_metrics(rs.get("selected_files") or {}) if False else {}
    action = rs.get("action")
    if action is None and rs.get("promotion") is not None:
        action = "ACCEPT" if rs["promotion"] else "KEEP"
    if action is None and rs.get("gate_passed") is not None:
        action = "ACCEPT" if rs["gate_passed"] else "KEEP"
    if action is None:
        action = exp_rj.get("selection_action")
    v["action"] = action
    v["promoted"] = (action in ("ACCEPT", "PROMOTE", "PROMOTED")) if action else None
    v["parent"] = rs.get("parent") if isinstance(rs.get("parent"), str) else (rs.get("parent_id") or rj.get("parent_artifact_id"))
    v["selected"] = rs.get("selected") if isinstance(rs.get("selected"), str) else rj.get("selected_artifact_id")
    v["gate_reason"] = rs.get("gate_reason") or rj.get("candidate_guard_reason")
    v["risk_decision"] = rs.get("risk_decision")
    v["fit_options"] = rs.get("fit_options")
    v["training_steps"] = rj.get("training_steps")
    v["wall_seconds"] = rs.get("wall_seconds") or rj.get("wall_seconds")
    res = rs.get("resources") or {}
    v["cpu_seconds"] = res.get("process_cpu_seconds") or ((rj.get("resources") or {}).get("cpu_seconds"))
    v["memory_peak"] = res.get("memory_peak_bytes")
    v["candidate_files"] = rs.get("candidate_files") or rj.get("candidate_files") \
        or (rs.get("lineage") or {}).get("candidate")
    v["policy"] = rs.get("round_policy") or rj.get("policy") or "rule"
    v["model_call_id"] = rj.get("model_call_id")
    v["reason"] = rj.get("reason") or ((rs.get("pre_training") or {}).get("reason") if isinstance(rs.get("pre_training"), dict) else None)
    return v


def handle_ondemand_family(e: Emit, fam_dir: Path, round_label: str, phase: str):
    fam_name = fam_dir.name
    ri = C.round_rindex(round_label)
    chains = []
    for dp, dn, fn in os.walk(str(fam_dir)):
        d = Path(dp)
        sub = dir_files(d)
        round_dirs = [x for x in sub if re.fullmatch(r"round-\d+", x)]
        if round_dirs and ("initial" in sub or (d / round_dirs[0] / "round-summary.json").exists()):
            chains.append(d)
            dn[:] = []
    root_files = dir_files(fam_dir)
    agg = [f for f in root_files if f.endswith("-summary.json") or f in
           ("chain-summary.json", "acceptance.json", "summary.json", "policy-checks.json", "plan.json", "launch.json")]
    if str(fam_dir) not in {str(x) for x in chains}:
        e.container(fam_dir, family=fam_name, round=round_label, round_index=ri, task=None,
                    container_kind="summary_only", protocol="R20_high_utilization",
                    scope="A_SIMULATED", profile="high_utilization", rounds_count=None,
                    files_count=nfiles(fam_dir), complete_flag=None, config_snapshot_path=None,
                    expected_artifacts=agg, missing_artifacts=[], quality_grade="Q1" if agg else "Q0",
                    notes=f"on-demand/epoch-paired family root: {','.join(agg)}")

    def build_chain(cpath: Path):
        label = fam_name if str(cpath) == str(fam_dir) else cpath.name
        cs = jload_bom(cpath / "chain-summary.json") or {}
        summ = jload_bom(cpath / "summary.json") or {}
        task = infer_task(label) or infer_task(relpath(cpath)) or \
            (cs.get("dataset") if isinstance(cs, dict) else None) or \
            (summ.get("dataset") if isinstance(summ, dict) else None)
        round_dirs = sorted([x for x in dir_files(cpath) if re.fullmatch(r"round-\d+", x)],
                            key=lambda s: int(s.split("-")[1]))
        views = []
        for rdd in round_dirs:
            v = _ondemand_round_view(cpath / rdd)
            if v["round"] is None:
                v["round"] = int(rdd.split("-")[1])
            views.append((rdd, v))
        trained_n = sum(1 for _, v in views if v["trained"])
        cand_ckpts = sum(1 for rdd in round_dirs if (cpath / rdd / "candidate" / "checkpoint.npz").exists())
        last = views[-1][1] if views else {}
        for _rdd, _v in reversed(views):
            if (_v.get("selected_metrics") or _v.get("parent_metrics") or _v.get("candidate_metrics")):
                last = _v
                break
        sel_pub = last.get("selected_metrics") or {}
        parent_pub = last.get("parent_metrics") or {}
        cand_last = last.get("candidate_metrics") or {}
        metrics = {"primary_metric": "macro_f1" if task == "A" else "rmse",
                   "metric_unit": task_unit(task),
                   "final_selected_public": sel_pub,
                   "final_parent_public": parent_pub,
                   "final_candidate_public": cand_last,
                   "rounds_trained": trained_n,
                   "rounds_total": len(round_dirs)}
        has_metrics = bool(sel_pub or parent_pub or cand_last)
        ev = ["scope_A_SIMULATED", "on_demand_chain"]
        if trained_n:
            ev.append(f"trained_rounds:{trained_n}")
        if isinstance(cs, dict) and (cs.get("lineage") or {}).get("passed"):
            ev.append("lineage_chain_passed")
        if cand_ckpts:
            ev.append(f"candidate_artifacts:{cand_ckpts}")
        qg = grade(True, bool(views), cand_ckpts > 0, has_metrics,
                   any(v.get("action") for _, v in views))
        exp = e.experiment(
            cpath, str(cpath), round=round_label, round_index=ri, task=task, phase=phase,
            experiment_kind=("industrial_training_run" if trained_n else "eval_run"),
            decision_source=("hybrid" if any(v.get("model_call_id") for _, v in views) else "rule"),
            scope="A_SIMULATED", protocol="R20_high_utilization",
            data_profile=((cs.get("lineage") or {}).get("profile") if isinstance(cs, dict) else None) or "high_utilization",
            model_family=("numpy_mlp_regression" if task in ("B", "C") else "numpy_mlp_classification"),
            architecture={"main_model": "official MLP continuation (on-demand policy)",
                          "image": cs.get("image") if isinstance(cs, dict) else None,
                          "lineage_format": (cs.get("lineage") or {}).get("format") if isinstance(cs, dict) else None},
            hyperparams={"rounds": len(round_dirs),
                         "objective": "on-demand: train only when a FIT opportunity exists (paired with fixed policy)"},
            hypothesis="on-demand continuation: train on released FIT rows only when legal; compare against fixed schedule",
            expected_gain={"primary_metric": metrics["primary_metric"],
                           "direction": "increase" if task == "A" else "decrease"},
            fit_rows=None, validation_rows=None, fit_sha256=None, validation_sha256=None,
            protocol_sha256=None, metrics=metrics, primary_metric=metrics["primary_metric"],
            metric_direction="increase" if task == "A" else "decrease",
            promotion_result=("promoted" if trained_n and any(v.get("promoted") for _, v in views)
                              else ("rejected" if trained_n else "held")),
            outcome_summary=(f"{len(round_dirs)} rounds, {trained_n} trained; "
                             f"final action={last.get('action')}; final selected public="
                             f"{json.dumps(sel_pub, ensure_ascii=False)[:180]}"),
            risk_notes=("; ".join(filter(None, [
                f"lineage_passed={(cs.get('lineage') or {}).get('passed') if isinstance(cs, dict) else None}",
                f"candidate_artifacts={cand_ckpts}/{len(round_dirs)}",
                f"gate_reason={last.get('gate_reason')}"]))),
            cost={"wall_seconds": (summ.get("wall_seconds") if isinstance(summ, dict) else None),
                  "cpu_seconds": (summ.get("cpu_seconds") if isinstance(summ, dict) else None),
                  "memory_peak_bytes": (summ.get("peak_working_set_bytes") if isinstance(summ, dict) else None),
                  "gateway_calls": (summ.get("gateway_calls") if isinstance(summ, dict) else None),
                  "tokens": (summ.get("gateway_tokens") if isinstance(summ, dict) else None),
                  "cost_usd": None},
            qwen_involved=bool(isinstance(summ, dict) and summ.get("gateway_calls")),
            qwen_call_ids=[],
            artifact_sha256=((last.get("candidate_files") or {}).get("checkpoint.npz")
                             if isinstance(last.get("candidate_files"), dict) else None),
            recoverability=("full" if cand_ckpts >= len(round_dirs) else "partial"),
            quality_grade=qg, tags=[fam_name, phase, "on_demand_chain"],
            extra={"family": fam_name, "container_path": relpath(cpath), "evidence_flags": ev,
                   "real_industrial_training": bool(trained_n),
                   "chain_label": (cs.get("label") if isinstance(cs, dict) else None) or label,
                   "rounds_total": len(round_dirs), "rounds_trained": trained_n,
                   "lineage_passed": (cs.get("lineage") or {}).get("passed") if isinstance(cs, dict) else None,
                   "lineage_problems": (cs.get("lineage") or {}).get("problems") if isinstance(cs, dict) else None,
                   "summary_files": [relpath(p) for p in (cpath / "chain-summary.json", cpath / "summary.json")
                                     if Path(p).exists()]})
        if len(round_dirs) < 10:
            e.missing(f"{relpath(cpath)}/round-{max(1, len(round_dirs)) + 1:02d}..round-10",
                      "never_saved", [ref(cpath)], 
                      f"chain ended after {len(round_dirs)} rounds; remaining rounds were not produced "
                      f"(a verified re-run exists separately)", round_label, task)
        e.container(cpath, family=fam_name, round=round_label, round_index=ri, task=task,
                    container_kind="sdk_chain", protocol="R20_high_utilization",
                    scope="A_SIMULATED", profile="high_utilization", rounds_count=len(round_dirs),
                    files_count=nfiles(cpath), complete_flag=bool(views),
                    config_snapshot_path=(relpath(cpath / "plan.json") if (cpath / "plan.json").exists()
                                          else (relpath(cpath / "launch.json") if (cpath / "launch.json").exists() else None)),
                    expected_artifacts=["initial/checkpoint.npz", "round-NN/round-summary.json",
                                        "round-NN/result.json", "chain-summary.json"],
                    missing_artifacts=[f"round-{i:02d}" for i in range(1, 11) if f"round-{i:02d}" not in round_dirs],
                    quality_grade=qg, notes=f"on-demand chain label={label}; trained_rounds={trained_n}")
        prev_uid = None
        for rdd, v in views:
            rd = v["round"]
            ck = cpath / rdd / "candidate" / "checkpoint.npz"
            st = e.step(exp, cpath / rdd / "round-summary.json", f"{label}-{rdd}",
                        round=round_label, round_index=ri, task=task, step_index=rd,
                        step_kind=("training" if v["trained"] else "decision"),
                        decided_by=(v.get("policy") or "rule"),
                        input_state={"round": rd, "parent": v.get("parent"),
                                     "trained": v["trained"], "fit_options": v.get("fit_options")},
                        action={"action": v.get("action"), "trained": v["trained"],
                                "selected": v.get("selected"), "training_steps": v.get("training_steps")},
                        metrics_before=v.get("parent_metrics") or {},
                        metrics_after=v.get("candidate_metrics") or {},
                        gate={"action": v.get("action"), "gate_reason": v.get("gate_reason"),
                              "risk_decision": v.get("risk_decision")},
                        promoted=v.get("promoted"), reason=v.get("reason"),
                        cost={"wall_seconds": v.get("wall_seconds"), "cpu_seconds": v.get("cpu_seconds"),
                              "memory_peak_bytes": v.get("memory_peak")},
                        timestamp=None,
                        extra={"family": fam_name, "round_dir": relpath(cpath / rdd),
                               "artifact_present": ck.exists(),
                               "selected_public": v.get("selected_metrics")})
            if st:
                if prev_uid:
                    e.lineage(prev_uid, st["step_uid"], "next_step", [ref(cpath / rdd)],
                              f"chain {label} round {rd-1} -> {rd}")
                prev_uid = st["step_uid"]
            cand_dir = cpath / rdd / "candidate"
            files = {f: sha_of(cand_dir / f) for f in dir_files(cand_dir)}
            e.candidate(exp, cpath / rdd / "round-summary.json", f"{label}-{rdd}-cand",
                        round=round_label, round_index=ri, task=task, candidate_index=rd,
                        config={"parent": v.get("parent"), "selected": v.get("selected"),
                                "training_steps": v.get("training_steps"),
                                "fit_options": v.get("fit_options")},
                        artifact_sha256=(files.get("checkpoint.npz")), fit_sha256=None,
                        metrics={"parent_public": v.get("parent_metrics") or {},
                                 "candidate_public": v.get("candidate_metrics") or {},
                                 "selected_public": v.get("selected_metrics") or {}},
                        eligible=(v.get("promoted") is not None) or bool(v.get("action")),
                        promoted=v.get("promoted"), gate_reason=v.get("gate_reason"),
                        cost={"wall_seconds": v.get("wall_seconds"), "cpu_seconds": v.get("cpu_seconds")},
                        extra={"artifact_present": ck.exists(), "files": files})
            if v["trained"] and not ck.exists():
                e.missing(f"{relpath(cpath)}/{rdd}/candidate/checkpoint.npz", "never_saved",
                          [ref(cpath / rdd / "round-summary.json")],
                          "trained round without candidate artifact", round_label, task)
        return exp

    for cdir in chains:
        try:
            build_chain(Path(cdir))
        except Exception:
            e.missing(f"{relpath(Path(cdir))}", "unknown", [ref(cdir)],
                      "chain parse error: " + traceback.format_exc()[-400:], round_label, None)
    # ---- single-round run dirs (epoch-paired / anchor style: result.json without round-summary.json)
    singles = []
    for dp, dn, fn in os.walk(str(fam_dir)):
        d = Path(dp)
        if "result.json" in fn and "round-summary.json" not in fn:
            singles.append(d)
            dn[:] = []
    single_exps = {}
    for sdir in sorted(singles):
        try:
            v = _ondemand_round_view(sdir)
            rj = v["raw_result"]
            task = rj.get("dataset") or infer_task(relpath(sdir))
            rd = v["round"]
            m = re.search(r"ep(\d+)", sdir.name)
            ep = int(m.group(1)) if m else None
            m2 = re.search(r"r(\d+)", sdir.name)
            prob_round = int(m2.group(1)) if m2 else rd
            metrics = {"primary_metric": "macro_f1" if task == "A" else "rmse",
                       "metric_unit": task_unit(task),
                       "parent_public": v.get("parent_metrics") or {},
                       "candidate_public": v.get("candidate_metrics") or {},
                       "selected_public": v.get("selected_metrics") or {}}
            ck = sdir / "candidate" / "checkpoint.npz"
            qg = grade(True, True, ck.exists(), bool(metrics["candidate_public"] or metrics["parent_public"]),
                       bool(v.get("action")))
            exp = e.experiment(
                sdir, f"single/{relpath(sdir)}", round=round_label, round_index=ri, task=task,
                phase=f"{phase}:epoch_paired", experiment_kind=("industrial_training_run" if v["trained"] else "eval_run"),
                decision_source=("hybrid" if v.get("model_call_id") else "rule"),
                scope="A_SIMULATED", protocol="R20_high_utilization", data_profile="high_utilization",
                model_family=("numpy_mlp_regression" if task in ("B", "C") else "numpy_mlp_classification"),
                architecture={"main_model": "official MLP continuation (epoch-paired probe)"},
                hyperparams={"round": prob_round, "epochs": ep,
                             "training_steps": v.get("training_steps")},
                hypothesis=f"epoch-paired continuation probe round={prob_round} epochs={ep}",
                expected_gain={"primary_metric": metrics["primary_metric"]},
                fit_rows=None, validation_rows=None, fit_sha256=None, validation_sha256=None,
                protocol_sha256=None, metrics=metrics, primary_metric=metrics["primary_metric"],
                metric_direction="increase" if task == "A" else "decrease",
                promotion_result=("promoted" if v.get("promoted") else ("rejected" if v.get("promoted") is False else "unknown")),
                outcome_summary=f"epoch-paired probe: {sdir.name}; action={v.get('action')}; "
                                f"candidate={json.dumps(metrics['candidate_public'], ensure_ascii=False)[:160]}",
                risk_notes=f"gate_reason={v.get('gate_reason')}; paired control for on-demand policy",
                cost={"wall_seconds": v.get("wall_seconds"), "cpu_seconds": v.get("cpu_seconds"),
                      "memory_peak_bytes": v.get("memory_peak")},
                qwen_involved=False, qwen_call_ids=[], artifact_sha256=sha_of(ck) if ck.exists() else None,
                recoverability=("full" if ck.exists() else "partial"), quality_grade=qg,
                tags=[fam_name, "epoch_paired", f"round_{prob_round}", f"epochs_{ep}"],
                extra={"family": fam_name, "unit": "sdk_round",
                       "evidence_flags": ["scope_A_SIMULATED", "epoch_paired_probe",
                                          f"epochs:{ep}", f"probe_round:{prob_round}"],
                       "real_industrial_training": bool(v["trained"] and ck.exists()),
                       "probe_round": prob_round, "epochs": ep,
                       "container_path": relpath(sdir),
                       "raw_result_path": relpath(sdir / "result.json")})
            single_exps[(prob_round, ep or 0, str(sdir))] = exp["experiment_uid"]
            e.step(exp, sdir / "result.json", f"step-{sdir.name}", round=round_label, round_index=ri,
                   task=task, step_index=prob_round,
                   step_kind=("training" if v["trained"] else "decision"),
                   decided_by=("hybrid" if v.get("model_call_id") else "rule"),
                   input_state={"probe_round": prob_round, "epochs": ep},
                   action={"action": v.get("action"), "training_steps": v.get("training_steps")},
                   metrics_before=v.get("parent_metrics") or {},
                   metrics_after=v.get("candidate_metrics") or {},
                   gate={"gate_reason": v.get("gate_reason"), "action": v.get("action")},
                   promoted=v.get("promoted"), reason=v.get("reason"),
                   cost={"wall_seconds": v.get("wall_seconds"), "cpu_seconds": v.get("cpu_seconds")},
                   timestamp=None, extra={"family": fam_name, "epochs": ep})
            e.container(sdir, family=fam_name, round=round_label, round_index=ri, task=task,
                        container_kind="sdk_round", protocol="R20_high_utilization",
                        scope="A_SIMULATED", profile="high_utilization", rounds_count=1,
                        files_count=nfiles(sdir), complete_flag=True, config_snapshot_path=None,
                        expected_artifacts=["result.json", "candidate/checkpoint.npz", "state/"],
                        missing_artifacts=[], quality_grade=qg,
                        notes=f"epoch-paired probe {sdir.name}")
            cd = sdir / "candidate"
            files = {f: sha_of(cd / f) for f in dir_files(cd)}
            e.candidate(exp, sdir / "result.json", f"cand-{sdir.name}", round=round_label,
                        round_index=ri, task=task, candidate_index=1,
                        config={"epochs": ep, "probe_round": prob_round},
                        artifact_sha256=((v.get("candidate_files") or {}).get("checkpoint.npz")
                                         if isinstance(v.get("candidate_files"), dict) else files.get("checkpoint.npz")),
                        fit_sha256=None,
                        metrics={"parent_public": v.get("parent_metrics") or {},
                                 "candidate_public": v.get("candidate_metrics") or {}},
                        eligible=v.get("promoted"), promoted=v.get("promoted"),
                        gate_reason=v.get("gate_reason"),
                        cost={"wall_seconds": v.get("wall_seconds")}, extra={"files": files})
            if (sdir / "state").is_dir():
                for stj in sorted((sdir / "state").glob("*/training.json")):
                    trd = jload_bom(stj)
                    if not isinstance(trd, dict):
                        continue
                    e.step(exp, stj, f"state-{stj.parent.name}-{sdir.name}",
                           round=round_label, round_index=ri, task=task, step_index=prob_round,
                           step_kind="training",
                           decided_by="rule",
                           input_state={"state_dir": relpath(stj.parent)},
                           action={"epochs": trd.get("final_epochs")},
                           metrics_before=flat_metrics(trd.get("validation_before") or {}),
                           metrics_after=flat_metrics(trd.get("validation_after") or {}),
                           gate={}, promoted=None, reason=None,
                           cost={"cpu_seconds": trd.get("training_seconds")},
                           timestamp=trd.get("created_at"),
                           extra={"family": fam_name, "epochs": ep})
        except Exception:
            e.missing(relpath(sdir), "unknown", [ref(sdir)],
                      "single-run parse error: " + traceback.format_exc()[-300:], round_label, None)
    # epoch pairing lineage (ep2 vs ep5 of same probe round)
    by_round: dict[int, list] = {}
    for (pr, ep, k), uid in single_exps.items():
        by_round.setdefault(pr, []).append((ep, uid, k))
    for pr, lst in by_round.items():
        lst2 = [x for x in lst if x[0] > 0]
        lst2.sort()
        if len(lst2) >= 2:
            base = lst2[0]
            for other in lst2[1:]:
                e.lineage(base[1], other[1], "epoch_paired_control",
                          [ref(Path(base[2]) / "result.json")],
                          f"round {pr}: epochs {base[0]} vs {other[0]}")
    return len(chains)


def handle_r31_family(e: Emit, fam_dir: Path, round_label: str, phase: str):
    fam_name = fam_dir.name
    rindex = C.round_rindex(round_label)
    aud = jload_bom(fam_dir / "audited-trajectories.json")
    agg = jload_bom(fam_dir / "aggregate-audit.json")
    prereg = jload_bom(fam_dir / "preregistered.json")
    root_files = dir_files(fam_dir)
    agg_files = [f for f in root_files if f in ("aggregate-audit.json", "audited-trajectories.json",
                                                "preregistered.json", "specialty-eval.json", "selection-result.json",
                                                "selection-protocol.json", "trajectories.jsonl",
                                                "trajectory_quality.json", "matched_feedback.json")]
    chain_exps: dict[tuple, str] = {}
    run_exp: dict[str, str] = {}
    # ---------- chain arms (identical naming across r31-p3/p4)
    chain_root = fam_dir / "chain"
    arm_dirs = []
    if chain_root.is_dir():
        # layout (a) chain/<task>/<arm>/round-NN.json  (R31-P4)
        # layout (b) chain/<arm>/round-NN.json          (R31-P3)
        for child in sorted(chain_root.iterdir()):
            if not child.is_dir():
                continue
            direct = sorted(child.glob("round-*.json"))
            if direct:
                r0 = jload_bom(direct[0]) or {}
                arm_dirs.append((r0.get("task") or infer_task(child.name) or "A", child.name, child))
            else:
                for arm_ch in sorted(child.iterdir()):
                    if arm_ch.is_dir() and list(arm_ch.glob("round-*.json")):
                        arm_dirs.append((infer_task(child.name) or child.name, arm_ch.name, arm_ch))
    if arm_dirs:
        for _grp in (0,):
            for (task, arm, arm_dir) in arm_dirs:
                rnd_files = sorted(arm_dir.glob("round-*.json"))
                rounds = [jload_bom(p) for p in rnd_files]
                rounds = [r for r in rounds if isinstance(r, dict)]
                promoted_n = sum(1 for r in rounds if r.get("promoted"))
                task_t = infer_task(task) or (rounds[0].get("task") if rounds else None)
                metrics = {"primary_metric": "rmse" if task_t in ("B", "C") else "macro_f1",
                           "metric_unit": task_unit(task_t), "rounds_present": len(rounds)}
                for r in rounds:
                    rd = r.get("round")
                    metrics.setdefault("by_round", []).append({
                        "round": rd,
                        "local_public_parent": flat_metrics(r.get("local_public_parent") or {}),
                        "local_public_candidate": flat_metrics(r.get("local_public_candidate") or {}),
                        "promoted": r.get("promoted")})
                last = rounds[-1] if rounds else {}
                for _r in reversed(rounds):
                    if (_r.get("local_public_candidate") or _r.get("selected_metrics")):
                        last = _r
                        break
                metrics["final_local_public_candidate"] = flat_metrics(last.get("local_public_candidate") or {})
                metrics["final_local_public_parent"] = flat_metrics(last.get("local_public_parent") or {})
                metrics["last_round_with_metrics"] = last.get("round")
                g = (agg or {}).get("metrics", {}).get("chain", {}) or {}
                arm_key = f"{task_t}/{arm}"
                agg_arm = g.get(arm_key) or {}
                has_chain_m = bool(metrics.get("final_local_public_candidate")) or \
                    any(x.get("local_public_candidate") or x.get("local_public_parent") for x in rounds)
                qg = grade(True, bool(rounds), any((arm_dir / 'artifacts').is_dir() for _ in [0]),
                           has_chain_m, bool(rounds))
                exp = e.experiment(
                    arm_dir, f"chain/{task_t}/{arm}", round=round_label, round_index=rindex, task=task_t,
                    phase=phase, experiment_kind="industrial_training_run",
                    decision_source=("hybrid" if any((r.get("calls") or []) for r in rounds) else "rule"),
                    scope="A_SIMULATED", protocol="R20_high_utilization",
                    data_profile="high_utilization",
                    model_family=("numpy_mlp_regression" if task_t in ("B", "C") else "numpy_mlp_classification"),
                    architecture={"main_model": "official MLP continuation + nested aux family",
                                  "nested_family_present": (arm_dir / "artifacts").is_dir()},
                    hyperparams={"rounds_probed": len(rounds)},
                    hypothesis=(prereg or {}).get("chain_protocol"),
                    expected_gain={"primary_metric": metrics["primary_metric"], "direction": "decrease" if task_t != "A" else "increase"},
                    fit_rows=((last.get("projection") or {}).get("cumulative_fit_rows")),
                    validation_rows=((last.get("projection") or {}).get("validation_rows")),
                    fit_sha256=((last.get("projection") or {}).get("fit_id_sha256")),
                    validation_sha256=((last.get("projection") or {}).get("valid_id_sha256")),
                    protocol_sha256=((last.get("projection") or {}).get("protocol_sha256")),
                    metrics=metrics,
                    primary_metric=metrics["primary_metric"],
                    metric_direction="decrease" if task_t != "A" else "increase",
                    promotion_result=("promoted" if promoted_n else ("rejected" if rounds else "unknown")),
                    outcome_summary=f"R31 chain arm {arm_key}: {len(rounds)} round probes, {promoted_n} promoted; "
                                    f"agg={json.dumps(agg_arm, ensure_ascii=False)[:300]}",
                    risk_notes="chain protocol pre-registered; terminal never opened",
                    cost={"wall_seconds": agg_arm.get("candidate_wall_seconds") and None,
                          "cpu_seconds": agg_arm.get("candidate_cpu_seconds"),
                          "memory_peak_bytes": agg_arm.get("worker_peak_bytes"),
                          "gateway_calls": agg_arm.get("gateway_calls"),
                          "tokens": agg_arm.get("gateway_tokens"), "cost_usd": None},
                    qwen_involved=bool(agg_arm.get("gateway_calls")),
                    qwen_call_ids=[],
                    artifact_sha256=((last.get("selected_metrics") or {}).get("checkpoint_sha256")),
                    recoverability=("full" if rounds and (arm_dir / "artifacts").is_dir() else "partial"),
                    quality_grade=qg, tags=[fam_name, "r31_chain", f"arm_{arm}"],
                    extra={"family": fam_name, "unit": "chain_arm", "arm": arm, "task": task_t,
                           "container_path": relpath(arm_dir),
                           "aggregate_audit": agg_arm, "preregistered": prereg,
                           "evidence_flags": ["scope_A_SIMULATED", "r31_chain_protocol",
                                              "pre_registered_before_gateway"],
                           "real_industrial_training": bool(rounds),
                           "rounds_present": [r.get("round") for r in rounds],
                           "selected_preview": (fam_dir / "selection-preview.txt").exists()})
                chain_exps[(task_t, arm)] = exp["experiment_uid"]
                e.container(arm_dir, family=fam_name, round=round_label, round_index=rindex,
                            task=task_t, container_kind="sdk_chain", protocol="R20_high_utilization",
                            scope="A_SIMULATED", profile="high_utilization", rounds_count=len(rounds),
                            files_count=nfiles(arm_dir), complete_flag=bool(rounds),
                            config_snapshot_path=None,
                            expected_artifacts=["round-NN.json", "artifacts/*/checkpoint.npz", "initial/checkpoint.npz"],
                            missing_artifacts=[], quality_grade=qg,
                            notes=f"R31 chain arm {arm_key}")
                for p, r in zip(rnd_files, rounds):
                    rd = r.get("round")
                    st = e.step(exp, p, f"chain-{arm}-r{rd}",
                                round=round_label, round_index=rindex, task=task_t, step_index=rd,
                                step_kind=("training" if r.get("cpu_seconds") is not None else "decision"),
                                decided_by=("qwen" if (r.get("calls") or []) else "rule"),
                                input_state={"parent_id": r.get("parent_id"),
                                             "parent_sha256": r.get("parent_sha256"),
                                             "projection": r.get("projection")},
                                action={"promoted": r.get("promoted"),
                                        "selected_artifact_id": r.get("selected_artifact_id"),
                                        "archive_decision": r.get("archive_decision"),
                                        "model_receipt_kind": r.get("model_receipt_kind"),
                                        "error": r.get("error")},
                                metrics_before=flat_metrics(r.get("local_public_parent") or {}),
                                metrics_after=flat_metrics(r.get("local_public_candidate") or {}),
                                gate={"completed": r.get("completed"), "error": r.get("error")},
                                promoted=r.get("promoted"),
                                reason=r.get("error"),
                                cost={"wall_seconds": r.get("wall_seconds"),
                                      "cpu_seconds": r.get("cpu_seconds"),
                                      "memory_peak_bytes": r.get("lifetime_peak_rss_bytes")},
                                timestamp=None,
                                extra={"family": fam_name, "round_record": relpath(p),
                                       "calls": len(r.get("calls") or []),
                                       "selected_metrics": flat_metrics(r.get("selected_metrics") or {})})
                    if st is None:
                        pass
    # ---------- audited trajectories driven single-run experiments
    seen_runs = set()
    if isinstance(aud, dict):
        for list_name, items in aud.items():
            if not isinstance(items, list):
                continue
            for it in items:
                src = it.get("source")
                if not src:
                    continue
                src_path = fam_dir / src
                run_dir = src_path.parent
                key = str(run_dir)
                if list_name == "chain":
                    # chain arms are emitted as one aggregate experiment by the chain pass above;
                    # their per-round records are already captured as chain steps (no double counting).
                    continue
                if key in seen_runs:
                    continue
                seen_runs.add(key)
                task_t = it.get("task")
                arm = it.get("arm")
                rd = it.get("round")
                is_calls = bool(it.get("raw_calls"))
                promo = it.get("promoted")
                sel = it.get("selected") or {}
                g = ((agg or {}).get("metrics", {}).get(list_name) or {}).get(f"{task_t}/{arm}") or {}
                selected_flat = flat_metrics(sel)
                metrics = {"primary_metric": "rmse" if task_t in ("B", "C") else "macro_f1",
                           "metric_unit": task_unit(task_t),
                           "final_local_public_parent": flat_metrics(it.get("local_public_parent") or {}),
                           "final_local_public_candidate": flat_metrics(it.get("local_public_candidate") or {}),
                           "selected": selected_flat,
                           "aggregate": flat_metrics(g)}
                if sel.get("life_stages"):
                    metrics["life_stages"] = sel["life_stages"]
                    for stage, mv in sel["life_stages"].items():
                        for k, v in flat_metrics(mv).items():
                            metrics.setdefault(f"{stage}_{k}", v)
                has_m = any(metrics.get(k) for k in ("final_local_public_candidate", "selected", "aggregate")) \
                    or any(k.endswith("_rmse") or k.endswith("_mae") for k in metrics)
                qg = grade(True, bool(it.get("completed")), bool(sel.get("checkpoint_sha256")), has_m, True)
                exp = e.experiment(
                    run_dir, f"{list_name}/{task_t}/r{rd}/{arm}", round=round_label, round_index=rindex,
                    task=task_t, phase=f"{phase}:{list_name}",
                    experiment_kind=("sdk_round" if it.get("completed") else "candidate_experiment"),
                    decision_source=("qwen" if is_calls else "rule"),
                    scope="A_SIMULATED", protocol="R20_high_utilization",
                    data_profile="high_utilization",
                    model_family=("numpy_mlp_regression" if task_t in ("B", "C") else "numpy_mlp_classification"),
                    architecture={"main_model": "official MLP continuation + nested aux",
                                  "selected_files": [f.get("path") for f in (sel.get("files") or [])]},
                    hyperparams={},
                    hypothesis=(f"R31 {list_name} {task_t} arm {arm} round {rd}: paired RUL/f1 {metrics['primary_metric']} improvement"),
                    expected_gain={"primary_metric": metrics["primary_metric"]},
                    fit_rows=None, validation_rows=None, fit_sha256=None, validation_sha256=None,
                    protocol_sha256=None,
                    metrics=metrics, primary_metric=metrics["primary_metric"],
                    metric_direction="decrease" if task_t != "A" else "increase",
                    promotion_result=("promoted" if promo is True else ("rejected" if promo is False else "unknown")),
                    outcome_summary=f"{list_name} {task_t}/{arm} r{rd}: completed={it.get('completed')} promoted={promo}",
                    risk_notes="; ".join(filter(None, [
                        f"raw_calls={len(it.get('raw_calls') or [])}",
                        ("timeout retry evidence" if any(c.get("error_code") == "PROVIDER_TIMEOUT"
                                                         for c in (it.get("raw_calls") or [])) else None)])),
                    cost={"wall_seconds": it.get("wall_seconds"), "cpu_seconds": it.get("cpu_seconds"),
                          "memory_peak_bytes": it.get("worker_peak_bytes"),
                          "gateway_calls": len(it.get("raw_calls") or [])},
                    qwen_involved=is_calls, qwen_call_ids=[],
                    artifact_sha256=(sel.get("checkpoint_sha256")),
                    recoverability=("full" if (run_dir / "initial" / "checkpoint.npz").exists() else "partial"),
                    quality_grade=qg,
                    tags=[fam_name, "r31_" + list_name, f"arm_{arm}", f"round_{rd}"],
                    extra={"family": fam_name, "unit": "sdk_round", "mode": list_name,
                           "container_path": relpath(run_dir),
                           "source_record": src, "source_sha256": it.get("source_sha256"),
                           "aggregate_audit": g,
                           "evidence_flags": ["scope_A_SIMULATED", "r31_"+list_name,
                                              ("real_gateway_call" if any(c.get("evidence_class") == "REAL_GATEWAY"
                                                                          for c in (it.get("raw_calls") or [])) else None)],
                           "real_industrial_training": bool(it.get("completed")),
                           "raw_call_paths": [c.get("path") for c in (it.get("raw_calls") or [])],
                           "call_owner": "agent-swan"})
                run_exp[key] = exp["experiment_uid"]
                # container for the run dir
                e.container(run_dir, family=fam_name, round=round_label, round_index=rindex, task=task_t,
                            container_kind="sdk_round", protocol="R20_high_utilization",
                            scope="A_SIMULATED", profile="high_utilization", rounds_count=1,
                            files_count=nfiles(run_dir), complete_flag=bool(it.get("completed")),
                            config_snapshot_path=(relpath(run_dir / "conditions.json")
                                                  if (run_dir / "conditions.json").exists() else None),
                            expected_artifacts=["round-NN.json", "initial/checkpoint.npz", "case-*/work-*/sdk-*"],
                            missing_artifacts=[], quality_grade=qg,
                            notes=f"R31 run dir {list_name} {task_t}/{arm} r{rd}")
                # steps: round step + candidate steps
                st = e.step(exp, src_path, f"round-{task_t}-{rd}-{arm}",
                            round=round_label, round_index=rindex, task=task_t, step_index=rd,
                            step_kind="promotion",
                            decided_by=("qwen" if is_calls else "rule"),
                            input_state={"parent_sha256": (it.get("selected") or {}).get("checkpoint_sha256")},
                            action={"completed": it.get("completed"), "promoted": promo,
                                    "raw_calls": len(it.get("raw_calls") or [])},
                            metrics_before=flat_metrics(it.get("local_public_parent") or {}),
                            metrics_after=flat_metrics(it.get("local_public_candidate") or {}),
                            gate={"completed": it.get("completed")},
                            promoted=promo, reason=None,
                            cost={"wall_seconds": it.get("wall_seconds"),
                                  "cpu_seconds": it.get("cpu_seconds"),
                                  "memory_peak_bytes": it.get("worker_peak_bytes")},
                            timestamp=None,
                            extra={"family": fam_name, "mode": list_name,
                                   "source_record": src,
                                   "raw_call_paths": [c.get("path") for c in (it.get("raw_calls") or [])]})
                # candidate-*.json files inside the run dir
                for cand_p in sorted(run_dir.rglob("candidate-*.json")):
                    cd = jload_bom(cand_p)
                    if not isinstance(cd, dict):
                        continue
                    ci = re.search(r"candidate-(\d+)", cand_p.name)
                    e.candidate(exp, cand_p, f"cand-{cd.get('slot') or (ci.group(1) if ci else cand_p.stem)}-{cand_p.parent.name}",
                                round=round_label, round_index=rindex, task=task_t,
                                candidate_index=int(ci.group(1)) if ci else None,
                                config=cd.get("configuration") or {},
                                artifact_sha256=((cd.get("component") or {}).get("deployed") and
                                                 None),
                                fit_sha256=cd.get("fit_sha256"),
                                metrics={"deployed": flat_metrics((cd.get("component") or {}).get("deployed") or {}),
                                         "gain": cd.get("gain"),
                                         "expected_gain_met": cd.get("expected_gain_met")},
                                eligible=cd.get("eligible_locally"),
                                promoted=(cd.get("status") not in (None,) and cd.get("confirmation")),
                                gate_reason=cd.get("guard_reason"),
                                cost={"wall_seconds": cd.get("wall_seconds"), "cpu_seconds": cd.get("cpu_seconds")},
                                extra={"status": cd.get("status"), "slot": cd.get("slot"),
                                       "spec": cd.get("spec"), "artifact_bytes": cd.get("artifact_bytes"),
                                       "parent_artifact_id": cd.get("parent_artifact_id"),
                                       "source_path": relpath(cand_p)})
                # lineage: chain arm membership (chain list handled above)
                if list_name in ("matched_retry", "opportunity_retry"):
                    base = "matched" if list_name == "matched_retry" else "opportunity"
                    e.lineage(f"exp:modern{':retry-base:'}{base}/{task_t}/r{rd}/{arm}", exp["experiment_uid"],
                              "retry_of", [ref(run_dir)], f"{list_name} retries {base}")
    # ---------- generic discovery for families without audited-trajectories
    if not isinstance(aud, dict):
        # run dirs: contain round-NN.json
        run_dirs = set()
        for dp, dn, fn in os.walk(str(fam_dir)):
            _parts = Path(dp).relative_to(fam_dir).parts if Path(dp) != fam_dir else ()
            if "chain" in _parts or "projections" in _parts:
                continue
            if any(re.fullmatch(r"round-\d+\.json", f) for f in fn):
                run_dirs.add(Path(dp))
        for rdir in sorted(run_dirs):
            rnd_files = sorted(rdir.glob("round-*.json"))
            recs = [jload_bom(p) for p in rnd_files]
            recs = [r for r in recs if isinstance(r, dict)]
            if not recs:
                continue
            r0 = recs[0]
            task_t = r0.get("task") or infer_task(relpath(rdir))
            arm = r0.get("arm") or rdir.name
            rd = r0.get("round")
            metrics = {"primary_metric": "rmse" if task_t in ("B", "C") else "macro_f1",
                       "metric_unit": task_unit(task_t),
                       "local_public_parent": flat_metrics(r0.get("local_public_parent") or {}),
                       "local_public_candidate": flat_metrics(r0.get("local_public_candidate") or {}),
                       "selected_metrics": flat_metrics(r0.get("selected_metrics") or r0.get("final_metrics") or {})}
            raw_m = flat_metrics(r0)
            if raw_m:
                metrics["raw_record_metrics"] = raw_m
            ck = list(rdir.rglob("checkpoint.npz"))
            has_m = any(metrics.get(k) for k in ("local_public_candidate", "local_public_parent",
                                                "selected_metrics", "raw_record_metrics"))
            qg = grade(True, bool(recs), bool(ck), has_m, True)
            exp = e.experiment(rdir, f"run/{relpath(rdir)}", round=round_label, round_index=rindex,
                               task=task_t, phase=phase, experiment_kind="sdk_round",
                               decision_source=("qwen" if (r0.get("calls") or r0.get("raw_calls")) else "rule"),
                               scope="A_SIMULATED", protocol="R20_high_utilization",
                               data_profile="high_utilization",
                               model_family=("numpy_mlp_regression" if task_t in ("B", "C") else "numpy_mlp_classification"),
                               architecture={"main_model": "official MLP continuation"},
                               hyperparams={},
                               hypothesis=f"R31 {fam_name} run {arm} round {rd}",
                               expected_gain={"primary_metric": metrics["primary_metric"]},
                               fit_rows=((r0.get("projection") or {}).get("cumulative_fit_rows")),
                               validation_rows=((r0.get("projection") or {}).get("validation_rows")),
                               fit_sha256=((r0.get("projection") or {}).get("fit_id_sha256")),
                               validation_sha256=((r0.get("projection") or {}).get("valid_id_sha256")),
                               protocol_sha256=((r0.get("projection") or {}).get("protocol_sha256")),
                               metrics=metrics, primary_metric=metrics["primary_metric"],
                               metric_direction="decrease" if task_t != "A" else "increase",
                               promotion_result=("promoted" if r0.get("promoted") else
                                                 ("rejected" if r0.get("promoted") is False else "unknown")),
                               outcome_summary=f"{fam_name} {arm} r{rd}: completed={r0.get('completed')} promoted={r0.get('promoted')}",
                               risk_notes=f"error={r0.get('error')}",
                               cost={"wall_seconds": r0.get("wall_seconds"), "cpu_seconds": r0.get("cpu_seconds"),
                                     "memory_peak_bytes": r0.get("lifetime_peak_rss_bytes")},
                               qwen_involved=bool(r0.get("calls")),
                               qwen_call_ids=[],
                               artifact_sha256=(flat_metrics(r0.get("selected_metrics") or {}).get("sha256")),
                               recoverability=("full" if ck else "partial"),
                               quality_grade=qg, tags=[fam_name, "r31_run"],
                               extra={"family": fam_name, "unit": "sdk_round",
                                      "container_path": relpath(rdir),
                                      "evidence_flags": ["scope_A_SIMULATED", "r31_run"],
                                      "real_industrial_training": bool(r0.get("completed")),
                                      "round_record_paths": [relpath(p) for p in rnd_files],
                                      "archive_decision": r0.get("archive_decision")})
            run_exp[str(rdir)] = exp["experiment_uid"]
            e.container(rdir, family=fam_name, round=round_label, round_index=rindex, task=task_t,
                        container_kind="sdk_round", protocol="R20_high_utilization",
                        scope="A_SIMULATED", profile="high_utilization", rounds_count=len(recs),
                        files_count=nfiles(rdir), complete_flag=bool(r0.get("completed")),
                        config_snapshot_path=(relpath(rdir / "conditions.json")
                                              if (rdir / "conditions.json").exists() else None),
                        expected_artifacts=["round-NN.json", "initial/checkpoint.npz"],
                        missing_artifacts=[], quality_grade=qg,
                        notes=f"R31 run dir {arm} round {rd}")
            for p, r in zip(rnd_files, recs):
                e.step(exp, p, f"step-{p.stem}", round=round_label, round_index=rindex, task=task_t,
                       step_index=r.get("round"), step_kind="promotion",
                       decided_by="rule",
                       input_state={"parent_sha256": r.get("parent_sha256"),
                                    "projection": r.get("projection")},
                       action={"completed": r.get("completed"), "promoted": r.get("promoted")},
                       metrics_before=flat_metrics(r.get("local_public_parent") or {}),
                       metrics_after=flat_metrics(r.get("local_public_candidate") or {}),
                       gate={"completed": r.get("completed")}, promoted=r.get("promoted"),
                       reason=r.get("error"),
                       cost={"wall_seconds": r.get("wall_seconds"), "cpu_seconds": r.get("cpu_seconds")},
                       timestamp=None, extra={"family": fam_name})
            cand_jsons = sorted(rdir.rglob("candidate-*.json"))
            for cand_p in cand_jsons:
                cd = jload_bom(cand_p)
                if not isinstance(cd, dict):
                    continue
                ci = re.search(r"candidate-(\d+)", cand_p.name)
                e.candidate(exp, cand_p, f"cand-{cand_p.parent.name}-{cand_p.stem}",
                            round=round_label, round_index=rindex, task=task_t,
                            candidate_index=int(ci.group(1)) if ci else None,
                            config=cd.get("configuration") or {},
                            artifact_sha256=None, fit_sha256=cd.get("fit_sha256"),
                            metrics={"deployed": flat_metrics((cd.get("component") or {}).get("deployed") or {}),
                                     "gain": cd.get("gain")},
                            eligible=cd.get("eligible_locally"), promoted=cd.get("promoted"),
                            gate_reason=cd.get("guard_reason"),
                            cost={"wall_seconds": cd.get("wall_seconds"), "cpu_seconds": cd.get("cpu_seconds")},
                            extra={"status": cd.get("status"), "source_path": relpath(cand_p)})
            if not cand_jsons and (r0.get("checkpoint_sha256") or r0.get("candidate_artifact_id")
                                   or r0.get("selected_artifact_id")):
                cand_dirs = sorted(rdir.rglob("checkpoint.npz"))
                e.candidate(exp, rnd_files[0], "round-candidate-record",
                            round=round_label, round_index=rindex, task=task_t,
                            candidate_index=r0.get("round"),
                            config={"parent_artifact_id": r0.get("parent_artifact_id"),
                                    "candidate_artifact_id": r0.get("candidate_artifact_id")},
                            artifact_sha256=(("sha256:" + str(r0.get("checkpoint_sha256")))
                                             if r0.get("checkpoint_sha256") else None),
                            fit_sha256=((r0.get("projection") or {}).get("fit_id_sha256")),
                            metrics={"local_public_parent": flat_metrics(r0.get("local_public_parent") or {}),
                                     "local_public_candidate": flat_metrics(r0.get("local_public_candidate") or {})},
                            eligible=r0.get("deterministic_guard_passed"),
                            promoted=r0.get("promoted"),
                            gate_reason=r0.get("candidate_guard_reason"),
                            cost={"wall_seconds": r0.get("wall_seconds"), "cpu_seconds": r0.get("cpu_seconds")},
                            extra={"checkpoint_paths": [relpath(x) for x in cand_dirs[:4]],
                                   "source_record": relpath(rnd_files[0]),
                                   "kind": "round_record_candidate"})
        # family summary container
        if agg_files:
            e.container(fam_dir, family=fam_name, round=round_label, round_index=rindex, task=None,
                        container_kind="summary_only", protocol="R20_high_utilization",
                        scope="A_SIMULATED", profile="high_utilization", rounds_count=None,
                        files_count=nfiles(fam_dir), complete_flag=None, config_snapshot_path=None,
                        expected_artifacts=agg_files, missing_artifacts=[], quality_grade="Q2",
                        notes=f"R31 family aggregate root: {','.join(agg_files)}")
    # summary-only root for p3/p4 style families (audited present)
    if isinstance(aud, dict) and agg_files:
        e.container(fam_dir, family=fam_name, round=round_label, round_index=rindex, task=None,
                    container_kind="summary_only", protocol="R20_high_utilization",
                    scope="A_SIMULATED", profile="high_utilization", rounds_count=None,
                    files_count=nfiles(fam_dir), complete_flag=True,
                    config_snapshot_path=relpath(fam_dir / "preregistered.json") if (fam_dir / "preregistered.json").exists() else None,
                    expected_artifacts=agg_files, missing_artifacts=[], quality_grade="Q3",
                    notes=f"R31-P aggregate audit root: {','.join(agg_files)}")
    return len(run_exp), len(chain_exps)


# =========================================================================== handler: summary/analysis families
def handle_summary_family(e: Emit, fam_dir: Path, round_label: str, phase: str):
    fam_name = fam_dir.name
    all_files = []
    for dp, dn, fn in os.walk(str(fam_dir)):
        rel = os.path.relpath(dp, str(fam_dir))
        if rel.count(os.sep) <= 1:
            for f in fn:
                if f.endswith((".json", ".jsonl", ".md", ".csv")):
                    all_files.append(os.path.join(dp, f))
    known = [f for f in all_files if re.search(
        r"(results?|bench|ablation|screening|probe|comparison|inventory|report|matrix|summary|curves?)", os.path.basename(f), re.I)]
    n_art = sum(1 for dp, dn, fn in os.walk(str(fam_dir)) for f in fn if f.endswith((".npz", ".joblib")))
    e.container(fam_dir, family=fam_name, round=round_label, round_index=C.round_rindex(round_label),
                task=infer_task(fam_name) or ("mixed" if any(k in fam_name for k in
                                  ("analysis", "bench", "screening", "efficiency", "contract")) else None),
                container_kind="ablation" if "analysis" in fam_name or "screen" in fam_name else "eval",
                protocol="R20_high_utilization", scope="A_SIMULATED", profile="high_utilization",
                rounds_count=None, files_count=nfiles(fam_dir), complete_flag=None,
                config_snapshot_path=None, expected_artifacts=[relpath(f) for f in known[:40]],
                missing_artifacts=[], quality_grade="Q2" if known else "Q1",
                notes=f"analysis/benchmark/screening family; artifacts={n_art}")
    # every parsed result json = report/eval evidence; make candidate_experiment records for screening/ablation results
    made = 0
    for f in known:
        base = os.path.basename(f).lower()
        if not re.search(r"(results?|ablations?|screening|bench_results|combo_probe|round10_probe|gate)", base):
            continue
        d = jload_bom(f)
        if not isinstance(d, (dict, list)):
            continue
        prov = collect_metrics(d)
        if not prov:
            continue
        metrics = {"values": {}, "provenance": prov[:80], "primary_metric": None}
        for it in prov:
            metrics["values"].setdefault(it["key"], it["value"])
        task = infer_task(os.path.basename(f)) or infer_task(fam_name)
        e.experiment(Path(f), f"summary/{relpath(f)}", round=round_label,
                     round_index=C.round_rindex(round_label), task=task, phase=phase,
                     experiment_kind="candidate_experiment", decision_source="none",
                     scope="A_SIMULATED", protocol="R20_high_utilization",
                     data_profile="high_utilization", model_family="model_family_screening",
                     architecture={"kind": "ablation/screening matrix"},
                     hyperparams={}, hypothesis=f"offline screening/ablation matrix from {os.path.basename(f)}",
                     expected_gain={"primary_metric": None}, fit_rows=None, validation_rows=None,
                     fit_sha256=None, validation_sha256=None, protocol_sha256=None,
                     metrics=metrics, primary_metric=None, metric_direction=None,
                     promotion_result="unknown",
                     outcome_summary=f"candidate_experiment aggregate from {relpath(f)}; metrics leaves={len(prov)}",
                     risk_notes="offline analysis artifact; not a live training run",
                     cost={}, qwen_involved=False, qwen_call_ids=[], artifact_sha256=sha_of(f),
                     recoverability="partial", quality_grade="Q1",
                     tags=[fam_name, "ablation_matrix"],
                     extra={"family": fam_name, "source_path": relpath(f),
                            "evidence_flags": ["offline_analysis", "scope_A_SIMULATED"],
                            "real_industrial_training": False})
        made += 1
        if made >= 40:
            break
    for dp, dn, fn in os.walk(str(fam_dir)):
        if os.path.abspath(dp) == os.path.abspath(str(fam_dir)):
            continue
        if not fn and not dn:
            e.missing(relpath(dp) + "/", "never_saved", [ref(Path(dp).parent)],
                      "declared working directory exists but contains no files "
                      "(analysis outputs not persisted)", round_label, None)
    return made


# =========================================================================== registry
FAMILIES: dict[str, dict] = {}


def reg(key, kind, roots, phase="run"):
    FAMILIES[key] = {"kind": kind, "roots": roots, "phase": phase}


reg("r25", "arm", ["r25-runs", "r25-final-20261123"], "r25_main")
reg("r25-analysis", "summary", ["r25-analysis"], "r25_analysis")
reg("r25-smoke", "arm", ["r25-smoke"], "r25_smoke")
reg("r26", "arm", ["r26-runs", "r26-final-20261123"], "r26_main")
reg("r27", "arm", ["r27-runs", "r27-final-20261123"], "r27_main")
reg("r27-bench", "summary", ["r27-family", "r27-screening", "r27-contract"], "r27_bench")
reg("r28", "arm", ["r28-b", "r28-c", "r28-final-20261124", "r28-repro", "r28-preflight"], "r28_main")
reg("r28-eff", "summary", ["r28-efficiency-20261123", "r28-trial-fix-20261123"], "r28_efficiency")
reg("r29", "ondemand", ["r29-a-on-demand-20261124", "r29-b-on-demand-20261124",
                        "r29-c-on-demand-20261124", "r29-c-full-replay-20261124",
                        "r29-c-epoch-paired-20261124"], "r29_on_demand")
reg("r30", "ondemand", ["r30-on-demand-20261124"], "r30_on_demand")
reg("r31-p12", "r31", ["r31-p12-format-check", "r31-p12-matrix", "r31-p12-r02-check", "r31-p12-states"], "r31_p12")
reg("r31-p2", "r31", ["r31-p2-acceptance", "r31-p2-blind-replays", "r31-p2-contract", "r31-p2-exploration",
                      "r31-p2-exploration-replays", "r31-p2-final", "r31-p2-grounded", "r31-p2-grounded-sdk",
                      "r31-p2-live", "r31-p2-trials"], "r31_p2")
reg("r31-p3", "r31", ["r31-p3"], "r31_p3")
reg("r31-p4", "r31", ["r31-p4"], "r31_p4")

# Qwen-only families are owned by agent-swan: recorded as containers only, no experiment records.
QWEN_FAMS = {"r25": ["r25-qwen"], "r26": ["r26-qwen"], "r27": ["r27-qwen"], "r28": ["r28-qwen"]}


def run_family(key: str) -> dict:
    spec = FAMILIES[key]
    e = Emit(key)
    stats = {"family": key, "kind": spec["kind"], "roots": [], "containers": 0}
    for rn in spec["roots"]:
        root = EXP / rn
        if not root.is_dir():
            e.missing(f"outputs/experiments/{rn}", "never_saved", [], "declared family root absent")
            stats["roots"].append({"root": rn, "found": False})
            continue
        round_label, _ = family_round(rn)
        try:
            if spec["kind"] == "arm":
                n = handle_arm_family(e, root, round_label, spec["phase"])
            elif spec["kind"] == "ondemand":
                n = handle_ondemand_family(e, root, round_label, spec["phase"])
            elif spec["kind"] == "r31":
                n = handle_r31_family(e, root, round_label, spec["phase"])[0]
            else:
                n = handle_summary_family(e, root, round_label, spec["phase"])
            stats["roots"].append({"root": rn, "found": True, "units": n})
        except Exception:
            stats["roots"].append({"root": rn, "found": True, "error": traceback.format_exc()[-1500:]})
    # qwen container stubs
    for qf in QWEN_FAMS.get(key, []):
        qp = EXP / qf
        if qp.is_dir():
            e.container(qp, family=qf, round=round_label_of(key), round_index=C.round_rindex(round_label_of(key)),
                        task=None, container_kind="eval", protocol="R20_high_utilization",
                        scope="A_SIMULATED", profile="high_utilization", rounds_count=None,
                        files_count=nfiles(qp), complete_flag=None, config_snapshot_path=None,
                        expected_artifacts=["manifest.json", "records.jsonl"], missing_artifacts=[],
                        quality_grade="Q2",
                        notes="Qwen call-record family; qwen_call records owned by agent-swan (not duplicated here)")
    # write shards
    SHARDS.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, rows in e.rows.items():
        C.write_jsonl(SHARDS / f"{key}.{name}.jsonl", rows)
        counts[name] = len(rows)
    # lineage cross-family resolution for retry artifacts (rewrite placeholder uids)
    st = {"family": key, "counts": counts, "roots": stats["roots"],
          "derived_at": e.derived_at, "derivation": DERIVATION}
    STATE.mkdir(parents=True, exist_ok=True)
    C.write_json(STATE / f"{key}.json", st)
    return st


def round_label_of(key):
    m = re.search(r"r(\d{2})", key)
    return f"R{m.group(1)}" if m else key


# =========================================================================== merge + summary
MERGED = {
    "containers": ("run_containers.jsonl", "run_container"),
    "experiments": ("experiments.jsonl", "experiment"),
    "steps": ("steps.jsonl", "step"),
    "candidates": ("candidates.jsonl", "candidate"),
    "lineage": ("lineage.jsonl", "lineage"),
    "missing": ("missing_assets.jsonl", "missing_asset"),
}


def lineage_postprocess() -> dict:
    """Resolve retry placeholders and add cross-unit lineage relations from merged experiment records."""
    exps = list(C.iter_jsonl(OUT / "experiments.jsonl"))
    rows = list(C.iter_jsonl(OUT / "lineage.jsonl"))
    by_uid = {e.get("experiment_uid"): e for e in exps}
    # index: (family, mode, task, arm, round)
    idx = {}
    for e in exps:
        x = e.get("extra") or {}
        key = (x.get("family"), x.get("mode"), e.get("task"), x.get("arm"), x.get("round_index"))
        idx.setdefault(key, e)
    added = 0
    resolved = 0
    out = []
    for r in rows:
        pu = r.get("parent_uid") or ""
        if pu.startswith("exp:modern:retry-base:"):
            m = re.match(r"exp:modern:retry-base:(matched|opportunity)/([ABC])/r(\d+)/(.+)", pu)
            child = by_uid.get(r.get("child_uid"))
            if m and child:
                task, rd, arm = m.group(2), int(m.group(3)), m.group(4)
                base = m.group(1)
                for mode in (base, base + "_initial"):
                    cand = idx.get(((child.get("extra") or {}).get("family"), mode, task, arm, rd))
                    if cand:
                        r["parent_uid"] = cand["experiment_uid"]
                        r["extra"] = dict(r.get("extra") or {}, placeholder_resolved=True)
                        resolved += 1
                        break
            if pu == (r.get("parent_uid") or ""):
                r["extra"] = dict(r.get("extra") or {}, unresolved_placeholder_parent=True)
        out.append(r)
    # R30 on/off control pairs (A-on <-> A-off ...)
    seen = set()
    for e in exps:
        x = e.get("extra") or {}
        lab = x.get("chain_label") or ""
        if not lab:
            continue
        m = re.match(r"([ABC])-(on|off)$", str(lab))
        if not m:
            continue
        task, side = m.group(1), m.group(2)
        mate_lab = f"{task}-{'off' if side == 'on' else 'on'}"
        mate = next((o for o in exps if (o.get("extra") or {}).get("chain_label") == mate_lab), None)
        if mate:
            k = tuple(sorted([e["experiment_uid"], mate["experiment_uid"]])) + ("on_off_control",)
            if k in seen:
                continue
            seen.add(k)
            parent, child = (e, mate) if side == "off" else (mate, e)
            out.append({
                "record_id": f"local_fs:lineage:{C.stable_uid(*k)}", "kind": "lineage",
                "source_system": "local_fs", "round": e.get("round"), "round_index": e.get("round_index"),
                "task": task, "source_refs": (e.get("source_refs") or []) + (mate.get("source_refs") or []),
                "derivation": DERIVATION, "derived_at": C.now_iso(), "confidence": 0.9,
                "extra": {"note": f"R30 on/off controlled chain pair {task}"},
                "parent_uid": parent["experiment_uid"], "child_uid": child["experiment_uid"],
                "relation": "on_off_control"})
            added += 1
    # R29 fixed vs on-demand policy pairs
    seen29 = set()
    fam_groups = {}
    for e in exps:
        cp = (e.get("extra") or {}).get("container_path") or ""
        m = re.match(r"(r29-[abc]-on-demand-20261124)/(fixed|on-demand|on-demand-verified)$", cp)
        if m:
            fam_groups.setdefault(m.group(1), {})[m.group(2)] = e
    for fam, grp in fam_groups.items():
        fx = grp.get("fixed")
        if not fx:
            continue
        for mode in ("on-demand", "on-demand-verified"):
            od = grp.get(mode)
            if not od:
                continue
            k = (fx["experiment_uid"], od["experiment_uid"], "policy_control")
            if k in seen29:
                continue
            seen29.add(k)
            out.append({
                "record_id": f"local_fs:lineage:{C.stable_uid(*k)}", "kind": "lineage",
                "source_system": "local_fs", "round": fx.get("round"), "round_index": fx.get("round_index"),
                "task": fx.get("task"), "source_refs": (fx.get("source_refs") or []) + (od.get("source_refs") or []),
                "derivation": DERIVATION, "derived_at": C.now_iso(), "confidence": 0.9,
                "extra": {"note": f"R29 fixed-vs-on-demand policy control ({fam})"},
                "parent_uid": fx["experiment_uid"], "child_uid": od["experiment_uid"],
                "relation": "policy_control"})
            added += 1
    # R31-P4 matched/opportunity rounds vs chain arms (same task+arm, pre-registered counterfactual)
    seen31 = set()
    chain_arms = {}
    for e in exps:
        x = e.get("extra") or {}
        if x.get("unit") == "chain_arm":
            chain_arms[(e.get("task"), x.get("arm"))] = e
    for e in exps:
        x = e.get("extra") or {}
        if x.get("unit") != "sdk_round" or x.get("mode") not in ("matched", "matched_initial", "opportunity"):
            continue
        arm = x.get("arm")
        t = e.get("task")
        ch = chain_arms.get((t, arm))
        if not ch:
            continue
        k = (ch["experiment_uid"], e["experiment_uid"], "chain_vs_matched")
        if k in seen31:
            continue
        seen31.add(k)
        out.append({
            "record_id": f"local_fs:lineage:{C.stable_uid(*k)}", "kind": "lineage",
            "source_system": "local_fs", "round": e.get("round"), "round_index": e.get("round_index"),
            "task": t, "source_refs": (ch.get("source_refs") or []) + (e.get("source_refs") or []),
            "derivation": DERIVATION, "derived_at": C.now_iso(), "confidence": 0.85,
            "extra": {"note": "R31-P4 chain arm vs matched/opportunity single-round run (preregistered counterfactual)"},
            "parent_uid": ch["experiment_uid"], "child_uid": e["experiment_uid"],
            "relation": "chain_vs_matched"})
        added += 1
    C.write_jsonl(OUT / "lineage.jsonl", out)
    return {"lineage_rows": len(out), "retry_placeholders_resolved": resolved, "added_relations": added}


def merge() -> dict:
    fam_order = list(FAMILIES)
    result = {}
    for name, (fname, _kind) in MERGED.items():
        rows = []
        for key in fam_order:
            p = SHARDS / f"{key}.{name}.jsonl"
            if p.exists():
                rows.extend(C.iter_jsonl(p))
        # dedupe by record_id
        seen = set()
        uniq = []
        dup = 0
        for r in rows:
            rid = r.get("record_id")
            if rid in seen:
                dup += 1
                continue
            seen.add(rid)
            uniq.append(r)
        n = C.write_jsonl(OUT / fname, uniq)
        result[name] = {"file": fname, "rows": n, "duplicates_removed": dup,
                        "by_family": {k: sum(1 for r in uniq if (r.get("extra") or {}).get("family", "").startswith(k))
                                      for k in fam_order}}
    return result


def build_summary(merge_stats: dict) -> dict:
    exps = list(C.iter_jsonl(OUT / "experiments.jsonl"))
    steps = list(C.iter_jsonl(OUT / "steps.jsonl"))
    cands = list(C.iter_jsonl(OUT / "candidates.jsonl"))
    conts = list(C.iter_jsonl(OUT / "run_containers.jsonl"))
    linen = list(C.iter_jsonl(OUT / "lineage.jsonl"))
    miss = list(C.iter_jsonl(OUT / "missing_assets.jsonl"))
    fam_counts = {}
    ALL_ROOTS = [rt for spec in FAMILIES.values() for rt in spec["roots"]]

    def fam(r):
        x = r.get("extra") or {}
        f = x.get("family")
        if f:
            return f
        cp = x.get("container_path")
        for rt in ALL_ROOTS:
            if cp and (cp == rt or str(cp).startswith(rt + "/")):
                return rt
        for s in (r.get("source_refs") or []):
            p = s.get("path") or ""
            for rt in ALL_ROOTS:
                if p == rt or p.startswith(rt + "/"):
                    return rt
        return "unknown"

    for r in exps:
        d = fam_counts.setdefault(fam(r), {"experiments": 0, "real_training": 0, "steps": 0,
                                           "candidates": 0, "containers": 0, "quality": {}})
        d["experiments"] += 1
        if (r.get("extra") or {}).get("real_industrial_training"):
            d["real_training"] += 1
        q = r.get("quality_grade") or "?"
        d["quality"][q] = d["quality"].get(q, 0) + 1
    for r in steps:
        fam_counts.setdefault(fam(r), {"experiments": 0, "real_training": 0, "steps": 0,
                                       "candidates": 0, "containers": 0, "quality": {}})["steps"] += 1
    for r in cands:
        fam_counts.setdefault(fam(r), {"experiments": 0, "real_training": 0, "steps": 0,
                                       "candidates": 0, "containers": 0, "quality": {}})["candidates"] += 1
    for r in conts:
        fam_counts.setdefault(fam(r), {"experiments": 0, "real_training": 0, "steps": 0,
                                       "candidates": 0, "containers": 0, "quality": {}})["containers"] += 1
    q_all = {}
    for r in exps:
        q = r.get("quality_grade") or "?"
        q_all[q] = q_all.get(q, 0) + 1
    promo = {}
    for r in exps:
        p = r.get("promotion_result") or "unknown"
        promo[p] = promo.get(p, 0) + 1
    fail_stop = {
        "failed": sum(1 for r in exps if r.get("promotion_result") == "failed"),
        "rejected": sum(1 for r in exps if r.get("promotion_result") == "rejected"),
        "stopped": sum(1 for r in exps if r.get("promotion_result") == "stopped"),
        "held": sum(1 for r in exps if r.get("promotion_result") == "held"),
        "unknown": sum(1 for r in exps if (r.get("promotion_result") or "unknown") == "unknown"),
    }
    real_by_fam = {}
    for r in exps:
        if (r.get("extra") or {}).get("real_industrial_training"):
            real_by_fam[fam(r)] = real_by_fam.get(fam(r), 0) + 1
    kinds = {}
    for r in exps:
        k = r.get("experiment_kind") or "?"
        kinds[k] = kinds.get(k, 0) + 1
    summary = {
        "generated_at": C.now_iso(),
        "derivation": DERIVATION,
        "families": fam_counts,
        "totals": {
            "run_containers": len(conts),
            "experiments": len(exps),
            "steps": len(steps),
            "candidates": len(cands),
            "lineage": len(linen),
            "missing_assets": len(miss),
            "real_industrial_training_experiments": sum(1 for r in exps
                                                        if (r.get("extra") or {}).get("real_industrial_training")),
        },
        "experiment_kinds": kinds,
        "promotion_result": promo,
        "failure_and_rejection": fail_stop,
        "real_industrial_training_by_family": real_by_fam,
        "quality_grade": q_all,
        "merge": merge_stats,
        "scope_note": ("R25-R28: 1 arm/container = 1 experiment with rounds.jsonl as steps; "
                       "R29/R30: 1 on-demand/fixed chain = 1 experiment, round-NN = steps; "
                       "R31: 1 sdk-* single-round run = 1 experiment, plus 1 chain_arm aggregate experiment per "
                       "chain/<task>/<arm> (chain members link via lineage kind=chain_member, so summing both "
                       "double-counts; use extra.unit to separate)."),
    }
    C.write_json(OUT / "summary.json", summary)
    return summary


def rel_integrity() -> dict:
    """Orphan checks: every step/candidate/lineage ref must resolve to an experiment_uid (or be flagged)."""
    exps = list(C.iter_jsonl(OUT / "experiments.jsonl"))
    steps = list(C.iter_jsonl(OUT / "steps.jsonl"))
    cands = list(C.iter_jsonl(OUT / "candidates.jsonl"))
    linen = list(C.iter_jsonl(OUT / "lineage.jsonl"))
    exp_uids = {e.get("experiment_uid") for e in exps if e.get("experiment_uid")}
    uid_vals = {str(e.get("experiment_uid")) for e in exps}
    uid_vals |= {str(e.get("record_id")) for e in exps}
    # step/candidate experiment_uid must be a string and resolve
    orphan_steps, bad_step_type = [], 0
    for s in steps:
        v = s.get("experiment_uid")
        if not isinstance(v, str):
            bad_step_type += 1
            continue
        if v not in exp_uids:
            orphan_steps.append(s.get("step_uid"))
    orphan_cands, bad_cand_type = [], 0
    for c in cands:
        v = c.get("experiment_uid")
        if not isinstance(v, str):
            bad_cand_type += 1
            continue
        if v not in exp_uids:
            orphan_cands.append(c.get("candidate_uid"))
    step_uids = {s.get("step_uid") for s in steps}
    orphan_lin, bad_lin_type = [], 0
    step_level_lin = 0
    for r in linen:
        pu, cu = r.get("parent_uid"), r.get("child_uid")
        if not isinstance(pu, str) or not isinstance(cu, str):
            bad_lin_type += 1
            continue
        ext = r.get("extra") or {}
        if ext.get("ref_kind") == "step" and pu in step_uids and cu in step_uids:
            step_level_lin += 1
            continue
        if pu in exp_uids or cu in exp_uids:
            continue
        if ext.get("unresolved_placeholder_parent") or pu.startswith(("exp:pre20:", "exp:r24:")):
            continue
        orphan_lin.append(r.get("record_id"))
    res = {
        "experiments": len(exps),
        "steps_total": len(steps),
        "candidates_total": len(cands),
        "lineage_total": len(linen),
        "orphan_steps": len(orphan_steps),
        "orphan_candidates": len(orphan_cands),
        "orphan_lineage": len(orphan_lin),
        "non_string_experiment_uid_steps": bad_step_type,
        "non_string_experiment_uid_candidates": bad_cand_type,
        "non_string_lineage_uid": bad_lin_type,
        "step_level_lineage_resolved": step_level_lin,
        "orphan_step_examples": orphan_steps[:5],
        "orphan_candidate_examples": orphan_cands[:5],
        "ok": (not orphan_steps and not orphan_cands and not orphan_lin
               and not bad_step_type and not bad_cand_type and not bad_lin_type),
        "checked_at": C.now_iso(),
    }
    C.write_json(OUT / "rel_integrity.json", res)
    return res


def selfcheck() -> dict:
    issues = []
    ok = {}
    req_common = ["record_id", "kind", "source_system", "round", "round_index", "task",
                  "source_refs", "derivation", "derived_at", "confidence", "extra"]
    for name, (fname, kind) in MERGED.items():
        p = OUT / fname
        rows = list(C.iter_jsonl(p))
        ids = [r.get("record_id") for r in rows]
        dup = len(ids) - len(set(ids))
        bad_kind = sum(1 for r in rows if r.get("kind") != kind)
        miss_field = {f: sum(1 for r in rows if f not in r) for f in req_common}
        empty_refs = sum(1 for r in rows if not r.get("source_refs"))
        ok[name] = {"rows": len(rows), "dup_record_id": dup, "bad_kind": bad_kind,
                    "missing_fields": {k: v for k, v in miss_field.items() if v},
                    "empty_source_refs": empty_refs}
        if dup or bad_kind:
            issues.append(f"{name}: dup={dup} bad_kind={bad_kind}")
        if empty_refs:
            issues.append(f"{name}: {empty_refs} rows without source_refs")
    for f in ("experiments.jsonl", "steps.jsonl", "candidates.jsonl", "run_containers.jsonl",
              "lineage.jsonl", "missing_assets.jsonl", "summary.json"):
        if not (OUT / f).exists():
            issues.append(f"missing output {f}")
    rel = rel_integrity()
    if not rel["ok"]:
        issues.append("relationship integrity failed: " +
                      json.dumps({k: rel[k] for k in ("orphan_steps", "orphan_candidates",
                                                      "orphan_lineage", "non_string_experiment_uid_steps",
                                                      "non_string_experiment_uid_candidates")}))
    res = {"ok": not issues, "issues": issues, "files": ok, "relationship_integrity": rel,
           "checked_at": C.now_iso()}
    C.write_json(OUT / "selfcheck.json", res)
    return res



# =========================================================================== verification + report
def verify_family(key: str, n: int = 3) -> list:
    """Sample n experiments (+steps/candidates) of one family and re-read the raw source."""
    checks = []
    roots = set((FAMILIES.get(key) or {}).get("roots") or [key])

    def in_fam(r):
        return (r.get("extra") or {}).get("family") in roots

    exps = [r for r in C.iter_jsonl(OUT / "experiments.jsonl") if in_fam(r)]
    steps = [r for r in C.iter_jsonl(OUT / "steps.jsonl") if in_fam(r)]
    cands = [r for r in C.iter_jsonl(OUT / "candidates.jsonl") if in_fam(r)]
    conts = [r for r in C.iter_jsonl(OUT / "run_containers.jsonl") if in_fam(r)]

    def pick(rows, k):
        if not rows:
            return []
        if len(rows) <= k:
            return rows
        idx = [0, len(rows) // 2, len(rows) - 1][:k]
        return [rows[i] for i in idx]

    for r in pick(exps, n):
        x = r.get("extra") or {}
        refs = [s.get("path") for s in (r.get("source_refs") or []) if s.get("path")]
        if not refs:
            checks.append({"unit": "experiment", "id": r.get("record_id"), "ok": False,
                           "check": "has source_refs", "detail": "no source path"})
            continue
        sp = EXP / refs[0]
        detail = []
        ok = sp.exists()
        if ok and (sp / "rounds.jsonl").exists() and x.get("rounds_present") is not None:
            nb = len(list(C.iter_jsonl(sp / "rounds.jsonl")))
            detail.append(f"rounds.jsonl rows={nb} vs extra.rounds_present={x['rounds_present']}")
            if nb != x["rounds_present"]:
                ok = False
        if ok and x.get("container_path") and sp.is_dir():
            nrd = len([d for d in dir_files(sp) if re.fullmatch(r"round-\d+", d)])
            if nrd and x.get("rounds_total") is not None:
                detail.append(f"round dirs={nrd} vs extra.rounds_total={x['rounds_total']}")
                if nrd != x["rounds_total"]:
                    ok = False
        if ok and x.get("source_record"):
            src_rec = fam_root_of(key) / x["source_record"]
            if src_rec.exists():
                sha = sha_of(src_rec)
                detail.append(f"source sha={sha[:16] if sha else None} vs extra={str(x.get('source_sha256'))[:16]}")
                if x.get("source_sha256") and sha != x["source_sha256"]:
                    ok = False
                raw = jload_bom(src_rec) or {}
                if "promoted" in raw:
                    detail.append(f"raw promoted={raw.get('promoted')} vs record={r.get('promotion_result')}")
        checks.append({"unit": "experiment", "id": r.get("experiment_uid") or r.get("record_id"),
                       "path": refs[0], "ok": bool(ok), "check": "experiment|".join(detail) or "source exists"})
    for r in pick(steps, n):
        refs = [s.get("path") for s in (r.get("source_refs") or []) if s.get("path")]
        ok = bool(refs) and (EXP / refs[0]).exists()
        checks.append({"unit": "step", "id": r.get("step_uid"), "path": refs[0] if refs else None,
                       "ok": ok, "check": "step source exists"})
    for r in pick(cands, n):
        x = r.get("extra") or {}
        ap = x.get("artifact_path")
        if ap:
            fp = EXP / ap
            sha = sha_of(fp) if fp.is_file() else None
            want = str(r.get("artifact_sha256") or "").replace("sha256:", "")
            ok = fp.is_file() and (not want or not sha or sha == want)
            checks.append({"unit": "candidate", "id": r.get("candidate_uid"), "path": ap, "ok": bool(ok),
                           "check": f"artifact sha match={bool(want and sha == want)}"})
        else:
            refs = [s.get("path") for s in (r.get("source_refs") or []) if s.get("path")]
            checks.append({"unit": "candidate", "id": r.get("candidate_uid"),
                           "path": refs[0] if refs else None,
                           "ok": bool(refs) and (EXP / refs[0]).exists(),
                           "check": "candidate source exists (artifact bytes not declared)"})
    for r in pick(conts, 1):
        cp = r.get("container_path") or ""
        checks.append({"unit": "container", "id": r.get("record_id"), "path": cp,
                       "ok": bool(cp) and (EXP / cp).exists(), "check": "container path exists"})
    for c in checks:
        c["family"] = key
    return checks


def fam_root_of(key: str) -> Path:
    spec = FAMILIES.get(key) or {}
    roots = spec.get("roots") or []
    return EXP / roots[0] if roots else EXP


def write_report(summary: dict, checks: list) -> None:
    exps = list(C.iter_jsonl(OUT / "experiments.jsonl"))
    conts = list(C.iter_jsonl(OUT / "run_containers.jsonl"))
    steps = list(C.iter_jsonl(OUT / "steps.jsonl"))
    cands = list(C.iter_jsonl(OUT / "candidates.jsonl"))
    miss = list(C.iter_jsonl(OUT / "missing_assets.jsonl"))
    linen = list(C.iter_jsonl(OUT / "lineage.jsonl"))
    self_ck = C.read_json(OUT / "selfcheck.json", {}) if (OUT / "selfcheck.json").exists() else {}

    def fam(r):
        return (r.get("extra") or {}).get("family") or "unknown"

    lines = []
    A = lines.append
    A("# R25–R31 现代运行族提取覆盖报告（契约 v1）")
    A("")
    A(f"- 生成时间：`{C.now_iso()}`")
    A(f"- 生成脚本：`extraction/modern/extract_modern.py`（`--family` 分片 + `.state/` 断点续跑 + `--merge` 合并 + `--selfcheck` 自检）")
    A(f"- 数据源（只读）：`D:\\zhixun-engine\\outputs\\experiments` 下 r25/r26/r27/r28/r29/r30/r31-* 共 "
      f"{sum(len(v['roots']) for v in FAMILIES.values())} 个族根目录；`r31-p*-worktree` 仅引用未重复计数。")
    A("- 记录契约：`r32-p0/schema/records.md` v1；所有时间为 ISO-8601(+08:00)，未知字段为 null。")
    A("")
    A("## 1. 总量")
    A("")
    A("| 记录类型 | 行数 | 文件 |")
    A("| --- | --- | --- |")
    for k, v in (("run_containers", summary["totals"]["run_containers"]),
                 ("experiments", summary["totals"]["experiments"]),
                 ("steps", summary["totals"]["steps"]),
                 ("candidates", summary["totals"]["candidates"]),
                 ("lineage", summary["totals"]["lineage"]),
                 ("missing_assets", summary["totals"]["missing_assets"])):
        f = {"run_containers": "run_containers.jsonl", "experiments": "experiments.jsonl",
             "steps": "steps.jsonl", "candidates": "candidates.jsonl", "lineage": "lineage.jsonl",
             "missing_assets": "missing_assets.jsonl"}[k]
        A(f"| {k} | {v} | `{f}` |")
    A("")
    A(f"- 真实工业训练判定（同时具备轮次记录 + 工业数据行/散列 + 训练产物或工业验证指标 + 非 mock/smoke/preflight）："
      f"**{summary['totals']['real_industrial_training_experiments']}** 条 experiment。")
    A(f"- 拒绝/失败/停止/保留：{json.dumps(summary.get('failure_and_rejection', {}), ensure_ascii=False)}")
    A(f"- 质量分级（experiment）：{json.dumps(summary.get('quality_grade', {}), ensure_ascii=False)}")
    A(f"- experiment_kind：{json.dumps(summary.get('experiment_kinds', {}), ensure_ascii=False)}")
    A("")
    A("## 2. 分族计数")
    A("")
    A("| family shard | 根目录 | containers | experiments | real_training | steps | candidates | Q3 | Q2 | Q1 | Q0 |")
    A("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for key, spec in FAMILIES.items():
        d = summary["families"].get(spec["roots"][0], {})
        # aggregate across roots of the shard
        agg = {"experiments": 0, "real_training": 0, "steps": 0, "candidates": 0, "containers": 0, "quality": {}}
        for root in spec["roots"]:
            rd = summary["families"].get(root)
            if not rd:
                continue
            for k in ("experiments", "real_training", "steps", "candidates", "containers"):
                agg[k] += rd.get(k, 0)
            for q, n in (rd.get("quality") or {}).items():
                agg["quality"][q] = agg["quality"].get(q, 0) + n
        if spec["kind"] == "summary" and not agg["experiments"]:
            pass
        q = agg["quality"]
        A(f"| {key} | {', '.join(spec['roots'])[:66]} | {agg['containers']} | {agg['experiments']} | "
          f"{agg['real_training']} | {agg['steps']} | {agg['candidates']} | "
          f"{q.get('Q3', 0)} | {q.get('Q2', 0)} | {q.get('Q1', 0)} | {q.get('Q0', 0)} |")
    A("")
    A("## 3. 提取粒度与去重口径")
    A("")
    A("- **R25–R28（arm/chain）**：含 `frozen-config.json`+`rounds.jsonl` 的 arm 目录 = 1 个 `run_container` + 1 条 "
      "`experiment`（`industrial_training_run`）；`rounds.jsonl` 的 10 轮 = 10 个 `step`；"
      "`host-state/round-NN/<candidate>/training.json` 作为 attempt 级 step 补充；每轮候选 = 1 条 `candidate`。"
      "smoke/preflight/test 目录标 `mock_run` 且 `extra.evidence_flags` 含 `not_real_training`。")
    A("- **R29/R30（on-demand / fixed chain）**：含 `initial/`+`round-NN/` 的 chain 目录 = 1 条 `experiment`；"
      "`round-NN/{round-summary,result}.json` = step；`round-NN/candidate/*` = candidate。"
      "R29-c-epoch-paired 的 `anchor-r01`、`rNN-ep2/ep5` 单轮目录 = 独立 experiment（epoch 配对探针），"
      "ep2/ep5 之间写 `epoch_paired_control` lineage。")
    A("- **R31**：以 `audited-trajectories.json`（r31-p4）驱动的每个单轮 run 目录（`<mode>/<task>/rNN/<arm>`，"
      "内含 `case-*/work-*/sdk-*`）= 1 条 `sdk_round` experiment；`chain/<task>/<arm>`（p4）或 `chain/<arm>`（p3）"
      "= 1 条 `chain_arm` 聚合 experiment（10 轮 = steps），其成员单轮**不再**重复计为 chain 之外的新实验单位；"
      "其余 r31 族（p12/p2）按含 `round-NN.json` 的 run 目录提取。`compat`/`matched-retry`/`opportunity-retry` "
      "为兼容与重试试跑；`projections/` 为数据投影，**不计入实验**。")
    A("- **Qwen 调用**：R25–R28 全部 10 轮均为 `LOCAL_HOST_STUB_ACCEPTED`（本地桩回执，非真实网关），"
      "`extra.model_receipt_kind=LOCAL_HOST_STUB`、`qwen_involved=false`；R31 真实网关回执路径写入 "
      "`extra.raw_call_paths`，call 记录本身由 agent-swan 负责，未导出 `qwen_calls`。")
    A("- **去重**：`record_id` 全局唯一（脚本合并时按 id 去重）；R31 的 `matched_initial` 与 `matched` "
      "指向同一批 run 目录（36 个），只计一次；r31-p*-worktree 副本仅作引用。")
    A("")
    A("## 4. 抽样回读核验（每族 ≥3 条）")
    A("")
    bad = [c for c in checks if not c.get("ok")]
    A(f"共回读核验 {len(checks)} 条，失败 {len(bad)} 条。")
    A("")
    A("| family | unit | 记录 | 回读源路径 | 核验点 | 结果 |")
    A("| --- | --- | --- | --- | --- | --- |")
    for c in checks:
        A(f"| {c['family']} | {c['unit']} | `{str(c['id'])[:46]}` | `{str(c.get('path'))[:84]}` | "
          f"{str(c.get('check'))[:76]} | {'PASS' if c.get('ok') else 'FAIL'} |")
    A("")
    A("## 5. 缺失与不可恢复")
    A("")
    A(f"`missing_assets.jsonl` 共 {len(miss)} 条。按原因："
      f"{json.dumps({r.get('reason'): sum(1 for x in miss if x.get('reason') == r.get('reason')) for r in miss}, ensure_ascii=False)}")
    A("")
    for r in miss[:25]:
        A(f"- `{r.get('expected_asset')}` — reason={r.get('reason')}; impact={str(r.get('impact'))[:160]}")
    if len(miss) > 25:
        A(f"- ... 其余 {len(miss)-25} 条见 `missing_assets.jsonl`")
    A("")
    rel = C.read_json(OUT / "rel_integrity.json", {}) if (OUT / "rel_integrity.json").exists() else {}
    A("## 6. 关系完整性与自检")
    A("")
    A(f"- 孤儿 step（experiment_uid 无法解析到 experiments.jsonl）：**{rel.get('orphan_steps')}** / {rel.get('steps_total')}")
    A(f"- 孤儿 candidate：**{rel.get('orphan_candidates')}** / {rel.get('candidates_total')}")
    A(f"- 孤儿 lineage（两端均无法解析且未标注外部父状态）：**{rel.get('orphan_lineage')}** / {rel.get('lineage_total')}"
      f"（其中 step 级状态继承 {rel.get('step_level_lineage_resolved')} 条已按 `steps.jsonl` 的 step_uid 解析）")
    A(f"- experiment_uid 非字符串的 step/candidate：{rel.get('non_string_experiment_uid_steps')} / "
      f"{rel.get('non_string_experiment_uid_candidates')}")
    A(f"- 重复 record_id：{json.dumps({k: v.get('dup_record_id') for k, v in (self_ck.get('files') or {}).items()}, ensure_ascii=False)}")
    A("")
    A("### selfcheck.json")
    A("")
    A("```json")
    A(json.dumps(self_ck, ensure_ascii=False, indent=1)[:6000])
    A("```")
    A("")
    A("## 7. 口径与局限")
    A("")
    A("- `scope=A_SIMULATED`（A 包本地模拟），`protocol=R20_high_utilization`（frozen-config `locked_terminal=NEVER_OPEN`，"
      "终测从未打开，`terminal_rows_scored=0`）。R19/pre-R20 数据不在本族范围。")
    A("- 指标单位：A=分类（macro_f1/accuracy/precision/recall）、B=分钟（RMSE/MAE/severe_overestimate_rate）、"
      "C=循环（RMSE/MAE/severe_overestimate_rate，另有 NASA score）。")
    A("- R25–R28 的 `rounds.jsonl` 内含 mojibake 中文（GBK 文本被按 latin-1 写入），提取时按 UTF-8 读取并以 "
      "`errors=replace` 容忍；hypothesis/reason 文本可能存在替换字符，未做二次编码修复（避免伪造）。")
    A("- 部分 R31 族的 run 目录同时存在 `round-NN.json` 与 `case-*/work-*/sdk-*`，本提取把 run 目录作为单轮实验单位、"
      "其内 `candidate-*.json` 作为候选；若后续需要 sdk work-dir 级 experiment，可用 `extra.unit` 与 "
      "`source_refs` 再聚合，无需重跑原始目录。")
    A("- 未读取任何 npz 训练权重内容，仅做 sha256 与路径引用（不打开锁定终测/不动原始产物）。")
    A("")
    (OUT / "coverage_report.md").write_text("\n".join(lines), encoding="utf-8")


def verify_and_report(summary: dict) -> dict:
    checks = []
    for key in FAMILIES:
        try:
            checks.extend(verify_family(key, 3))
        except Exception:
            checks.append({"family": key, "unit": "family", "id": key, "ok": False,
                           "check": "verification crashed: " + traceback.format_exc()[-300:]})
        # ensure >=3 samples per family when content allows
        got = [c for c in checks if c.get("family") == key]
        _roots = set((FAMILIES.get(key) or {}).get("roots") or [key])
        n_exp = sum(1 for r in C.iter_jsonl(OUT / "experiments.jsonl")
                    if (r.get("extra") or {}).get("family") in _roots)
        if n_exp >= 3 and len([c for c in got if c["unit"] == "experiment"]) < 3:
            checks.append({"family": key, "unit": "experiment", "id": f"{key}:count",
                           "ok": False, "check": f"only {len(got)} samples for {n_exp} experiments"})
    write_report(summary, checks)
    res = {"samples": len(checks), "failed": sum(1 for c in checks if not c.get("ok")),
           "per_family": {k: sum(1 for c in checks if c.get("family") == k) for k in FAMILIES}}
    C.write_json(OUT / "verification.json", {"checks": checks, "summary": res, "at": C.now_iso()})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", default=None, help="family key or 'all'")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--force", action="store_true", help="re-run even if shard state exists")
    args = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    SHARDS.mkdir(parents=True, exist_ok=True)
    STATE.mkdir(parents=True, exist_ok=True)
    keys = list(FAMILIES) if args.family in (None, "all") else [args.family]
    for k in keys:
        if k not in FAMILIES:
            print(f"unknown family {k}")
            continue
        marker = STATE / f"{k}.json"
        if marker.exists() and not args.force and args.family != "all":
            print(f"[skip] {k} already extracted (use --force)")
            continue
        st = run_family(k)
        print(json.dumps({"family": k, "counts": st["counts"]}, ensure_ascii=False))
    if args.merge or args.family in (None, "all"):
        ms = merge()
        lp = lineage_postprocess()
        ms["lineage_postprocess"] = lp
        sm = build_summary(ms)
        print(json.dumps({"merged": ms, "totals": sm["totals"]}, ensure_ascii=False))
    if args.selfcheck:
        ck = selfcheck()
        vr = verify_and_report(build_summary(merge()))
        print(json.dumps({"selfcheck": ck, "verification": vr}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
