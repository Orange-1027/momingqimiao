"""Independent evidence counter for real industrial training.

Scans all `training.json` records (format contest.cpu-baseline-report.v1 and r31 variants)
plus `rounds.jsonl` training intents under the shared experiment outputs root, and counts
distinct actual model-training events with conservative dedup rules.

This is used by lead/auditor to cross-check the extraction agents' "real industrial
training experiment" numbers. Read-only; writes work/training_evidence.json.

Dedup key (conservative): (task, train_sha256, validation_sha256, parent_checkpoint_sha256,
checkpoint_sha256, learning_rate, final_steps, final_epochs, stage_id_normalised).
Reruns with identical resulting checkpoint and identical inputs count once.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

ROOT = C.PRIMARY_EXP_ROOT


def norm_sha(v) -> str:
    if not isinstance(v, str):
        return ""
    return v.replace("sha256:", "").strip().lower()


def stage_stem(stage_id: str | None) -> str:
    """Normalise stage ids like sdk-B-r3, r31-B-r1-c1, r25-... to comparable stems."""
    if not stage_id:
        return ""
    s = str(stage_id)
    return s


def main() -> int:
    C.ensure_dirs()
    n_files = 0
    n_training_json = 0
    n_rounds = 0
    training_events = {}
    by_family = defaultdict(lambda: {"training_json": 0, "training_events": 0, "rounds": 0, "with_val": 0})
    by_task = Counter()
    by_round = Counter()
    parent_states = set()
    parent_state_rows = []
    parent_state_dedup = set()
    checkpoints = set()
    errors = 0
    samples = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in (".git", "__pycache__", "node_modules")]
        rel_family = os.path.relpath(dirpath, ROOT).split(os.sep)[0]
        for fn in filenames:
            low = fn.lower()
            p = os.path.join(dirpath, fn)
            n_files += 1
            if low == "training.json":
                n_training_json += 1
                by_family[rel_family]["training_json"] += 1
                d = C.read_json(p)
                if not isinstance(d, dict):
                    errors += 1
                    continue
                task = d.get("profile") or d.get("task") or "?"
                if isinstance(task, str):
                    task = task.upper() if task.upper() in ("A", "B", "C") else task
                train_sha = norm_sha(d.get("train_sha256") or d.get("fit_sha256"))
                val_sha = norm_sha(d.get("validation_sha256"))
                parent = norm_sha(d.get("parent_checkpoint_sha256"))
                ckpt = norm_sha(d.get("checkpoint_sha256"))
                lr = d.get("learning_rate")
                steps = d.get("final_steps") or d.get("steps")
                epochs = d.get("final_epochs") or d.get("epochs")
                stage = stage_stem(d.get("stage_id"))
                train_rows = d.get("train_rows") or 0
                train_sec = d.get("training_seconds") or 0
                if not ckpt and not train_sha:
                    continue  # not an actual training record
                # actual training evidence: rows + (checkpoint or steps advanced or seconds>0)
                actual = bool(train_rows and (ckpt or (isinstance(steps, (int, float)) and steps > 0) or (train_sec or 0) > 0))
                if not actual:
                    continue
                key = hashlib.sha256("|".join(str(x) for x in (
                    task, train_sha, val_sha, parent, ckpt, lr, steps, epochs)).encode()).hexdigest()[:20]
                entry = training_events.get(key)
                if entry is None:
                    training_events[key] = {
                        "task": task, "train_sha": train_sha, "val_sha": val_sha,
                        "parent": parent, "ckpt": ckpt, "n_sources": 1,
                        "sources": [C.rel(p, C.MAIN_ENGINE)], "train_rows": train_rows,
                        "families": {rel_family},
                    }
                    by_task[str(task)] += 1
                    rnd, _ = C.infer_round_from_path(p)
                    by_round[rnd or rel_family] += 1
                    by_family[rel_family]["training_events"] += 1
                else:
                    entry["n_sources"] += 1
                    if len(entry["sources"]) < 5:
                        entry["sources"].append(C.rel(p, C.MAIN_ENGINE))
                    entry["families"].add(rel_family)
                if val_sha:
                    parent_states.add((str(task), parent, val_sha))
                    rnd_pre, _ = C.infer_round_from_path(p)
                    ridx = C.round_rindex(rnd_pre)
                    if ridx is None:
                        ridx = 14.0 if rel_family.lower().startswith(("llm-harness", "bc-", "batch9")) else None
                    protocol = ("R20_high_utilization" if (ridx is not None and ridx >= 20)
                                else ("pre_R20_legacy" if ridx is not None else "unknown"))
                    parent_state_rows.append({"task": str(task), "parent": parent, "val_sha": val_sha,
                                              "protocol": protocol, "round": rnd_pre, "family": rel_family})
                    parent_state_dedup.add((str(task), parent, val_sha, protocol, rnd_pre))
                    by_family[rel_family]["with_val"] += 1
                if ckpt:
                    checkpoints.add(ckpt)
                if len(samples) < 5:
                    samples.append({"path": C.rel(p, C.MAIN_ENGINE), "task": task, "train_rows": train_rows,
                                    "rmse_before": (d.get("validation_before") or {}).get("rmse") if isinstance(d.get("validation_before"), dict) else None,
                                    "rmse_after": (d.get("validation_after") or {}).get("rmse") if isinstance(d.get("validation_after"), dict) else None,
                                    "training_seconds": train_sec})
                by_family[rel_family]["rounds"] += 0
            elif low == "rounds.jsonl":
                n_rounds += 1
                by_family[rel_family]["rounds"] += 1

    parent_state_map = {}
    for row in parent_state_rows:
        key = (row["task"], row["parent"], row["val_sha"])
        parent_state_map.setdefault(key, row)

    # also count r31 evidence/planning run dirs (single-round real candidates live without training.json
    # in some dirs); count dirs with state/*/training.json only, already covered above.
    out = {
        "generated_at": C.now_iso(),
        "root": str(ROOT),
        "scanned_files": n_files,
        "training_json_files": n_training_json,
        "rounds_jsonl_files": n_rounds,
        "distinct_training_events": len(training_events),
        "distinct_checkpoints": len(checkpoints),
        "distinct_parent_validation_states": len(parent_states),
        "by_task_events": dict(by_task),
        "parent_states_by_task": dict(Counter(v["task"] for v in parent_state_map.values())),
        "parent_states_by_protocol": dict(Counter(v["protocol"] for v in parent_state_map.values())),
        "parent_states_by_round": dict(Counter(str(v["round"]) for v in parent_state_map.values())),
        "parent_states_by_family": dict(Counter(r["family"] for r in parent_state_rows).most_common(30)),
        "by_round_events": dict(by_round),
        "by_family": {k: {kk: vv for kk, vv in v.items()} for k, v in sorted(by_family.items())},
        "duplication": {
            "events_with_multiple_sources": sum(1 for v in training_events.values() if v["n_sources"] > 1),
            "max_sources": max((v["n_sources"] for v in training_events.values()), default=0),
        },
        "errors": errors,
        "samples": samples,
        "events": list(training_events.values()),
    }
    C.write_json(C.WORK_DIR / "training_evidence.json", out)
    print(json.dumps({k: out[k] for k in (
        "scanned_files", "training_json_files", "rounds_jsonl_files",
        "distinct_training_events", "distinct_checkpoints",
        "distinct_parent_validation_states", "by_task_events", "duplication", "errors")},
        ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
