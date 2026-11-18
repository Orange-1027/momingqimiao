"""Release-only controls for the existing Workspace v2 entry."""
from contextlib import contextmanager
import json
from pathlib import Path
import signal
import time

from baselines.data import read_dataset
from baselines.train import classification_detail


def campaign_for(rnd, records, parent):
    """Bind to host run_id when present, else the host-scoped completed journal."""
    supplied = getattr(rnd, "frame", {}).get("run_id")
    if supplied is not None:
        return supplied
    if rnd.round_index == 1:
        return "host-journal-" + parent["checkpoint_sha256"]
    matches = set()
    for item in records:
        config = item.get("configuration")
        commit = config.get("history_commit") if isinstance(config, dict) else None
        if (isinstance(commit, dict) and commit.get("round") == rnd.round_index - 1
                and commit.get("dataset") == rnd.dataset_key and item.get("selected_artifact_id") == parent["artifact_id"]
                and commit.get("selected_parent") == parent and isinstance(commit.get("campaign"), str)):
            matches.add(commit["campaign"])
    return next(iter(matches)) if len(matches) == 1 else None


@contextmanager
def training_window(rnd, started):
    """Reserve time for protocol completion under a host-provided wall limit."""
    limit = getattr(rnd, "wall_seconds", None)
    if rnd.round_index > 10:
        raise TimeoutError("checkpoint_budget_exhausted")
    if type(limit) not in (int, float) or limit <= 0:
        yield
        return
    remaining = limit - (time.monotonic() - started) - min(15, max(5, limit / 10))
    if remaining <= 0:
        raise TimeoutError("training_window_exhausted")
    if not hasattr(signal, "setitimer"):
        yield
        return

    def expire(_signum, _frame):
        raise TimeoutError("training_window_exhausted")

    previous = signal.signal(signal.SIGALRM, expire)
    try:
        signal.setitimer(signal.ITIMER_REAL, remaining)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def gas_risk(rnd, parent, candidate):
    rule = json.loads(Path(__file__).with_name("trial2-gas-risk.json").read_bytes())
    data = read_dataset(rnd.data.validation_path, "classification", parent.meta["classes"],
                        parent.meta["paths"])
    before, after = (classification_detail(model, data) for model in (parent, candidate))
    classes = after["confusion_labels"]
    a, b = before["classes"], after["classes"]
    supported = (after["n_samples"] >= rule["min_total"]
                 and all(b[c]["support"] >= n for c, n in zip(classes, rule["min_true_support"]))
                 and all(b[classes[i]]["predicted_support"] >= rule["min_r6_predicted_support"] for i in (3, 5)))
    checks = {"support": supported,
              "fixed6_gain": after["macro_f1_fixed6"]-before["macro_f1_fixed6"] >= rule["min_delta_h1"],
              "accuracy": after["accuracy"] >= before["accuracy"] - rule["max_accuracy_drop"],
              "recall_1": b[classes[0]]["recall"] >= a[classes[0]]["recall"] - rule["max_recall_1_drop"],
              "recall_4": b[classes[3]]["recall"] >= a[classes[3]]["recall"] - rule["max_recall_4_drop"],
              "worst_f1": min(v["f1"] for v in b.values()) >= min(v["f1"] for v in a.values()) - rule["max_worst_f1_drop"]}
    for i, index in ((4, 3), (6, 5)):
        c = classes[index]
        checks[f"precision_{i}"] = b[c]["precision"] >= max(
            rule[f"min_precision_{i}"], a[c]["precision"] - rule[f"max_precision_{i}_drop"])
    return {"passed": all(checks.values()), "checks": checks, "parent": a, "candidate": b}
