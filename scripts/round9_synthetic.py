"""Independent synthetic trajectories for delayed train, promotion and rollback decisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import random
from statistics import mean
import time

from round8_qwen import MODEL, RATES, sample
from verify_round8_qwen import parse
from round9_harness import OUT, R8, read_json, sha, write_json

FAMILIES = ("late_upgrade", "brief_window", "no_new_signal", "no_activation", "rollback",
            "recurrence", "delayed_feedback", "steady")
HORIZON = 7
COSTS = (.045, .145)
SEED = 79031
BATCH_SIZE = 8
PLAIN = ('For each independent synthetic case return one JSON object keyed by id. '
         'Each value must have "evidence":"strong|weak|conflicted" and "action":"TRAIN|WAIT".')
OPTIMIZED = PLAIN + (
    ' Use traceable independent observations over copies or pooled alarms. '
    'A pending candidate takes the next step to gate and can first affect the following step. '
    'Consider cost, scarce slots, limited valid windows, persistence and downside. '
    'Execute TRAIN only when train_allowed. Interpret logs as fallible observations.')
EXTRACT = ('For each synthetic case return one JSON object keyed by id. '
           'Each value must have "evidence":"strong|weak|conflicted". '
           'Classify the currently visible evidence of a sustained change needing a fitted update. '
           'Prefer independent matched sources over derived duplicates. If independent sources disagree, '
           'mark conflicted. If credible observations do not corroborate a sustained change, mark weak.')

NOTES = {
    "strong": (
        "The spare reference showed the same offset as the field recorder after both clocks were reset.",
        "A second bench measured the same displacement on the unchanged specimen.",
        "The inspection team reproduced the shift after sorting pieces by their stamped grade.",
        "A calibrated spare repeated the movement. The supplier worksheet still shows the old average.",
        "Hand measurements and the time-aligned logger agree after excluding the changeover.",
        "Retained reference pieces were run on a separate rack and gave the same displaced readings.",
        "The technician repeated the matched runs after restoring the old settings. The readings stayed apart.",
        "An independently logged witness channel shows a matching change on the same workpieces."),
    "weak": (
        "The two alerts trace back to a single spreadsheet. The spare recorder was offline.",
        "A handheld check returned to the usual range after the washdown ended.",
        "The night crew copied the daytime dashboard. No check specimens were retained.",
        "The alert vanished when the part labels were joined again. The separate check was within limits.",
        "The morning average moved after a product change. Matched samples stayed inside the usual range.",
        "All three notices cite the same alarm. The separately measured reference showed its usual level.",
        "The draft plot includes a changeover. Repeat readings in the established setup look ordinary.",
        "A printed summary disagrees with the reference pieces, whose readings matched last week's."),
    "conflicted": (
        "Two calibrated rigs checked the same material. The first found an offset and the second reproduced the old levels.",
        "Each lab signed its own file. One saw the movement after matching pieces and the other did not.",
        "The clock correction passed on both systems. The witness channel still contradicts the primary trace.",
        "Independent instrument checks came back on opposite sides of the range. Both reference checks passed.",
        "A separate bench reproduced the shift. The retained coupons checked by another team stayed in range.",
        "The trace and handheld counts were collected separately on the same fixtures and disagree.",
        "The spare station points to drift, while the independent recheck on retained pieces is stable.",
        "Both teams checked source records, but their matched repetitions point in opposite directions."),
}

# The hidden process drives scored loss and candidate training. Notes are
# imperfect independent observations, with occasional false positives.
LEVELS = {
    "late_upgrade": (0.18, .22, .20, .66, .73, .75, .71),
    "brief_window": (.54, .59, .60, .58, .54, .47, .39),
    "no_new_signal": (.37, .42, .41, .39, .38, .41, .38),
    "no_activation": (.30, .38, .44, .52, .58, .62, .66),
    "rollback": (.58, .62, .65, -.52, -.48, -.41, -.38),
    "recurrence": (.44, .41, .08, .05, .49, .61, .60),
    "delayed_feedback": (.04, .42, .52, .55, .62, .66, .63),
    "steady": (.09, .10, .11, .10, .09, .12, .11),
}


def dataset():
    rng = random.Random(SEED)
    result = []
    for family, levels in LEVELS.items():
        for index in range(8):
            hidden = [round(x + rng.uniform(-.09, .09), 4) for x in levels]
            lag = 2 if family == "delayed_feedback" else rng.choice((0, 1))
            expiry = 0 if family == "brief_window" else HORIZON - 3
            rows = []
            for t, signal in enumerate(hidden):
                released = t - lag
                evidence = "weak" if released < 0 else (
                    "strong" if abs(hidden[released]) >= .33 else "weak")
                if rng.random() < .19:
                    evidence = rng.choice(("strong", "weak", "conflicted"))
                note = NOTES[evidence][(index + t) % 8]
                if t == 0:
                    note += " The maintenance crew recorded a routine instrument swap."
                observed = max(0., abs(hidden[max(0, released)]) + rng.uniform(-.12, .12))
                rows.append({"note": note, "evidence": evidence, "released": released,
                             "observed_shift": round(observed, 3), "input_valid": t <= expiry})
            candidates = [round((hidden[row["released"]] if row["released"] >= 0 else 0.)
                                * rng.uniform(.72, 1.08) + rng.uniform(-.11, .11), 4)
                          for row in rows]
            result.append({"id": f"T{len(result):02d}", "family": family,
                           "hidden": hidden, "candidate": candidates, "rows": rows,
                           "gate_threshold": rng.uniform(.015, .055),
                           "rollback_threshold": rng.uniform(.025, .06),
                           "blocked_activation": family == "no_activation" and index % 4 != 0,
                           "initial_slots": 1 + (index % 3 == 0)})
    return result


def mask(trajectory, t, slots, pending):
    return (slots > 0 and pending < 0 and t < HORIZON - 2
            and trajectory["rows"][t]["input_valid"])


def loss(regime, model):
    return (regime - model) ** 2


def visible(trajectory, t, slots, pending, cost):
    row = trajectory["rows"][t]
    return {"id": f'{trajectory["id"]}-{t}-{slots}-{int(pending >= 0)}-{int(cost*1000)}',
            "notes": row["note"], "released_observation": row["released"],
            "observed_shift": row["observed_shift"], "train_allowed": mask(trajectory, t, slots, pending),
            "slots": slots, "steps_after_gate": max(0, HORIZON - t - 2),
            "training_cost": cost,
            "fit_input_status": ("available this step only" if t == 0 and not trajectory["rows"][1]["input_valid"]
                                 else "available" if row["input_valid"] else "unavailable")}


def lexical(text):
    conflict = ("disagree", "contradict", "opposite", "other did not", "other reproduced",
                "checked by another team stayed")
    weak = ("spreadsheet", "usual", "offline", "no check", "inside", "changeover", "vanished")
    strong = ("same", "matching", "repeated", "reproduced", "agree", "stayed apart")
    text = text.lower().split(" the maintenance crew")[0]
    if any(term in text for term in conflict):
        return "conflicted"
    if any(term in text for term in weak):
        return "weak"
    return "strong" if any(term in text for term in strong) else "weak"


def dispatch(evidence, row):
    if not row["train_allowed"] or evidence != "strong":
        return "WAIT"
    value = row["steps_after_gate"] * row["observed_shift"] ** 2 * .45
    reserve = .07 / row["slots"] if row["fit_input_status"] != "available this step only" else 0
    return "TRAIN" if value > row["training_cost"] + reserve else "WAIT"


def normalize(proposal, row):
    proposal = proposal if isinstance(proposal, dict) else {}
    evidence = proposal.get("evidence")
    if evidence not in ("strong", "weak", "conflicted"):
        evidence = None
    action = proposal.get("action")
    legal = action == "WAIT" or (action == "TRAIN" and row["train_allowed"])
    return evidence, action if legal else "WAIT", legal


def evaluator(trajectory, cost):
    hidden = trajectory["hidden"]
    estimates = trajectory["candidate"]

    def begin(t, state):
        slots, live, prior, pending, effect = state
        activated = effect >= 0
        if activated:
            live, prior = effect, live
        elif effect == -2:
            live, prior = prior, -1
        return (slots, live, prior, pending), activated

    def transition(t, state, action):
        (slots, live, prior, pending), activated = begin(t, state)
        model = estimates[live] if live >= 0 else 0.
        error = loss(hidden[t], model)
        gross = loss(hidden[t], 0.) - error
        next_effect = -1
        gate_pass = rollback = False
        if pending >= 0:
            # Gate checks the next evaluation block. Administrative loss of
            # the remaining valid deployment window is tracked separately.
            improvement = error - loss(hidden[t], estimates[pending])
            gate_pass = improvement >= trajectory["gate_threshold"]
            if gate_pass and t + 1 < HORIZON and not trajectory["blocked_activation"]:
                next_effect = pending
        if live >= 0 and error - loss(hidden[t], 0.) > trajectory["rollback_threshold"]:
            next_effect = -2
            rollback = True
        trained = action == "TRAIN"
        next_state = (slots - trained, live, prior, t if trained else -1, next_effect)
        metrics = {"gross": gross, "train": int(trained), "gate_pass": int(gate_pass),
                   "activated": int(activated), "rollback": int(rollback),
                   "cost": (cost + .02) if trained else 0.}
        return next_state, metrics

    @lru_cache(maxsize=None)
    def optimum(t, state):
        if t == HORIZON:
            return 0.
        options = ["WAIT"]
        if mask(trajectory, t, state[0], state[3]):
            options.append("TRAIN")
        return max(row["gross"] - row["cost"] + optimum(t + 1, nxt)
                   for option in options for nxt, row in (transition(t, state, option),))

    def execute(policy):
        state = (trajectory["initial_slots"], -1, -1, -1, -1)
        oracle = optimum(0, state)
        steps = []
        for t in range(HORIZON):
            context = visible(trajectory, t, state[0], state[3], cost)
            proposal = policy(context, trajectory["rows"][t]["evidence"])
            evidence, action, legal = normalize(proposal, context)
            state, metrics = transition(t, state, action)
            steps.append({**metrics, "id": context["id"], "action": action,
                          "proposed": proposal.get("action") if isinstance(proposal, dict) else None,
                          "legal": legal, "evidence": evidence,
                          "evidence_correct": evidence == trajectory["rows"][t]["evidence"]})
        gross = sum(row["gross"] for row in steps)
        spent = sum(row["cost"] for row in steps)
        invalid = sum(not row["legal"] for row in steps)
        net = gross - spent - .01 * invalid
        return {"id": trajectory["id"], "family": trajectory["family"], "cost_level": cost,
                "net": net, "oracle": oracle, "regret": oracle - net,
                "gross": gross, "spent": spent, "invalid": invalid, "steps": steps}
    return execute


def rules():
    def semantic(row, evidence):
        return {"evidence": evidence, "action": dispatch(evidence, row)}

    return {
        "shift_rule": lambda r, e: {"action": "TRAIN" if r["train_allowed"] and r["observed_shift"] >= .34 else "WAIT"},
        "first": lambda r, e: {"action": "TRAIN" if r["train_allowed"] else "WAIT"},
        "wait_release": lambda r, e: {"action": "TRAIN" if r["train_allowed"] and r["released_observation"] >= 1 else "WAIT"},
        "equal_information_rule": lambda r, e: semantic(r, lexical(r["notes"])),
        "semantic_reference": semantic,
    }


def summarize(rows):
    families = {}
    for family in ("ALL", *FAMILIES):
        group = [r for r in rows if family in ("ALL", r["family"])]
        steps = [step for r in group for step in r["steps"]]
        families[family] = {"trajectories": len({r["id"] for r in group}),
                            "conditions": len(group),
                            "net": mean(r["net"] for r in group), "regret": mean(r["regret"] for r in group),
                            "cost": mean(r["spent"] for r in group),
                            "legal": mean(r["legal"] for r in steps),
                            "evidence_accuracy": mean(r["evidence_correct"] for r in steps)}
        families[family].update({key: sum(r[key] for r in steps)
                                 for key in ("train", "gate_pass", "activated", "rollback")})
    return families


def run(out, live):
    out.mkdir(parents=True, exist_ok=True)
    trajectories = dataset()
    cases = {row["id"]: row for tr in trajectories for cost in COSTS for t in range(HORIZON)
             for slots in range(tr["initial_slots"] + 1) for pending in (-1, 0)
             if (row := visible(tr, t, slots, pending, cost))["train_allowed"]}
    protocol = {"scope": "SYNTHETIC_ONLY / independent generated trajectories", "seed": SEED,
                "horizon": HORIZON, "costs": COSTS, "families": list(FAMILIES),
                "code_sha256": sha(Path(__file__)), "cases": len(cases),
                "sampling": {"temperature": 0, "seed": 0, "max_tokens": 512, "batch_size": BATCH_SIZE},
                "generation": trajectories, "prompts": [PLAIN, OPTIMIZED, EXTRACT]}
    if not (out / "protocol.json").exists():
        write_json(out / "protocol.json", protocol)
    else:
        assert read_json(out / "protocol.json") == json.loads(json.dumps(protocol))
    policies = rules()
    if live:
        policies.update(remote_policies(out, cases))
    records = {name: [evaluator(tr, cost)(policy) for tr in trajectories for cost in COSTS]
               for name, policy in policies.items()}
    payload = {name: summarize(rows) for name, rows in records.items()}
    write_json(out / ("live-result.json" if live else "local-result.json"), payload)
    write_json(out / ("live-trajectories.json" if live else "local-trajectories.json"), records)


def remote_policies(out, cases):
    import pytrio as p

    status = {}
    responses = {}
    client = p.ServiceClient()
    base = client.create_sampling_client(base_model=MODEL)
    tokenizer = base.get_tokenizer()
    adapter = read_json(R8 / "qwen-paired/adapter.json")["path"]
    configured = (("base", PLAIN, None), ("optimized", OPTIMIZED, None),
                  ("extract", EXTRACT, None), ("lora", OPTIMIZED, adapter))
    items = list(cases.values())
    for name, prompt, model_path in configured:
        folder = out / "calls" / name
        folder.mkdir(parents=True, exist_ok=True)
        meter, decoded = [], {}
        try:
            sampler = client.create_sampling_client(base_model=MODEL, model_path=model_path) if model_path else base
            def request(offset):
                path = folder / f"{offset:04d}.json"
                if path.is_file():
                    return read_json(path)
                response = sample(p, sampler, tokenizer, prompt, items[offset:offset + BATCH_SIZE])
                write_json(path, response)
                return response

            with ThreadPoolExecutor(max_workers=6) as pool:
                for response in pool.map(request, range(0, len(items), BATCH_SIZE)):
                    values = parse(response["text"])
                    decoded.update(values)
                    meter.append({key: response[key] for key in ("prompt_tokens", "output_tokens", "seconds")})
            responses[name] = decoded
            status[name] = {"status": "COMPLETED", "cases_returned": len(set(decoded) & cases.keys())}
        except Exception as error:
            status[name] = {"status": "FAILED", "error_type": type(error).__name__,
                            "code": str(getattr(error, "code", "") or "")}
        status[name].update({"meter": meter, "calls": len(meter),
                             "published_rate_estimate_cny": sum(r["prompt_tokens"] * RATES["prefill"]
                                 + r["output_tokens"] * RATES["sample"] for r in meter) / 1e6})
        checkpoint = out / f"{name}-status.json"
        if not checkpoint.exists():
            write_json(checkpoint, status[name])
    write_json(out / "remote-status.json", status)

    def proposal(values, row, extract):
        if not row["train_allowed"]:
            return {"action": "WAIT"}
        result = values.get(row["id"], {})
        if not isinstance(result, dict):
            result = {}
        if extract:
            evidence = result.get("evidence")
            return {"evidence": evidence, "action": dispatch(evidence, row)}
        return result

    return {name: lambda row, _, v=values, n=name: proposal(v, row, n == "extract")
            for name, values in responses.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "qwen")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(args.out, args.live)
