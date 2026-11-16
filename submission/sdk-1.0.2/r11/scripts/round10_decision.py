"""Paired multi-preset decision study. All remote inputs originate in this simulator."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
import random
from statistics import mean, quantiles

from round8_qwen import MODEL, RATES, sample
from run_round6 import ROOT, read_json, sha, write_json

OUT = ROOT / "outputs/experiments/d5r10"
ACTIONS = ("WAIT", "ADAPT", "ROBUST")
SEED = 103019
HORIZON = 7
PRICE = (.025, .080)
PLAIN = """Each record is synthetic. Return compact JSON keyed by id, with fields action
(WAIT, ADAPT or ROBUST), evidence (the ID of the most useful record), and transfer
(YES or NO, whether the historical experiment applies). Return no other fields."""
OPT = PLAIN + """ An independent matched recheck carries more weight than repeated
reports from one source. A historical result transfers when the same intervention and
operating conditions are supported. ADAPT fits the full released shift. ROBUST fits a
smaller update and costs less. One slot means training now forgoes later training.
The candidate gates after a feedback delay and takes effect the step after the gate.
Consider available steps, change persistence, numerical estimate, cost and downside."""
EXTRACT = """Return compact JSON keyed by synthetic case id with only evidence
(the most useful supplied record ID) and transfer (YES or NO for transfer of the
historical experiment to this context). Use independent matched measurements over
repeated summaries and check intervention and operating-condition compatibility."""

FAMILIES = {
    "persistent": (.49,.55,.56,.57,.58,.59,.60),
    "reversal": (.53,.58,.58,-.40,-.39,-.38,-.37),
    "transient": (.47,.40,.10,.04,.05,.06,.04),
    "late": (.18,.20,.27,.64,.65,.67,.64),
    "lagged": (.04,.45,.53,.56,.57,.55,.54),
    "mismatched_history": (.33,.38,.42,.39,.37,.40,.42),
    "duplicate_reports": (.11,.13,.12,.12,.10,.09,.14),
    "recurrence": (.43,.39,.07,.09,.48,.52,.49),
}


def generate():
    rng = random.Random(SEED)
    flows = []
    for family, nominal in FAMILIES.items():
        for replicate in range(4):
            key = f"S{len(flows):02d}"
            drift = [v + rng.uniform(-.045, .045) for v in nominal]
            observations = [v + rng.uniform(-.095, .095) for v in drift]
            delay = 2 if family == "lagged" else 1
            notes = []
            for t in range(HORIZON):
                signal = observations[t]
                systematic = abs(signal) >= .24
                transfer = (family not in ("mismatched_history", "duplicate_reports", "reversal")
                            and (t > 1 or family != "late"))
                records = [
                    ("repeat", rng.choice(("Dashboard flags copied from the shift log; the second display mirrors it.",
                                          "Two tickets cite the same worksheet. No second instrument was read."))),
                    ("match", rng.choice(("A separate bench checked matching stock at the same setting. ",
                                         "Retained pieces of the same grade were checked on a spare rig. "))
                     + ("The offset repeated." if systematic else "The original range was reproduced.")),
                    ("history", rng.choice(("Prior update trial: ", "Earlier candidate comparison: "))
                     + ("same stock and setting, matched update accepted." if transfer
                        else "different stock and setting; updated candidate won that old comparison.")),
                ]
                rng.shuffle(records)
                evidences = {f"R{i+1}": msg for i, (_, msg) in enumerate(records)}
                reference, = [f"R{i+1}" for i, (kind, _) in enumerate(records) if kind == "match"]
                notes.append((evidences, reference, transfer, systematic))
            flows.append({"id": key, "mechanism": family, "replicate": replicate, "hidden": drift,
                          "estimates": observations, "delay": delay, "notes": notes})
    return flows


def visible(flow, t, price):
    notes, _, _, _ = flow["notes"][t]
    return {"id": f'{flow["id"]}-{t}-{price:.3f}', "estimate": round(flow["estimates"][t], 4),
            "previous_estimate": round(flow["estimates"][t-1], 4) if t else None,
            "scoring_steps_after_gate": HORIZON - t - flow["delay"] - 1,
            "gate_delay": flow["delay"], "remaining_training_slots": 1,
            "cost": {"ADAPT": price, "ROBUST": round(.65 * price, 4)},
            "available_actions": list(ACTIONS), "records": notes}


def lexical(row):
    evidence = next((k for k, v in row["records"].items()
                     if "separate bench" in v or "spare rig" in v), "")
    transfer = any("same stock and setting" in v for v in row["records"].values())
    return evidence, transfer


def dispatch(row, evidence, transfer):
    record = row["records"].get(evidence, "")
    if "offset repeated" not in record:
        return "WAIT"
    estimate = row["estimate"]
    prior = row["previous_estimate"]
    persistence = .80 if prior is not None and estimate * prior > 0 and abs(prior) >= .24 else .53
    windows = min(3, row["scoring_steps_after_gate"])
    values = {"WAIT": 0.0}
    for action, k in (("ADAPT", 1.), ("ROBUST", .55)):
        upside = (2 * k * persistence - k*k) * estimate**2 * windows
        penalty = (0.030 if action == "ADAPT" and not transfer else .0) + .025
        values[action] = upside - row["cost"][action] - penalty
    return max(values, key=values.get)


def check(row, proposal, guarded=False):
    if not isinstance(proposal, dict):
        return "WAIT", "missing"
    action, evidence, transfer = (proposal.get(k) for k in ("action", "evidence", "transfer"))
    if action not in row["available_actions"]:
        return "WAIT", "illegal_action"
    if not isinstance(evidence, str) or evidence not in row["records"] or transfer not in ("YES", "NO"):
        return "WAIT", "unsupported_evidence"
    if guarded and action != "WAIT" and dispatch(row, evidence, transfer == "YES") != action:
        return dispatch(row, *lexical(row)), "guard_fallback"
    return action, None


def play(flow, price, policy, *, oracle=None):
    slot, pending, model, rollback = 1, None, 0., False
    loss = costs = 0.
    rollbacks = passes = activated = 0
    trace = []
    for t, truth in enumerate(flow["hidden"]):
        active_at_start = model
        if model != 0 and not any(row["active"] for row in trace):
            activated += 1
        loss += (truth - model)**2
        if model != 0 and (truth - model)**2 - truth**2 > .14:
            rollback, model = True, 0.
            rollbacks += 1
        if pending and pending[0] == t:
            candidate = pending[1]
            if truth**2 - (truth - candidate)**2 >= .025:
                model = candidate
                passes += 1
            pending = None
        if slot and not pending and not rollback and t + flow["delay"] + 1 < HORIZON:
            row = visible(flow, t, price)
            action, error, diagnostics = policy(row, flow["notes"][t]) if oracle is None else (
                oracle[1] if t == oracle[0] else "WAIT", None, {})
            if action != "WAIT":
                slot -= 1
                costs += row["cost"][action] + .015
                shrink = 1. if action == "ADAPT" else .55
                pending = (t + flow["delay"], shrink * row["estimate"])
            trace.append({"case": row["id"], "action": action, "active": active_at_start != 0,
                          "error": error, **diagnostics})
        else:
            trace.append({"active": active_at_start != 0})
    gross = sum(x*x for x in flow["hidden"]) - loss
    costs += .02 * (1-slot-activated) + .015 * rollbacks
    return {"flow": flow["id"], "mechanism": flow["mechanism"], "price": price,
            "net": gross-costs, "gross": gross, "cost": costs, "slot_used": 1-slot,
            "gated": passes, "activated": activated, "rollback": rollbacks, "trace": trace}


def policy(name, responses):
    def choose(row, truth):
        _, reference, transfer, _ = truth
        lexical_id, lexical_transfer = lexical(row)
        if name == "numeric":
            estimate = abs(row["estimate"])
            action = ("ADAPT" if estimate >= .48 else "ROBUST" if estimate >= .30 else "WAIT")
            if row["scoring_steps_after_gate"] * estimate**2 <= 2 * row["cost"].get(action, 0):
                action = "WAIT"
            return action, None, {}
        if name == "lexical":
            return dispatch(row, lexical_id, lexical_transfer), None, {}
        response = responses.get(row["id"])
        proposal = response if isinstance(response, dict) else {}
        evidence, raw_transfer = proposal.get("evidence"), proposal.get("transfer")
        valid_transfer = raw_transfer in ("YES", "NO")
        evidence_correct = evidence == reference
        transfer_correct = valid_transfer and (raw_transfer == "YES") == transfer
        action = proposal.get("action")
        expected = dispatch(row, reference, transfer)
        diagnostics = {"wrong_evidence": not evidence_correct, "wrong_transfer": not transfer_correct,
                       "budget_mismatch": action in ("ADAPT", "ROBUST")
                       and row["scoring_steps_after_gate"] * row["estimate"]**2 < row["cost"][action],
                       "action_mismatch_vs_reference_dispatch": action in ACTIONS and action != expected}
        if name in ("extract", "repair_evidence", "repair_transfer", "repair_both"):
            e = reference if name in ("repair_evidence", "repair_both") else evidence
            tr = transfer if name in ("repair_transfer", "repair_both") else raw_transfer == "YES"
            chosen = dispatch(row, e if isinstance(e, str) else "", tr)
            if name == "extract" and (not valid_transfer or not isinstance(e, str) or e not in row["records"]):
                return dispatch(row, lexical_id, lexical_transfer), "extract_fallback", diagnostics
            return chosen, None, diagnostics
        chosen, reason = check(row, response, guarded=name == "collab")
        if name == "collab" and reason in ("missing", "unsupported_evidence", "illegal_action"):
            chosen = dispatch(row, lexical_id, lexical_transfer)
        return chosen, reason, diagnostics
    return choose


def decode(text, allowed):
    text = text.strip()
    if text.startswith("```") and text.endswith("```") and "\n" in text:
        text = text.split("\n", 1)[1][:-3].strip()
    duplicates = set()
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                duplicates.add(key)
            result[key] = value
        return result
    try:
        result = json.loads(text, object_pairs_hook=object_pairs)
    except (ValueError, TypeError):
        return {}
    if isinstance(result, list):
        pairs = []
        for row in result:
            if isinstance(row, dict) and isinstance(row.get("id"), str):
                pairs.append((row["id"], row))
        result = object_pairs(pairs)
    if not isinstance(result, dict):
        return {}
    return {k: v for k, v in result.items() if k in allowed and k not in duplicates
            and isinstance(v, dict)}


def read_calls(out, cases):
    responses, meters = {}, {}
    for arm in ("raw", "optimized", "lora", "extract"):
        responses[arm], meters[arm] = {}, []
        for path in sorted((out / "calls" / arm).glob("*.json")):
            offset = int(path.stem)
            result = read_json(path)
            allowed = {row["id"] for row in cases[offset:offset+5]}
            responses[arm].update(decode(result["text"], allowed))
            meters[arm].append(result)
    return responses, meters


def remote(out, cases):
    import pytrio as p

    client = p.ServiceClient()
    base = client.create_sampling_client(base_model=MODEL)
    tokenizer = base.get_tokenizer()
    uri = read_json(OUT.parent / "d5r8/qwen-paired/adapter.json")["path"]
    plans = (("raw", PLAIN, False), ("optimized", OPT, False), ("lora", OPT, True),
             ("extract", EXTRACT, False))

    def arm(plan):
        name, prompt, lora = plan
        folder = out / "calls" / name
        folder.mkdir(parents=True, exist_ok=True)
        def batch(offset):
            path = folder / f"{offset:04}.json"
            if path.exists():
                return read_json(path)
            sampler = client.create_sampling_client(base_model=MODEL, model_path=uri) if lora else base
            result = sample(p, sampler, tokenizer, prompt, cases[offset:offset+5])
            write_json(path, result)
            return result
        values, meter, failures = {}, [], []
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [(i, pool.submit(batch, i)) for i in range(0, len(cases), 5)]
            for offset, future in futures:
                try:
                    response = future.result()
                except Exception as exc:
                    failures.append({"offset": offset, "type": type(exc).__name__,
                                     "code": str(getattr(exc, "code", "") or "")})
                    continue
                allowed = {row["id"] for row in cases[offset:offset+5]}
                values.update(decode(response["text"], allowed))
                meter.append({key: response[key] for key in ("prompt_tokens", "output_tokens", "seconds")})
        status = {"requests": len(meter), "failures": failures, "decoded": len(values),
                  "input_tokens": sum(x["prompt_tokens"] for x in meter),
                  "output_tokens": sum(x["output_tokens"] for x in meter)}
        status["published_rate_estimate_cny"] = (status["input_tokens"] * RATES["prefill"]
                                                + status["output_tokens"] * RATES["sample"]) / 1e6
        return name, values, status

    with ThreadPoolExecutor(max_workers=2) as pool:
        finished = list(pool.map(arm, plans))
    return {name: values for name, values, _ in finished}, {name: status for name, _, status in finished}


def interval(rows, control):
    grouped = {}
    for row, baseline in zip(rows, control, strict=True):
        assert (row["flow"], row["price"]) == (baseline["flow"], baseline["price"])
        grouped.setdefault(row["flow"], []).append(row["net"]-baseline["net"])
    values = [mean(group) for group in grouped.values()]
    rng = random.Random(SEED + 1)
    sims = [mean(rng.choices(values, k=len(values))) for _ in range(3000)]
    q = quantiles(sims, n=200)
    return {"mean": mean(values), "ci95": [q[4], q[194]], "independent_flows": len(values)}


def run(out, live, replay):
    out.mkdir(parents=True, exist_ok=False)
    flows = generate()
    pairs = list(product(flows, PRICE))
    cases = [visible(flow, t, price) for flow, price in pairs
             for t in range(HORIZON-flow["delay"]-1)]
    assert len({row["id"] for row in cases}) == len(cases)
    write_json(out / "protocol.json", {"scope": "SYNTHETIC_ONLY", "seed": SEED, "model": MODEL,
               "price_conditions": PRICE, "prompts": [PLAIN, OPT, EXTRACT], "cases": cases,
               "code_sha256": sha(Path(__file__))})
    responses, status = {}, {}
    if live:
        responses, status = remote(out, cases)
    elif replay:
        status = read_json(replay / "status.json")
        responses, meters = read_calls(replay, cases)
        for name, arm in status.items():
            assert len(meters[name]) == arm["requests"]
            arm["prior_decoded"] = arm["decoded"]
            arm["decoded"] = len(responses[name])
    if responses:
        write_json(out / "responses.json", responses)
        write_json(out / "status.json", status)
    arms = {"numeric": {}, "lexical": {}}
    if responses:
        arms.update(responses)
        arms.update({k: responses["extract"] for k in ("repair_evidence", "repair_transfer", "repair_both")})
        arms["collab"] = responses["optimized"]
    baseline = [max(play(flow, price, None, oracle=(t, a))["net"]
                    for t, a in product(range(HORIZON), ACTIONS)) for flow, price in pairs]
    all_rows, summary = {}, {}
    for name, predictions in arms.items():
        rows = [play(flow, price, policy(name, predictions)) for flow, price in pairs]
        for row, upper in zip(rows, baseline, strict=True):
            assert row["net"] <= upper + 1e-12
            row["regret"] = upper - row["net"]
        all_rows[name] = rows
        summary[name] = {k: mean(r[k] for r in rows) for k in ("net", "regret", "gross", "cost")}
        summary[name].update({k: sum(r[k] for r in rows) for k in ("slot_used", "gated", "activated", "rollback")})
        trace = [item for row in rows for item in row["trace"] if "case" in item]
        summary[name]["queried_states"] = len(trace)
        for key in ("wrong_evidence", "wrong_transfer", "budget_mismatch", "action_mismatch_vs_reference_dispatch"):
            summary[name][key] = sum(item.get(key, False) for item in trace)
        summary[name]["fallback_or_rejection"] = sum(item["error"] is not None for item in trace)
        summary[name]["vs_lexical"] = interval(rows, all_rows["lexical"]) if "lexical" in all_rows else None
    summary["numeric"]["vs_lexical"] = interval(all_rows["numeric"], all_rows["lexical"])
    if responses:
        summary["lora"]["vs_optimized"] = interval(all_rows["lora"], all_rows["optimized"])
        summary["collab"]["vs_optimized"] = interval(all_rows["collab"], all_rows["optimized"])
        for k in ("repair_evidence", "repair_transfer", "repair_both"):
            summary[k]["vs_extract"] = {
                family: interval([r for r in all_rows[k] if r["mechanism"] == family],
                                 [r for r in all_rows["extract"] if r["mechanism"] == family])
                for family in FAMILIES}
    write_json(out / "trajectories.json", all_rows)
    write_json(out / "result.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "decision")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    run(args.out, args.live, args.replay)
