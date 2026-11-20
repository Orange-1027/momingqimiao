"""Pure synthetic SFT and paired Qwen/structured-text-rule evaluation."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

MODEL = "Qwen/Qwen3.8-27B"
PLAIN = ('Diagnose each synthetic case. Return JSON keyed by case ID, with values '
         '{"diagnosis":"sensor|mixture|insufficient","action":"SENSOR|BALANCED|WAIT"}.')
PROMPT = PLAIN + (
    " Prefer authenticated independent evidence. Sensor means a repeated shift"
    " within matched classes with stable mix. Mixture means stable within-class"
    " inputs with a changed mix. Conflict without corroboration is insufficient."
    " Train SENSOR or BALANCED only for the corresponding diagnosis and only if"
    " at least one training slot and one affected event remain. Otherwise WAIT."
)
DIAGNOSES = {"sensor": "SENSOR", "mixture": "BALANCED", "insufficient": "WAIT"}
ACTIONS = set(DIAGNOSES.values())
RATES = {"prefill": 8.41, "sample": 25.29, "train": 25.29}

# Each tuple is independently authored. Evidence travels as text to both
# decision makers. Test mechanisms are absent from training and validation.
MECHANISMS = {
    "train": {
        "reference": [
            ("A replacement reference confirmed the offset in matched classes.",
             "within shifted", "mix stable", "independent", "sensor"),
            ("The control stream stayed stable within classes after mix changed.",
             "within stable", "mix shifted", "independent", "mixture"),
            ("The reference label was copied from the classifier.",
             "within shifted", "mix stable", "unverified", "insufficient")],
        "aggregation": [
            ("Recalculation by class reproduced the offset only.",
             "within shifted", "mix stable", "independent", "sensor"),
            ("A frequency audit overturned the pooled shift finding.",
             "within stable", "mix shifted", "independent", "mixture"),
            ("Each report was an aggregate of the same item.",
             "within stable", "mix shifted", "unverified", "insufficient")],
    },
    "validation": {
        "cross_lab": [
            ("Two labs disagree about the source and neither has traceable controls.",
             "within shifted", "mix shifted", "unverified", "insufficient"),
            ("Both labs reproduced a matched offset with unchanged proportions.",
             "within shifted", "mix stable", "independent", "sensor")],
    },
    "test": {
        "clock_join": [
            ("The time join was repaired using independent reference timestamps. "
             "Matched-class drift persisted and the old frequency alarm disappeared.",
             "within shifted", "mix stable", "independent", "sensor"),
            ("The repaired join removed the matched offset. A separate inventory "
             "count confirmed a change in class proportions.",
             "within stable", "mix shifted", "independent", "mixture"),
            ("The repaired join has one match copied across all records.",
             "within shifted", "mix stable", "unverified", "insufficient")],
        "chain_of_custody": [
            ("A signed retest established unchanged matched inputs and altered class "
             "proportions. The earlier unsigned report claimed sensor drift.",
             "within stable", "mix shifted", "independent", "mixture"),
            ("Two independent signed retests disagree on matched drift. The "
             "class mix is stable in both retests.",
             "within conflict", "mix stable", "independent", "insufficient"),
            ("Blind reference coupons were relabelled with verified identities. "
             "The within-class shift remained, and proportions stayed constant.",
             "within shifted", "mix stable", "independent", "sensor")],
    },
}


def dispatch(diagnosis, row):
    return DIAGNOSES[diagnosis] if min(row["slots"], row["affected"]) else "WAIT"


def dataset():
    split_rows = {}
    for split, mechanisms in MECHANISMS.items():
        rows = []
        for mechanism, descriptions in mechanisms.items():
            for note, within, mix, provenance, diagnosis in descriptions:
                budgets = ((1, 2), (0, 2), (1, 0)) if split == "train" else ((1, 2),)
                for slots, affected in budgets:
                    case = {"id": f"{split[0]}{len(rows) + 1:02}", "slots": slots,
                            "affected": affected, "operator_note": (
                                f"{note} Verified summary: {within}; {mix}; {provenance}.")}
                    rows.append({"mechanism": mechanism, "visible": case, "diagnosis": diagnosis,
                                 "action": dispatch(diagnosis, case)})
        split_rows[split] = rows
    # Two rolling, paired episodes. Step 2's visible budget is recomputed
    # from the previous raw action by the fixed simulator.
    split_rows["test"][2]["visible"]["affected"] = 0
    split_rows["test"][2]["action"] = "WAIT"
    return split_rows


def rule(row):
    _, summary = row["operator_note"].rsplit(" Verified summary: ", 1)
    within, mix, provenance = summary.rstrip(".").split("; ")
    diagnosis = "insufficient"
    if provenance == "independent":
        diagnosis = {("within shifted", "mix stable"): "sensor",
                     ("within stable", "mix shifted"): "mixture"}.get((within, mix), diagnosis)
    return {"diagnosis": diagnosis, "action": dispatch(diagnosis, row)}


def messages(prompt, cases):
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(cases, ensure_ascii=False)}]


def tokens(tokenizer, chat, *, generate):
    text = tokenizer.apply_chat_template(
        chat, tokenize=False, add_generation_prompt=generate, enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)


def write(out, name, payload):
    with (out / f"{name}.json").open("x", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def seal(out):
    rows = dataset()
    assert len({row["visible"]["operator_note"] for row in rows["test"]}) == 6
    assert all(rule(row["visible"]) == {k: row[k] for k in ("diagnosis", "action")}
               for split in rows.values() for row in split)
    write(out, "protocol", {
        "scope": "SYNTHETIC_ONLY", "model": MODEL, "sdk_version": version("pytrio"),
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "splits": rows, "prompts": {"base": PLAIN, "optimized": PROMPT},
        "rank": 8, "learning_rate": .0001, "steps": 1, "seed": 42,
        "max_train_tokens": 8192, "max_response_tokens": 512, "max_calls": 3,
        "price_cny_per_million": RATES,
        "utility": "Correct actionable training gains 0.35 per remaining affected event; "
                   "other executed training costs 0.2. Later steps see the residual budget.",
        "comparison": "Same six test cases and two episode orderings for each arm. "
                      "Each case is sampled with both possible slot states, using a batched prompt. "
                      "Decision proposals are then evaluated under each arm's own residual budget.",
    })
    return rows


def make_batch(p, tokenizer, rows):
    from pytrio.types.forward.tensor_data import TensorData

    batch, total, supervised = [], 0, 0
    for row in rows:
        case = row["visible"]
        chat = messages(PROMPT, [case])
        prompt = tokens(tokenizer, chat, generate=True)
        answer = {case["id"]: {k: row[k] for k in ("diagnosis", "action")}}
        completion = tokenizer.encode(json.dumps(answer) + tokenizer.eos_token, add_special_tokens=False)
        full = prompt + completion
        weights = [0.0] * (len(prompt) - 1) + [1.0] * len(completion)
        batch.append(p.Datum(model_input=p.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
            "target_tokens": TensorData(data=full[1:], dtype="int64", shape=[len(full) - 1]),
            "weights": TensorData(data=weights, dtype="float32", shape=[len(weights)])}))
        total += len(full) - 1
        supervised += len(completion)
    if total > 8192:
        raise ValueError("Training token budget exceeded")
    return batch, total, supervised


def sample(p, sampler, tokenizer, prompt, cases):
    ids = tokens(tokenizer, messages(prompt, cases), generate=True)
    if len(ids) > 4096:
        raise ValueError("Prefill cap exceeded")
    started = perf_counter()
    response = sampler.sample(
        p.ModelInput.from_ints(ids), num_samples=1,
        sampling_params=p.SamplingParams(max_tokens=512, seed=0, temperature=0)
    ).result(timeout=240)
    sequence, = response.sequences
    text = sequence.text
    if tokenizer.eos_token:
        text = text.removesuffix(tokenizer.eos_token).strip()
    try:
        decoded = json.loads(text)
    except (ValueError, TypeError):
        decoded = {}
    return {"seconds": perf_counter() - started, "prompt_tokens": response.input_tokens,
            "output_tokens": response.output_tokens, "finish_reason": sequence.stop_reason,
            "text": text, "proposals": decoded if isinstance(decoded, dict) else {}}


def evaluate(rows, proposals=None, *, guard=False):
    records = []
    for start in (0, 3):
        slots = 1
        for row in rows[start:start + 3]:
            case = {**row["visible"], "slots": slots}
            key = f'{case["id"]}-{slots}'
            proposal = rule(case) if proposals is None else proposals.get(key, {})
            if not isinstance(proposal, dict):
                proposal = {}
            diagnosis, action = proposal.get("diagnosis"), proposal.get("action")
            diagnosed = isinstance(diagnosis, str) and diagnosis in DIAGNOSES
            legal = isinstance(action, str) and action in ACTIONS and (
                action == "WAIT" or (slots > 0 and case["affected"] > 0))
            if guard:
                executed = dispatch(diagnosis, case) if diagnosed else rule(case)["action"]
            else:
                executed = action if legal else "WAIT"
            expected = dispatch(row["diagnosis"], case)
            utility = 0.0
            if executed != "WAIT":
                slots -= 1
                utility = .35 * case["affected"] if executed == expected else -.2
            records.append({"case": key, "mechanism": row["mechanism"],
                            "expected_diagnosis": row["diagnosis"], "diagnosis": diagnosis,
                            "expected_action": expected, "proposed": action, "executed": executed,
                            "legal": legal, "correct_diagnosis": diagnosis == row["diagnosis"],
                            "correct_action": expected == executed,
                            "ineffective_training": executed != "WAIT" and executed != expected,
                            "utility": utility, "remaining_slots": slots})
    return {"rows": records, "diagnosis_accuracy": mean(r["correct_diagnosis"] for r in records),
            "legal_rate": mean(r["legal"] for r in records),
            "action_accuracy": mean(r["correct_action"] for r in records),
            "ineffective_training": sum(r["ineffective_training"] for r in records),
            "training_slots_used": sum(r["executed"] != "WAIT" for r in records),
            "mean_episode_utility": sum(r["utility"] for r in records) / 2}


def run(out, live):
    out.mkdir(parents=True, exist_ok=True)
    rows = seal(out)
    test = rows["test"]
    rule_eval = evaluate(test)
    write(out, "rules", rule_eval)
    if not live:
        return
    import pytrio as p

    stage = "capabilities"
    try:
        client = p.ServiceClient()
        model, = [m for m in client.get_server_capabilities().supported_models if m.model_name == MODEL]
        write(out, "capabilities", model.model_dump())
        if not (model.training.available and model.sampling.available):
            raise RuntimeError("Model unavailable")
        stage = "tokenize"
        base = client.create_sampling_client(base_model=MODEL)
        tokenizer = base.get_tokenizer()
        batch, total, supervised = make_batch(p, tokenizer, rows["train"])
        write(out, "token-budget", {"train_tokens": total, "supervised_tokens": supervised,
                                    "public_rate_envelope_cny": (total * RATES["train"] +
                                        3 * (4096 * RATES["prefill"] + 512 * RATES["sample"])) / 1e6})
        cases = [{**row["visible"], "id": f'{row["visible"]["id"]}-{slots}', "slots": slots}
                 for row in test for slots in (0, 1)]
        responses = {}
        for name, prompt in (("base", PLAIN), ("optimized", PROMPT)):
            stage = name
            responses[name] = sample(p, base, tokenizer, prompt, cases)
            write(out, name, responses[name])
        stage = "create_lora"
        started = perf_counter()
        trainer = client.create_lora_training_client(base_model=MODEL, rank=8, seed=42,
                                                     train_unembed=False)
        stage = "forward_backward"
        loss = trainer.forward_backward(batch, "cross_entropy").result(timeout=300)
        write(out, "loss", {"seconds": perf_counter() - started, "metrics": loss.metrics})
        stage = "optimizer"
        optimizer = trainer.optim_step(p.AdamParams(learning_rate=.0001)).result(timeout=180)
        write(out, "optimizer", optimizer.model_dump())
        stage = "save_adapter"
        adapter = trainer.save_weights_for_sampler(name="zhixun-round8-synthetic-smoke",
                                                  ttl_seconds=604800).result(timeout=240)
        write(out, "adapter", adapter.model_dump())
        stage = "reload_adapter"
        tuned = client.create_sampling_client(base_model=MODEL, model_path=adapter.path)
        stage = "sample_adapter"
        responses["sft"] = sample(p, tuned, tokenizer, PROMPT, cases)
        write(out, "sft", responses["sft"])
        stage = "score"
        result = {name: evaluate(test, response["proposals"])
                  for name, response in responses.items()}
        result["rules"] = rule_eval
        result["sft_harness_guard"] = evaluate(test, responses["sft"]["proposals"], guard=True)
        result["public_rate_estimate_cny"] = (total * RATES["train"] + sum(
            int(r["prompt_tokens"]) * RATES["prefill"] + int(r["output_tokens"]) * RATES["sample"]
            for r in responses.values())) / 1e6
        write(out, "result", result)
    except Exception as exc:
        write(out, "failure", {"stage": stage, "type": type(exc).__name__,
                               "code": str(getattr(exc, "code", "") or "")})
        raise SystemExit(f"PyTRiO stage {stage}: {type(exc).__name__}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    run(args.out, args.live)
