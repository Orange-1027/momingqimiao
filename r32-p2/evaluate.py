"""Evaluate both samplers on the frozen C-only source-holdout questions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

import pytrio
from lora import MODEL, artifact, digest, tokenize
from run import p1


def parse(text):
    text = text.strip().removesuffix("<|im_end|>").strip()
    try:
        result = json.loads(text)
    except ValueError:
        return {}
    return result if isinstance(result, dict) else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ("run-root", "knowledge", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    args = ap.parse_args()
    spec = Path(__file__).with_name("heldout.json")
    sealed = json.loads((args.run_root / "corpus/admission.json").read_bytes())
    if digest(spec) != sealed["heldout_spec_sha256"]:
        raise ValueError("Holdout changed since admission")
    cases = json.loads(spec.read_bytes())
    rng = random.Random(2707)
    key, questions = {}, []
    for qid, ability, title, answers, correct in cases:
        order = list(range(len(answers)))
        rng.shuffle(order)
        options = {label: answers[i] for label, i in zip("ABCD", order, strict=True)}
        key[qid] = (ability, "ABCD"[order.index(correct)])
        questions.append({"id": qid, "question": title, "choices": options})
    args.output.mkdir(parents=True)
    artifact(args.output / "scoring-contract.json", {"source_sha256": digest(spec), "seed": 0,
                                                      "option_seed": 2707, "source_holdout": "C"})
    adapter = json.loads((args.run_root / "lora/adapter.json").read_bytes())["path"]
    row = p1.rul.read(args.run_root / "industrial/C/r4/E/round-04.json")
    cap, projection = row["r31_experiment"]["capability"], row["projection"]
    # Use protocol-independent method cards in this capability-only quiz.
    context = p1.retrieve(args.knowledge, cap, projection)
    client = pytrio.ServiceClient()
    base = client.create_sampling_client(MODEL)
    tokenizer = base.get_tokenizer()
    tuned = client.create_sampling_client(MODEL, model_path=adapter)
    for arm, sampler in (("Q0", base), ("QK", base), ("QL", tuned)):
        system = "You review industrial experiments. Choose one letter per case. Return exactly one JSON object with the provided case IDs as keys and A/B/C/D as values."
        if arm == "QK":
            system += " Historical methods that may help: " + json.dumps(context, ensure_ascii=False)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(questions, ensure_ascii=False)}]
        prompt = tokenize(tokenizer, messages)
        start = time.monotonic()
        result = sampler.sample(pytrio.ModelInput.from_ints(prompt), num_samples=1,
                                 sampling_params=pytrio.SamplingParams(seed=0, temperature=0,
                                                                        max_tokens=400)).result(timeout=140)
        elapsed = time.monotonic() - start
        response = result.sequences[0].text
        answers = parse(response)
        scores, maxima = Counter(), Counter()
        detail = []
        for qid, (ability, answer) in key.items():
            correct = answers.get(qid) == answer
            maxima[ability] += 1
            scores[ability] += correct
            detail.append({"id": qid, "ability": ability, "expected": answer,
                           "observed": answers.get(qid), "correct": correct})
        output = {"arm": arm, "scores": scores, "denominators": maxima, "correct": sum(scores.values()),
                  "n": len(key), "details": detail, "response": response, "elapsed_seconds": elapsed,
                  "prompt_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
                  "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                  "stop_reason": result.sequences[0].stop_reason,
                  "retrieval_ids": [r["id"] for r in context] if arm == "QK" else []}
        artifact(args.output / f"{arm}.json", output)
        print(arm, output["correct"], output["n"], flush=True)


if __name__ == "__main__":
    main()
