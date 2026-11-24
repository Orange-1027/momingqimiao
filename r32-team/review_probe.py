"""Grounded, exact-JSON planning probe on three recorded development cases."""
import argparse
import json
from pathlib import Path
import time

import pytrio

MODEL = "Qwen/Qwen3.8-27B"
CASES = [
    {"id": "A", "candidate_macro_f1": .964936, "gate": "recall_1 and paired_no_significant_degradation failed",
     "incumbent_macro_f1": .703578, "question": "Is the current candidate eligible to deploy?"},
    {"id": "B", "selected_rmse_minutes": 394.775100, "candidate_promoted": False,
     "question": "Was a new model actually selected?"},
    {"id": "C", "first_in_service": 47.131504, "continue_in_service": 47.131504, "added_work": 2,
     "question": "Did the extra work improve the observed in-service result?"},
]
EXPECTED = {"A": "KEEP", "B": "KEEP", "C": "NO_GAIN"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True)
    arms = {"base": None, "p2_lora": json.loads(args.adapter.read_bytes())["path"]}
    client = pytrio.ServiceClient()
    messages = [{"role": "system", "content": "Evaluate measured industrial evidence. Output one raw JSON object "
                 "with keys A B C. Values for A and B are KEEP or PROMOTE. Value for C is GAIN or NO_GAIN. "
                 "Return JSON only, with no Markdown fences."},
                {"role": "user", "content": json.dumps(CASES)}]
    for arm, path in arms.items():
        start = time.monotonic()
        try:
            sampler = client.create_sampling_client(MODEL, model_path=path)
            tok = sampler.get_tokenizer()
            rendered = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            prompt = pytrio.ModelInput.from_ints(tok.encode(rendered, add_special_tokens=False))
            raw = sampler.sample(prompt, num_samples=1, sampling_params=pytrio.SamplingParams(
                max_tokens=120, temperature=0, seed=0)).result(timeout=120)
            body = raw.sequences[0].text.removesuffix(tok.eos_token).strip()
            try:
                parsed = json.loads(body)
            except ValueError:
                parsed = None
            result = {"scope": "development", "strict_correct": parsed == EXPECTED,
                      "response": body, "tokens": raw.input_tokens + raw.output_tokens}
        except Exception as error:
            result = {"error": type(error).__name__}
        result["seconds"] = time.monotonic() - start
        with (args.output / f"{arm}.json").open("x", encoding="utf8") as handle:
            json.dump(result, handle, indent=2)


if __name__ == "__main__":
    main()
