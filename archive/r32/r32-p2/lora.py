"""Bounded research SFT on the sealed A/B corpus, with sampler export and download."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import time
from urllib.parse import urlsplit

import pytrio
from pytrio.types.forward.tensor_data import TensorData

MODEL = "Qwen/Qwen3.8-27B"
MAX_TOKENS = 24000
MAX_STEPS = 4
SEED = 42


def artifact(path, value):
    with path.open("x", encoding="utf8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def tokenize(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
    return tokenizer.encode(text, add_special_tokens=False)


def encode(tokenizer, row):
    messages = row["messages"]
    prompt = tokenize(tokenizer, messages[:-1])
    answer = tokenizer.encode(messages[-1]["content"] + tokenizer.eos_token, add_special_tokens=False)
    full = [*prompt, *answer]
    weights = [0.0] * (len(prompt) - 1) + [1.0] * len(answer)
    if not 0 < len(answer) < 1536 or len(full) > 4096 or len(weights) != len(full) - 1:
        raise ValueError("Unusable completion span")
    return pytrio.Datum(model_input=pytrio.ModelInput.from_ints(full[:-1]), loss_fn_inputs={
        "target_tokens": TensorData(data=full[1:], dtype="int64", shape=[len(full) - 1]),
        "weights": TensorData(data=weights, dtype="float32", shape=[len(weights)])
    }), len(weights), len(answer)


def download_export(client, saved_path, out):
    rest = client.create_rest_client()
    uri = urlsplit(saved_path)
    if uri.scheme != "trio" or not uri.netloc or not uri.path.startswith("/sampler_weights/"):
        raise ValueError("Expected a research sampler checkpoint URI")
    checkpoints = rest.list_checkpoints(uri.netloc).result(timeout=90)
    data = checkpoints.model_dump()
    named = [row for row in data.get("checkpoints", [])
             if row.get("path") == saved_path and row.get("checkpoint_type") == "sampler"]
    if len(named) != 1:
        raise ValueError("Sampler export not uniquely listed")
    key = named[0]["checkpoint_id"]
    result = rest.download_checkpoint(key, out / "sampler-adapter.tar", resume=False).result(timeout=240)
    downloaded_path = out / "sampler-adapter.tar"
    return {"checkpoint_id": key, "download": result.model_dump(mode="json"), "bytes": downloaded_path.stat().st_size,
            "sha256": digest(downloaded_path)}


def train(data, out):
    out.mkdir(parents=True)
    stage = "admission"
    try:
        admission = json.loads((data / "admission.json").read_bytes())
        corpus = data / "training.jsonl"
        if (digest(corpus) != admission["training_sha256"]
                or admission["train_tasks"] != ["A", "B"] or admission["heldout_tasks"] != ["C"]
                or admission["history_direct_admission"] != 0
                or len(admission["fresh_groups"]) < 3):
            raise ValueError("Admission seal mismatch")
        rows = [json.loads(line) for line in corpus.read_bytes().splitlines()]
        if {r["task"] for r in rows} != {"A", "B"} or len(rows) != admission["rows"]:
            raise ValueError("Invalid train partition")
        stage = "research_service"
        client = pytrio.ServiceClient()
        capability = next(x for x in client.get_server_capabilities().supported_models if x.model_name == MODEL)
        if not (capability.training.available and capability.sampling.available):
            raise RuntimeError("Mode unavailable")
        tokenizer = client.create_sampling_client(base_model=MODEL).get_tokenizer()
        stage = "tokenization"
        random.Random(SEED).shuffle(rows)
        encoded = [encode(tokenizer, r) for r in rows]
        total, supervised = (sum(row[i] for row in encoded) for i in (1, 2))
        if total > MAX_TOKENS:
            raise ValueError("SFT training token budget exceeded")
        size = math.ceil(len(rows) / MAX_STEPS)
        batches = [encoded[i:i+size] for i in range(0, len(encoded), size)]
        artifact(out / "training-plan.json",
                 {"model": MODEL, "rank": 8, "seed": SEED, "learning_rate": .0001, "epochs": 1,
                  "train_attn": True, "train_mlp": False, "train_unembed": False, "examples": len(rows),
                  "batches": [len(b) for b in batches], "training_tokens": total,
                  "supervised_completion_tokens": supervised, "corpus_sha256": digest(corpus)})
        stage = "create_lora"
        trainer = client.create_lora_training_client(base_model=MODEL, rank=8, seed=SEED, train_mlp=False,
                                                     train_attn=True, train_unembed=False)
        for step, batch in enumerate(batches, 1):
            stage = f"forward_backward_{step}"
            start = time.monotonic()
            loss = trainer.forward_backward([row[0] for row in batch], "cross_entropy").result(timeout=240)
            artifact(out / f"loss-{step:02d}.json", {"metrics": loss.metrics, "seconds": time.monotonic()-start})
            stage = f"optimizer_{step}"
            update = trainer.optim_step(pytrio.AdamParams(learning_rate=.0001)).result(timeout=120)
            artifact(out / f"optimizer-{step:02d}.json", update.model_dump(mode="json"))
        stage = "save_sampler_adapter"
        result = trainer.save_weights_for_sampler("r32-p2-industrial-attn-r8", ttl_seconds=604800).result(timeout=240)
        artifact(out / "adapter.json", result.model_dump(mode="json"))
        stage = "reload_saved_sampler"
        reloaded = client.create_sampling_client(base_model=MODEL, model_path=result.path)
        prompt = tokenize(tokenizer, [{"role": "user", "content": "In industrial RUL, is a positive signed error an overestimate or underestimate? Reply in one sentence."}])
        start = time.monotonic()
        sample = reloaded.sample(pytrio.ModelInput.from_ints(prompt), num_samples=1,
                                 sampling_params=pytrio.SamplingParams(seed=0, temperature=0, max_tokens=96)).result(timeout=150)
        artifact(out / "reloaded.json",
                 {"reply": sample.sequences[0].text, "stop_reason": sample.sequences[0].stop_reason,
                  "input_tokens": sample.input_tokens, "output_tokens": sample.output_tokens,
                  "seconds": time.monotonic()-start})
        stage = "download_sampler"
        artifact(out / "download.json", download_export(client, result.path, out))
    except Exception as error:
        artifact(out / "failure.json", {"stage": stage, "type": type(error).__name__,
                                         "status": getattr(error, "status_code", None)})
        raise SystemExit(f"Research SFT failed at {stage}: {type(error).__name__}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.download_only:
        saved = json.loads((args.output / "adapter.json").read_bytes())
        artifact(args.output / "download.json", download_export(pytrio.ServiceClient(), saved["path"], args.output))
    elif args.dataset:
        train(args.dataset, args.output)
    else:
        parser.error("--dataset or --download-only is required")
