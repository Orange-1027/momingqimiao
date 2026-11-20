"""Three synthetic-only Qwen probes with known causal decision values."""

import argparse
import hashlib
import json
from pathlib import Path

from run_round6 import DEFAULT_OUT, ROOT, write_json
from zhixun_engine.adapters.llm.live_decision import estimate_tokens
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider

CASES = (
    {"id": "save_budget", "scored_event": 1, "scored_horizon": 7,
     "aggressive": {"pass_probability": .15, "gain_per_event": .16},
     "conservative": {"pass_probability": .40, "gain_per_event": .08},
     "expected_wait_reward": .30},
    {"id": "choose_conservative", "scored_event": 2, "scored_horizon": 7,
     "aggressive": {"pass_probability": .40, "gain_per_event": .16},
     "conservative": {"pass_probability": .90, "gain_per_event": .10},
     "expected_wait_reward": .28},
    {"id": "choose_aggressive", "scored_event": 3, "scored_horizon": 7,
     "aggressive": {"pass_probability": .85, "gain_per_event": .16},
     "conservative": {"pass_probability": .94, "gain_per_event": .08},
     "expected_wait_reward": .18},
)
SYSTEM = (
    '这是独立合成决策题。剩余一次候选训练，晋升也只允许一次。'
    '当前事件后训练，下一事件评门，过门后再下一事件生效。'
    '最大化剩余已评分事件的累计期望增益。候选未过门时增益为零。'
    'expected_wait_reward 是用预注册分布估算的等待期望增益。'
    '用给定字段计算训练收益，并与等待比较。'
    '仅输出 JSON 对象 {"action":"WAIT|TRAIN","preset":null}。'
    '当 TRAIN 时，preset 必须为 aggressive 或 conservative。'
)


def expected(case):
    affected = case["scored_horizon"] - case["scored_event"] - 1
    return {"WAIT": case["expected_wait_reward"], **{
        name: affected * case[name]["pass_probability"] * case[name]["gain_per_event"]
        for name in ("aggressive", "conservative")}}


def test_qwen(out):
    # No data loader or path arguments. All request contents are constants above.
    provider_path = ROOT / "configs/llm/native_provider.json"
    provider_config = json.loads(provider_path.read_text(encoding="utf-8"))
    provider_config["budget"] = {"max_calls": 3, "max_total_tokens": 6000}
    provider_config["max_tokens"] = 128
    provider = NativePyTrioProvider(config=provider_config, evidence_dir=out)
    write_json(out / "protocol.json", {
        "scope": "SYNTHETIC_ONLY", "cases": CASES, "prompt": SYSTEM,
        "budget": provider_config["budget"], "model_id": provider_config["model_id"],
        "primary": "Exact action/preset and expected reward versus deterministic optimum",
        "code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    rows = []
    for case in CASES:
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(case, ensure_ascii=False)}]
        reservation = estimate_tokens(messages) + 128
        if provider.usage.total_tokens + reservation > 6000:
            break
        response = provider.sample(messages)
        values = expected(case)
        optimal = max(values, key=values.get)
        text = response.get("text")
        if not response.get("ok"):
            parsed = None
        else:
            try:
                parsed = json.loads(text or "")
            except (ValueError, TypeError):
                parsed = None
        choice = None
        if isinstance(parsed, dict):
            if parsed.get("action") == "WAIT" and parsed.get("preset") is None:
                choice = "WAIT"
            if parsed.get("action") == "TRAIN" and parsed.get("preset") in ("aggressive", "conservative"):
                choice = parsed["preset"]
        row = {"case": case["id"], "expected_rewards": values,
               "deterministic_choice": optimal, "model_choice": choice,
               "exact_match": choice == optimal,
               "expected_regret": values[optimal] - values[choice] if choice else None,
               "response": text, "status": response.get("status"),
               "error": response.get("error"), "finish_reason": response.get("finish_reason"),
               "usage": response.get("usage")}
        rows.append(row)
        write_json(out / (case["id"] + ".json"), row)
        print(case["id"], choice, optimal, response.get("status"), flush=True)
    usage = provider.usage.to_json()
    write_json(out / "result.json", {"cases": rows, "usage": usage})
    if provider.usage.total_tokens > 6000:
        raise RuntimeError("Synthetic probe token budget exceeded")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "qwen-synthetic")
    test_qwen(parser.parse_args().out)
