"""Ten-round development rollout with real Qwen advice at rounds 2 and 5."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zhixun_engine.adapters.llm.native_provider import NativePyTrioProvider


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def equivalent(actual, expected):
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equivalent(actual[k], expected[k]) for k in actual)
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(equivalent(a, b) for a, b in zip(actual, expected))
    if isinstance(actual, float) and isinstance(expected, float):
        return math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12)
    return actual == expected


def model_action(receipt):
    text = str(receipt.get("text") or "").strip()
    if text.startswith("\u0060\u0060\u0060"):
        text = text.split("\n", 1)[-1].rsplit("\u0060\u0060\u0060", 1)[0]
    try:
        action = json.loads(text)["action"]
    except (ValueError, TypeError, KeyError):
        action = None
    if receipt.get("ok") and action in ("TRAIN", "WAIT"):
        return action
    raise ValueError(f"no valid Gateway action: {receipt.get('error')}")


def route(args, policy, task, choice, base_matrix, audit):
    arm = choice["arm"]
    work = f"{policy}-{task}"
    config = read(ROOT / "configs/llm/native_provider.json")
    config.update(model_id="Qwen/Qwen3.8-27B", enable_thinking=False, max_tokens=256,
                  timeout_s=75, budget={"max_calls": 2, "max_total_tokens": 6000})
    provider = NativePyTrioProvider(config=config, interpreter=args.interpreter,
                                    evidence_dir=audit / work)
    command = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only",
               "--cpus", "4", "--memory", "8g", "--tmpfs", "/tmp:rw",
               "-e", "BASELINE_CPU_THREADS=1", "-e", "PYTHONDONTWRITEBYTECODE=1",
               "--mount", f"type=bind,src={ROOT},dst=/project,readonly",
               "--mount", f"type=bind,src={args.run / 'dev-projections-v2'},dst=/projections,readonly",
               "--mount", f"type=bind,src={audit},dst=/result", "--entrypoint", "python3",
               "zhixun-engine:r19-local", "/project/scripts/run_a_simulated.py", "matrix",
               "--protocol", "/project/configs/experiments/r19_a_simulated.json",
               "--data", "/projections", "--output", f"/result/{work}",
               "--task", task, "--arm", arm, "--optimized", "--review", policy]
    events = []
    with (audit / f"{work}.stderr.txt").open("x", encoding="utf-8") as error, subprocess.Popen(
            command, text=True, encoding="utf-8", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=error) as process:
        try:
            for line in process.stdout:
                request = json.loads(line)
                context = request["context"]
                step = context["round"]
                pilot = read(args.run / f"qwen-paired-native/{task}-{step:02}.json")
                baseline = read(base_matrix / task / arm / f"round-{step:02}.json")
                same_parent = all(request[key] == baseline[key]
                                  for key in ("parent_sha256", "fit_sha256", "validation_sha256"))
                historical = pilot["evidence"]["historical_observation"]
                context["historical_observation"] = historical
                if same_parent and equivalent(context, pilot["evidence"]):
                    receipt, origin = pilot["receipt"], "reused_identical_prompt_receipt"
                else:
                    if not provider.readiness()["ready"]:
                        raise RuntimeError("native Gateway is unavailable")
                    prompt = ('Decide whether to spend this round on one parent continuation; a deterministic '
                              'risk gate evaluates trained candidates. Return JSON {"action":"TRAIN"} or {"action":"WAIT"}.\n'
                              + json.dumps(context, separators=(",", ":")))
                    receipt = provider.sample([{"role": "user", "content": prompt}])
                    origin = "new_gateway_call"
                action = model_action(receipt)
                process.stdin.write(json.dumps({"action": action, "origin": origin}) + "\n")
                process.stdin.flush()
                row = {"request": request, "action": action, "origin": origin, "receipt": receipt}
                save(audit / f"{work}-{step:02}.json", row)
                events.append({"round": step, "action": action, "origin": origin,
                               "latency_ms": receipt.get("latency_ms")})
            if process.wait(timeout=30) != 0:
                raise RuntimeError(f"{work} container failed; see {work}.stderr.txt")
        finally:
            if process.poll() is None:
                process.kill()
    if [event["round"] for event in events] != [2, 5]:
        raise ValueError(f"incomplete paired decision schedule for {work}")
    result = read(audit / work / "matrix.json")["tasks"][task][arm]
    return task, policy, {"events": events, "trajectory": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--interpreter", required=True)
    args = parser.parse_args()
    args.run = args.run.resolve()
    audit = args.run / "qwen-trajectories"
    audit.mkdir()
    base_matrix = args.run / "matrix-v2"
    selection = read(args.run / "selection.json")
    protocol = read(base_matrix / "matrix.json")
    tasks = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for policy in ("qwen", "combined"):
            pending = [pool.submit(route, args, policy, task, choice, base_matrix, audit)
                       for task, choice in selection["tasks"].items()]
            for job in pending:
                task, name, result = job.result()
                choice = selection["tasks"][task]
                baseline = protocol["tasks"][task][choice["arm"]]
                record = tasks.setdefault(task, {"strong_rule": baseline})
                record[name] = result
                if name == "combined":
                    assert result["trajectory"]["final_sha256"] == baseline["final_sha256"]
    save(audit / "summary.json", {
        "scope": "A_SIMULATED development-only rollout on 10 independent parent-chain rounds",
        "advice_schedule": [2, 5],
        "other_rounds": "strong rule",
        "combined": "fresh authorized FIT triggers training even on WAIT; scoring gate stays fixed",
        "tasks": tasks})


if __name__ == "__main__":
    main()
