"""Paired local benchmark for budgeted TRAIN/WAIT and preset choice."""

import argparse
import itertools
from pathlib import Path
from statistics import mean

import numpy as np

from run_round6 import DEFAULT_OUT, write_json
from zhixun_engine.harness.training_opportunity import affected_events

HORIZON = 7
SEEDS = (20261113, 20261114)
PROFILES = {
    "limited_support": ((.15, .16), (.40, .06)),
    "moderate_support": ((.45, .16), (.75, .08)),
    "strong_support": ((.85, .16), (.94, .08)),
}
COMPLEMENTARY_PROFILES = {
    "limited_support": ((.15, .16), (.60, .08)),
    "moderate_support": ((.45, .16), (.85, .10)),
    "strong_support": ((.85, .16), (.94, .08)),
}
WEIGHTS = {
    "registered_prior": (.50, .35, .15),
    "more_weak_evidence": (.75, .20, .05),
    "more_strong_evidence": (.15, .35, .50),
}
PRESETS = ("aggressive", "conservative")
EPISODES = 2048


def values(profiles, profile, current):
    affected = affected_events(current=current, scored_horizon=HORIZON)
    return [probability * gain * affected for probability, gain in profiles[profile]]


def wait_values(profiles, allowed_presets):
    continuation = [0.0] * (HORIZON + 1)
    for current in reversed(range(1, HORIZON + 1)):
        wait = continuation[current]
        continuation[current - 1] = sum(weight * max(
            wait, *(values(profiles, profile, current)[preset] for preset in allowed_presets))
            for weight, profile in zip(WEIGHTS["registered_prior"], profiles))
    return continuation


def select(policy, profiles, profile, current, continuation):
    if not affected_events(current=current, scored_horizon=HORIZON):
        return None
    train_values = values(profiles, profile, current)
    best = int(np.argmax(train_values))
    if policy == "first_fixed":
        return 0
    if policy == "myopic_preset":
        return best
    if policy == "support_threshold":
        return best if profile != "limited_support" or current == HORIZON - 2 else None
    if policy == "planner_fixed":
        return 0 if train_values[0] >= continuation["fixed"][current] else None
    return best if train_values[best] >= continuation["choice"][current] else None


def benchmark(out, profile_table):
    policies = ("first_fixed", "myopic_preset", "support_threshold",
                "planner_fixed", "planner_preset")
    write_json(out / "protocol.json", {
        "scope": "SYNTHETIC_ONLY", "seeds": SEEDS, "episodes_per_seed": EPISODES,
        "scored_horizon": HORIZON, "candidate_budget": 1, "promotion_budget": 1,
        "model_calls": 0, "presets": PRESETS, "profiles": profile_table,
        "probability_and_gain_by_preset": True, "profile_distributions": WEIGHTS,
        "policies": policies,
        "visible": "Current support profile, registered probability/gain table, scoring horizon and budget",
        "hidden": "Future support profiles and realized gates; oracle only",
        "primary": "Paired gain in cumulative synthetic reward vs support_threshold",
    })
    continuation = {"fixed": wait_values(profile_table, (0,)),
                    "choice": wait_values(profile_table, (0, 1))}
    results = []
    for seed, distribution in itertools.product(SEEDS, WEIGHTS):
        rng = np.random.default_rng(seed)
        profiles = rng.choice(list(profile_table), size=(EPISODES, HORIZON),
                              p=WEIGHTS[distribution])
        draws = rng.random((EPISODES, HORIZON, len(PRESETS)))
        rewards = {policy: [] for policy in policies}
        trained = {policy: [] for policy in policies}
        choices = {policy: [0, 0] for policy in policies}
        oracle = []
        for episode, draws_by_event in zip(profiles, draws, strict=True):
            # Hidden outcomes are used only by the simulator and oracle.
            realized = np.asarray([
                [gain * affected_events(current=current, scored_horizon=HORIZON)
                 if draw < probability else 0.0
                 for draw, (probability, gain) in zip(draws_at_event, profile_table[profile])]
                for current, (profile, draws_at_event) in
                enumerate(zip(episode, draws_by_event), start=1)])
            oracle.append(float(np.max(realized)))
            for policy in policies:
                reward = 0.0
                for current, profile in enumerate(episode, start=1):
                    preset = select(policy, profile_table, profile, current, continuation)
                    if preset is not None:
                        reward = float(realized[current - 1, preset])
                        trained[policy].append(current)
                        choices[policy][preset] += 1
                        break
                rewards[policy].append(reward)
        control = np.asarray(rewards["support_threshold"])
        results.append({"seed": seed, "distribution": distribution,
                        "oracle_upper_bound": mean(oracle), "policies": {
                            policy: {"mean_reward": mean(rewards[policy]),
                                     "mean_train_event": mean(trained[policy]),
                                     "preset_counts": dict(zip(PRESETS, choices[policy])),
                                     "trained_episodes": len(trained[policy]),
                                     "paired_delta_vs_threshold": float(np.mean(delta)),
                                     "paired_standard_error": float(np.std(delta, ddof=1) / np.sqrt(EPISODES))}
                            for policy in policies
                            for delta in [np.asarray(rewards[policy]) - control]}})
    write_json(out / "result.json", {"wait_values": continuation, "results": results})
    for row in results:
        print(row["seed"], row["distribution"],
              {name: round(values["mean_reward"], 5) for name, values in row["policies"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT / "decision-benchmark")
    parser.add_argument("--complementary", action="store_true")
    args = parser.parse_args()
    benchmark(args.out, COMPLEMENTARY_PROFILES if args.complementary else PROFILES)
